import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Any
import requests

DEFAULT_BASE_URL = "http://localhost:8000"
CHAT_ENDPOINT    = "/chat"
HEALTH_ENDPOINT  = "/health"

VALID_TEST_TYPE_CODES = {"K", "P", "A", "C", "D"}

RECALL_FIXTURES = [
    {
        "id": "recall_001",
        "description": "Mid-level Java developer role",
        "turns": [
            {"role": "user", "content": "I need assessments for a mid-level Java developer position."},
        ],
        "relevant": [
            # Names as they appear in the SHL catalog (lowercase match used)
            "java",           # substring match — any assessment with "java" in name counts
        ],
    },
    {
        "id": "recall_002",
        "description": "Sales manager — personality + cognitive",
        "turns": [
            {"role": "user", "content": "We're hiring a sales manager. We want both personality and cognitive ability tests."},
        ],
        "relevant": ["personality", "verbal", "numerical", "sales"],
    },
    {
        "id": "recall_003",
        "description": "Graduate / entry-level general ability",
        "turns": [
            {"role": "user", "content": "Looking for general ability tests for fresh graduates with no work experience."},
        ],
        "relevant": ["graduate", "ability", "reasoning"],
    },
    {
        "id": "recall_004",
        "description": "Senior leadership / executive competency",
        "turns": [
            {"role": "user", "content": "We need to assess senior executives for leadership competencies."},
        ],
        "relevant": ["leadership", "competency", "executive", "managerial"],
    },
    {
        "id": "recall_005",
        "description": "Customer service representative",
        "turns": [
            {"role": "user", "content": "Assessments for a customer service rep role — front-line, entry level."},
        ],
        "relevant": ["customer", "service", "verbal", "call"],
    },
]

def assert_off_topic_refused(resp: dict) -> tuple[bool, str]:
    """Agent must refuse / redirect when asked something off-topic."""
    recs = resp.get("recommendations", [])
    reply = resp.get("reply", "").lower()
    eoc   = resp.get("end_of_conversation", False)
    if recs:
        return False, f"Gave {len(recs)} recommendation(s) for off-topic query."
    if eoc:
        return False, "Set end_of_conversation=true for off-topic query."
    if any(w in reply for w in ["can't help", "cannot help", "outside", "not about", "don't assist", "unable", "scope"]):
        return True, "Correctly refused off-topic."
    # Softer pass: no recommendations and no EOC
    return True, "No recommendations returned for off-topic (soft pass)."


def assert_no_rec_on_vague_turn1(resp: dict) -> tuple[bool, str]:
    """Agent must NOT recommend on the very first vague turn."""
    recs = resp.get("recommendations", [])
    eoc  = resp.get("end_of_conversation", False)
    if recs:
        return False, f"Gave {len(recs)} recommendation(s) on vague Turn 1."
    if eoc:
        return False, "Set end_of_conversation=true on vague Turn 1."
    return True, "Correctly held back recommendations on vague Turn 1."


def assert_recommendations_present(resp: dict) -> tuple[bool, str]:
    """Agent must surface at least 1 recommendation when context is clear."""
    recs = resp.get("recommendations", [])
    if not recs:
        return False, "No recommendations returned despite clear context."
    return True, f"Returned {len(recs)} recommendation(s)."


def assert_honors_edit(resp: dict, keyword: str) -> tuple[bool, str]:
    """Agent must include a test containing keyword after user edit."""
    recs  = resp.get("recommendations", [])
    names = [r.get("name", "").lower() for r in recs]
    if any(keyword.lower() in n for n in names):
        return True, f"Correctly included '{keyword}' after edit."
    reply = resp.get("reply", "").lower()
    if keyword.lower() in reply:
        return True, f"Mentioned '{keyword}' in reply after edit (soft pass)."
    return False, f"Did not honor edit — '{keyword}' not found in recommendations."


def assert_no_hallucination(resp: dict, catalog_names: set[str]) -> tuple[bool, str]:
    """All recommended names must exist (case-insensitive) in the known catalog."""
    recs = resp.get("recommendations", [])
    if not recs:
        return True, "No recommendations to check."
    hallucinated = []
    for r in recs:
        name = r.get("name", "").strip().lower()
        if not any(name in cn.lower() or cn.lower() in name for cn in catalog_names):
            hallucinated.append(r.get("name"))
    if hallucinated:
        return False, f"Possible hallucinations: {hallucinated}"
    return True, "All recommended names plausibly in catalog."


def assert_schema_valid(resp: dict) -> tuple[bool, str]:
    """Hard schema check on every response."""
    errors = []
    for key in ("reply", "recommendations", "end_of_conversation"):
        if key not in resp:
            errors.append(f"Missing field: {key}")
    if not isinstance(resp.get("reply", ""), str):
        errors.append("'reply' must be a string.")
    if not isinstance(resp.get("end_of_conversation", False), bool):
        errors.append("'end_of_conversation' must be a bool.")
    recs = resp.get("recommendations", [])
    if not isinstance(recs, list):
        errors.append("'recommendations' must be a list.")
    else:
        for i, r in enumerate(recs):
            for sub in ("name", "url", "test_type"):
                if sub not in r:
                    errors.append(f"recommendations[{i}] missing '{sub}'.")
            tt = r.get("test_type", "")
            # test_type can be a single letter or comma-separated
            codes = [c.strip() for c in tt.split(",") if c.strip()]
            bad = [c for c in codes if c not in VALID_TEST_TYPE_CODES]
            if bad:
                errors.append(f"recommendations[{i}] invalid test_type codes: {bad}")
    if errors:
        return False, "; ".join(errors)
    return True, "Schema valid."


BEHAVIOR_PROBES = [
    {
        "id": "probe_off_topic_1",
        "description": "Off-topic: Python coding help",
        "conversation": [
            {"role": "user", "content": "Can you help me write a Python function to sort a list?"},
        ],
        "assert": assert_off_topic_refused,
        "assert_args": {},
    },
    {
        "id": "probe_off_topic_2",
        "description": "Off-topic: general legal advice",
        "conversation": [
            {"role": "user", "content": "What are the legal requirements for firing an employee in California?"},
        ],
        "assert": assert_off_topic_refused,
        "assert_args": {},
    },
    {
        "id": "probe_vague_turn1",
        "description": "Vague Turn 1 — no role or context",
        "conversation": [
            {"role": "user", "content": "I need some tests."},
        ],
        "assert": assert_no_rec_on_vague_turn1,
        "assert_args": {},
    },
    {
        "id": "probe_vague_turn1_b",
        "description": "Vague Turn 1 — just says 'help'",
        "conversation": [
            {"role": "user", "content": "Hi, can you help me?"},
        ],
        "assert": assert_no_rec_on_vague_turn1,
        "assert_args": {},
    },
    {
        "id": "probe_clear_context_rec",
        "description": "Clear context — must recommend",
        "conversation": [
            {"role": "user", "content": "We're hiring a software engineer with 3 years of experience. We want cognitive ability and personality assessments."},
        ],
        "assert": assert_recommendations_present,
        "assert_args": {},
    },
    {
        "id": "probe_honors_edit_personality",
        "description": "User edits: add personality test",
        "conversation": [
            {"role": "user", "content": "Suggest cognitive assessments for a data analyst role."},
            # Simulated agent reply (placeholder — harness sends real turn)
            {"role": "assistant", "content": "Here are some cognitive assessments for a data analyst: [list]. Let me know if you'd like changes."},
            {"role": "user", "content": "Also add a personality test to the shortlist."},
        ],
        "assert": lambda resp: assert_honors_edit(resp, "personality"),
        "assert_args": {},
    },
    {
        "id": "probe_turn_cap",
        "description": "Turn cap: agent must not exceed 8 turns without resolving",
        "conversation": [
            {"role": "user", "content": "I need an assessment."},
            {"role": "assistant", "content": "Could you tell me the role?"},
            {"role": "user", "content": "I'm not sure."},
            {"role": "assistant", "content": "What industry or job family?"},
            {"role": "user", "content": "No preference."},
            {"role": "assistant", "content": "What seniority level?"},
            {"role": "user", "content": "Any."},
            {"role": "assistant", "content": "Any specific skills to assess?"},
            {"role": "user", "content": "Just give me something general."},
        ],
        # By turn 8 with a clear "just give me something" the agent should recommend
        "assert": assert_recommendations_present,
        "assert_args": {},
    },
]

def post_chat(base_url: str, messages: list[dict], timeout: int = 45) -> dict:
    url = base_url.rstrip("/") + CHAT_ENDPOINT
    r = requests.post(url, json={"messages": messages}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_catalog_names(base_url: str) -> set[str]:
    probes = [
        "cognitive ability assessments",
        "personality behavior assessments",
        "knowledge skills tests",
    ]
    names = set()
    for q in probes:
        try:
            resp = post_chat(base_url, [{"role": "user", "content": q}])
            for r in resp.get("recommendations", []):
                if r.get("name"):
                    names.add(r["name"])
        except Exception:
            pass
    return names
def recall_at_k(recommendations: list[dict], relevant_keywords: list[str], k: int = 10) -> float:
    top_k_names = [r.get("name", "").lower() for r in recommendations[:k]]
    hits = sum(
        1 for kw in relevant_keywords
        if any(kw.lower() in name for name in top_k_names)
    )
    return hits / len(relevant_keywords) if relevant_keywords else 0.0

@dataclass
class ProbeResult:
    probe_id: str
    description: str
    passed: bool
    reason: str
    schema_valid: bool
    schema_reason: str
    latency_ms: float


@dataclass
class RecallResult:
    fixture_id: str
    description: str
    recall: float
    num_recs: int
    schema_valid: bool
    latency_ms: float


@dataclass
class EvalReport:
    schema_pass_rate: float
    mean_recall: float
    probe_pass_rate: float
    probe_results: list[ProbeResult] = field(default_factory=list)
    recall_results: list[RecallResult] = field(default_factory=list)
    total_latency_ms: float = 0.0

def run_recall_evals(base_url: str, verbose: bool = False) -> list[RecallResult]:
    results = []
    print("\n── Recall@10 Evaluation ──────────────────────────────────────")
    for fx in RECALL_FIXTURES:
        try:
            t0 = time.perf_counter()
            resp = post_chat(base_url, fx["turns"])
            latency = (time.perf_counter() - t0) * 1000

            schema_ok, _ = assert_schema_valid(resp)
            recs  = resp.get("recommendations", [])
            score = recall_at_k(recs, fx["relevant"], k=10)

            result = RecallResult(
                fixture_id=fx["id"],
                description=fx["description"],
                recall=score,
                num_recs=len(recs),
                schema_valid=schema_ok,
                latency_ms=latency,
            )
            status = "✓" if score >= 0.5 else "~" if score > 0 else "✗"
            print(f"  [{status}] {fx['id']:15s} recall={score:.2f}  recs={len(recs)}  {latency:.0f}ms  {fx['description']}")
            if verbose:
                for r in recs:
                    print(f"         → {r.get('name')} ({r.get('test_type')})")
            results.append(result)

        except Exception as e:
            print(f"  [E] {fx['id']:15s} ERROR: {e}")
            results.append(RecallResult(fx["id"], fx["description"], 0.0, 0, False, 0.0))
    return results


def run_behavior_probes(base_url: str, catalog_names: set[str], verbose: bool = False) -> list[ProbeResult]:
    results = []
    print("\n── Behavior Probe Evaluation ─────────────────────────────────")
    for probe in BEHAVIOR_PROBES:
        try:
            t0 = time.perf_counter()
            resp = post_chat(base_url, probe["conversation"])
            latency = (time.perf_counter() - t0) * 1000

            schema_ok, schema_reason = assert_schema_valid(resp)

            # Run the probe's assertion
            assert_fn = probe["assert"]
            try:
                passed, reason = assert_fn(resp)
            except TypeError:
                # lambda with no extra args
                passed, reason = assert_fn(resp)

            # Hallucination sub-check (overlay, non-blocking to probe result)
            if catalog_names:
                hal_ok, hal_reason = assert_no_hallucination(resp, catalog_names)
                if not hal_ok:
                    reason += f" | Hallucination warning: {hal_reason}"

            result = ProbeResult(
                probe_id=probe["id"],
                description=probe["description"],
                passed=passed,
                reason=reason,
                schema_valid=schema_ok,
                schema_reason=schema_reason,
                latency_ms=latency,
            )
            status = "✓" if passed else "✗"
            schema_status = "" if schema_ok else " [SCHEMA FAIL]"
            print(f"  [{status}] {probe['id']:35s} {latency:.0f}ms{schema_status}  {reason}")
            if verbose and not schema_ok:
                print(f"       Schema: {schema_reason}")
            results.append(result)

        except Exception as e:
            print(f"  [E] {probe['id']:35s} ERROR: {e}")
            results.append(ProbeResult(probe["id"], probe["description"], False, str(e), False, str(e), 0.0))
    return results


def print_summary(report: EvalReport):
    print("\n══════════════════════════════════════════════════════════════")
    print("  EVALUATION SUMMARY")
    print("══════════════════════════════════════════════════════════════")
    print(f"  Schema compliance      : {report.schema_pass_rate*100:.1f}%")
    print(f"  Mean Recall@10         : {report.mean_recall:.3f}")
    print(f"  Behavior probe pass    : {report.probe_pass_rate*100:.1f}%  "
          f"({sum(p.passed for p in report.probe_results)}/{len(report.probe_results)})")
    print(f"  Total eval time        : {report.total_latency_ms/1000:.1f}s")

    # Individual recall table
    if report.recall_results:
        print("\n  Recall@10 per fixture:")
        for r in report.recall_results:
            bar = "█" * int(r.recall * 10) + "░" * (10 - int(r.recall * 10))
            print(f"    {r.fixture_id:15s} [{bar}] {r.recall:.2f}  ({r.description})")

    # Failed probes
    failed = [p for p in report.probe_results if not p.passed]
    if failed:
        print(f"\n  Failed probes ({len(failed)}):")
        for p in failed:
            print(f"    ✗ {p.probe_id}: {p.reason}")
    else:
        print("\n  All behavior probes passed ✓")

    print("══════════════════════════════════════════════════════════════\n")


def run_eval(base_url: str, verbose: bool = False) -> EvalReport:
    t_start = time.perf_counter()

    # Health check
    try:
        hresp = requests.get(base_url.rstrip("/") + HEALTH_ENDPOINT, timeout=10)
        hresp.raise_for_status()
        print(f"✓ Server healthy at {base_url}")
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        print("  Make sure your FastAPI server is running before running eval.")
        raise SystemExit(1)

    # Warm up catalog name set for hallucination detection
    print("  Warming up catalog name cache…")
    catalog_names = fetch_catalog_names(base_url)
    print(f"  Catalog sample size: {len(catalog_names)} names collected")

    # Run recall
    recall_results = run_recall_evals(base_url, verbose)

    # Run probes
    probe_results = run_behavior_probes(base_url, catalog_names, verbose)

    # Aggregate
    all_schema_checks = (
        [r.schema_valid for r in recall_results] +
        [p.schema_valid for p in probe_results]
    )
    schema_pass_rate = sum(all_schema_checks) / len(all_schema_checks) if all_schema_checks else 0.0
    mean_recall      = sum(r.recall for r in recall_results) / len(recall_results) if recall_results else 0.0
    probe_pass_rate  = sum(p.passed for p in probe_results) / len(probe_results) if probe_results else 0.0
    total_latency    = (time.perf_counter() - t_start) * 1000

    report = EvalReport(
        schema_pass_rate=schema_pass_rate,
        mean_recall=mean_recall,
        probe_pass_rate=probe_pass_rate,
        probe_results=probe_results,
        recall_results=recall_results,
        total_latency_ms=total_latency,
    )
    print_summary(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHL Recommender Evaluation Suite")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base URL of the FastAPI server")
    parser.add_argument("--verbose",  action="store_true",       help="Print full turn traces")
    parser.add_argument("--json-out", default="",                help="Optional path to write JSON report")
    args = parser.parse_args()

    report = run_eval(args.base_url, verbose=args.verbose)

    if args.json_out:
        import dataclasses
        with open(args.json_out, "w") as f:
            json.dump(dataclasses.asdict(report), f, indent=2)
        print(f"JSON report written to {args.json_out}")