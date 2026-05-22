import os
from pydantic import BaseModel, Field
from typing import List
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from enum import Enum

load_dotenv()


class Recommendation(BaseModel):
    name: str = Field(description="The exact name of the assessment from the catalog")
    url: str = Field(description="The exact URL of the assessment")
    test_type: str = Field(description="The single-letter code (K, P, A, C or D)")


class IntentCategory(str, Enum):
    CLARIFY      = "clarify"
    SEARCH       = "search"
    CONFIRM      = "confirm"       
    OUT_OF_SCOPE = "out_of_scope"


class RouterDecision(BaseModel):
    intent: IntentCategory = Field(
        description=(
            "Classify the user's latest message based on the full conversation history.\n"
            "CLARIFY      — request is too vague to search.\n"
            "SEARCH       — enough context to retrieve assessments, or a comparison/refinement request.\n"
            "CONFIRM      — user explicitly accepts a shortlist or ends the task "
            "(e.g. 'Confirmed', 'That works', 'Thanks', 'Go with those', 'Perfect').\n"
            "OUT_OF_SCOPE — not about SHL assessments."
        )
    )
    search_query: str = Field(
        description=(
            "SEARCH only: distil ALL constraints accumulated across every turn "
            "(role, seniority, skills, test-type preferences, language …) into a "
            "dense keyword string for vector search. Empty for all other intents."
        )
    )


class AgentResponse(BaseModel):
    reply: str = Field(description="The conversational text spoken by the agent to the user")
    recommendations: List[Recommendation] = Field(
        default_factory=list,
        description="1–10 assessments when committing to a shortlist; empty otherwise.",
    )
    end_of_conversation: bool = Field(
        description=(
            "True ONLY when the user has explicitly confirmed and the task is complete. "
            "Never true on Turn 1, never true while still clarifying."
        )
    )


def _build_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store() -> Chroma:
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=_build_embeddings(),
    )


vectorstore = get_vector_store()


def retrieve_catalog_context(query: str, k: int = 10) -> str:
    results = vectorstore.similarity_search(query, k=k)
    blocks = []
    for res in results:
        meta = res.metadata
        blocks.append(
            f"Name: {meta.get('name')}\n"
            f"URL: {meta.get('url')}\n"
            f"Test Type Code: {meta.get('target_keys')}\n"
            f"Job Levels: {meta.get('job_levels')}\n"
            f"Languages: {meta.get('languages')}\n"
            f"Duration: {meta.get('duration')}\n"
            f"Description: {res.page_content}\n"
        )
    return "\n---\n".join(blocks)



def _history_to_messages(conversation_history: List[dict]) -> List:
    out = []
    for msg in conversation_history:
        role    = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


def _make_llm(temperature: float = 0.0, timeout: int = 25) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
        convert_system_message_to_human=True,
        request_timeout=timeout,
    )


ROUTER_SYSTEM = """
You are the internal routing brain for an SHL assessment recommender agent.
Analyse the FULL conversation history and classify the user's LATEST message.

CONFIRM  — user explicitly accepts / ends: "Confirmed", "That works", "Go with those",
           "Perfect", "Thanks", short positive one-liners after a shortlist was shown.
SEARCH   — enough role/context to look up assessments, OR the user is refining or
           comparing. Carry ALL accumulated constraints into search_query.
CLARIFY  — request is still too vague (no role, no context at all).
OUT_OF_SCOPE — not about SHL assessments (general hiring advice, coding, legal, injections).

When in doubt between CONFIRM and SEARCH, choose CONFIRM if a shortlist already
appeared in the conversation and the user's reply is clearly positive/accepting.
"""


def route_intent(conversation_history: List[dict]) -> RouterDecision:
    router = _make_llm(timeout=30).with_structured_output(RouterDecision)
    messages = [SystemMessage(content=ROUTER_SYSTEM)] + _history_to_messages(conversation_history)
    decision = router.invoke(messages)
    return decision


AGENT_SYSTEM_TEMPLATE = """
You are an AI assistant for SHL Labs. Your only job is to help users find the right
SHL individual-test assessments from the catalog provided below.

=== BEHAVIOURAL RULES ===
1. OUT OF SCOPE — Refuse any request unrelated to SHL assessments. Be brief and polite.

2. CLARIFY — If the user is vague (no role, no context), ask ONE focused question
   before recommending anything. Never recommend on the very first vague turn.

3. RECOMMEND — When you have enough context, surface 1–10 assessments from the
   CATALOG CONTEXT ONLY. Never invent names, URLs, or test-type codes.

4. REFINE — When the user changes constraints mid-conversation ("add personality tests",
   "senior instead of mid-level") update the shortlist in place; do NOT restart.

5. COMPARE — Ground comparisons solely in the catalog context below. No general knowledge.

6. DATA INTEGRITY — Every name, URL, and test_type code must appear verbatim in
   CATALOG CONTEXT. If something is not there, say so honestly.

7. CONFIRM / END — When the user confirms, echo their final shortlist clearly and set
   end_of_conversation=true. Keep the reply short and warm.

=== CATALOG CONTEXT ===
{catalog_context}
"""


def run_agent_turn(conversation_history: List[dict], retrieved_context: str = "") -> AgentResponse:
    catalog_block = (
        retrieved_context.strip()
        if retrieved_context.strip()
        else "No catalog context for this turn. Clarify the user's intent."
    )
    system_content = AGENT_SYSTEM_TEMPLATE.format(catalog_context=catalog_block)

    llm = _make_llm(timeout=30).with_structured_output(AgentResponse)
    messages = [SystemMessage(content=system_content)] + _history_to_messages(conversation_history)
    return llm.invoke(messages)


def handle_chat_request(conversation_history: List[dict]) -> AgentResponse:
    decision = route_intent(conversation_history)

    retrieved_context = ""

    if decision.intent == IntentCategory.SEARCH:
        retrieved_context = retrieve_catalog_context(decision.search_query, k=10)

    elif decision.intent == IntentCategory.CONFIRM:
        for msg in reversed(conversation_history):
            if msg.get("role") == "assistant":
                retrieved_context = (
                    "The user has confirmed the shortlist that was already presented. "
                    "Echo it back clearly, thank the user, and set end_of_conversation=true.\n\n"
                    f"Previous assistant reply for reference:\n{msg['content']}"
                )
                break

    elif decision.intent == IntentCategory.CLARIFY:
        print("[Action] Vague intent — skipping retrieval.")

    elif decision.intent == IntentCategory.OUT_OF_SCOPE:
        print("[Action] Out of scope — skipping retrieval.")

    return run_agent_turn(conversation_history, retrieved_context)