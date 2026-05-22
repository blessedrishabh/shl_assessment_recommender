
import os
import json
import requests
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CATALOG_URL = "https://tcp-us-prod-rnd.shl.com/voiceRater/shl-ai-hiring/shl_product_catalog.json"
PERSIST_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"

KEY_MAPPING = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Competencies": "C",
    "Development & 360": "D",
}


def _map_keys(keys_list: list) -> str:
    mapped = [KEY_MAPPING[k] for k in keys_list if k in KEY_MAPPING]
    return ",".join(mapped) if mapped else "Unknown"


def fetch_catalog_documents() -> list[Document]:
    resp = requests.get(CATALOG_URL, timeout=30)
    resp.raise_for_status()
    catalog_data = json.loads(resp.text, strict=False)

    documents = []
    for item in catalog_data:
        name = item.get("name", "")
        job_levels = item.get("job_levels_raw", "")
        description = item.get("description", "")
        keys_raw = item.get("keys", [])
        test_type_codes = _map_keys(keys_raw)

        # Rich page content so semantic search captures all dimensions
        page_content = (
            f"Title: {name} | "
            f"Test Types: {', '.join(keys_raw)} | "
            f"Job Levels: {job_levels} | "
            f"Description: {description}"
        )

        metadata = {
            "name": name,
            "url": item.get("link", ""),
            "job_levels": job_levels,
            "target_keys": test_type_codes,
            "is_adaptive": item.get("adaptive", "no").lower() == "yes",
            "duration": item.get("duration_raw", ""),
            "languages": item.get("languages_raw", ""),
        }

        documents.append(Document(page_content=page_content, metadata=metadata))

    print(f"Processed {len(documents)} assessment documents.")
    return documents


def build_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def create_vector_database() -> Chroma:
    embeddings = build_embeddings()

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"Existing database found at '{PERSIST_DIR}'. Loading from disk...")
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    print(f"No database at '{PERSIST_DIR}'. Building from scratch...")
    docs = fetch_catalog_documents()
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print("Database created and persisted.")
    return vectorstore


if __name__ == "__main__":
    vs = create_vector_database()

    # Quick sanity check
    # query = "mid-level Java developer stakeholder requirements"
    # results = vs.similarity_search(query, k=3)
    # print(f"\n--- Top 3 results for: '{query}' ---")
    # for i, r in enumerate(results, 1):
    #     print(f"{i}. {r.metadata['name']} ({r.metadata['target_keys']}) — {r.metadata['url']}")