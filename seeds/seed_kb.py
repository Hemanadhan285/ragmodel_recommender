"""
Seed script to clear MongoDB, load sample_kb.json, generate embeddings,
and insert into ChromaDB (v1.3.5 compatible).
"""

import json
from pathlib import Path
from app.embeddings_service import encode
from app.mongo_client import insert_kb_entry, clear_kb_collection
from app.chroma_client import get_or_reset_collection, upsert_documents

ROOT = Path(__file__).parent
JSON_PATH = ROOT / "sample_kb.json"

def seed():
    print("Loading knowledge base JSON...")
    with open(JSON_PATH, "r", encoding="utf8") as f:
        items = json.load(f)

    print("Clearing MongoDB collection...")
    clear_kb_collection()

    print("Initializing Chroma collection...")
    col = get_or_reset_collection("kb_collection")

    ids = []
    embeddings_input = []
    metadatas = []
    documents = []

    for it in items:
        doc = {
            "name": it.get("name"),
            "description": it.get("description"),
            "mechanism": it.get("mechanism"),
            "strengths": it.get("strengths", []),
            "weaknesses": it.get("weaknesses", []),
            "keywords": it.get("keywords", []),
            "example_queries": it.get("example_queries", []),
            "ascii_diagram": it.get("ascii_diagram", "")
        }

        try:
            mongo_id = insert_kb_entry(doc)
            doc["_id"] = str(mongo_id)
        except Exception:
            doc["_id"] = None

        ids.append(doc["name"])
        embeddings_input.append(doc["description"])
        metadatas.append({
            "name": doc["name"],
            "keywords": ", ".join(doc["keywords"])
        })
        documents.append(doc)

    print("Generating embeddings...")
    embeddings = encode(embeddings_input)

    print("Upserting into Chroma...")
    try:
        upsert_documents(col, ids=ids, embeddings=embeddings,
                         metadatas=metadatas, documents=documents)
        print(f"Successfully added {len(ids)} items into Chroma collection '{col.name}'.")
    except Exception as e:
        print("Failed to insert into Chroma:", e)

    print(f"Seeded {len(items)} KB entries into MongoDB and Chroma.")

if __name__ == "__main__":
    seed()
