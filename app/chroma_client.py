import chromadb
import os
import json
from app.embeddings_service import encode_single

# --- PersistentClient ---
def get_chroma_client(path="./chroma_db"):
    os.makedirs(path, exist_ok=True)
    return chromadb.PersistentClient(path=path)

# --- Create or reset collection ---
def get_or_reset_collection(name="kb_collection", persist_directory="./chroma_db"):
    client = get_chroma_client(persist_directory)

    # Delete if exists
    existing = [c.name for c in client.list_collections()]
    if name in existing:
        client.delete_collection(name)

    # Create new collection and return
    collection = client.create_collection(name=name, metadata={"hnsw:space":"cosine"})
    return collection


def get_collection(name="kb_collection", persist_directory="./chroma_db"):
    client = get_chroma_client(persist_directory)
    existing = [c.name for c in client.list_collections()]
    if name in existing:
        return client.get_collection(name=name)
    else:
        return client.create_collection(name=name, metadata={"hnsw:space":"cosine"})
# --- Clear collection (delete & recreate) ---
def clear_collection(col):
    client = col._client
    client.delete_collection(name=col.name)
    collection = client.create_collection(name=col.name, metadata={"hnsw:space":"cosine"})
    return collection

# --- Upsert documents safely ---
def upsert_documents(col, ids, embeddings, metadatas, documents):
    clean_metas = [
        {k: (v if isinstance(v, (str,int,float,bool)) or v is None else str(v)) for k,v in m.items()}
        for m in metadatas
    ]
    clean_docs = [json.dumps(d) if isinstance(d, dict) else str(d) for d in documents]

    col.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=clean_metas,
        documents=clean_docs
    )

# --- Query top-k ---
def query_topk(col, query_text, top_k=5):
    emb = encode_single(query_text)
    result = col.query(query_embeddings=[emb], n_results=top_k)

    items = []
    ids = result.get("ids", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    documents = result.get("documents", [[]])[0]
    distances = result.get("distances", [[]])[0]

    for i in range(len(ids)):
        items.append({
            "id": ids[i],
            "metadata": metadatas[i],
            "document": documents[i],
            "score": distances[i]
        })
    return items
