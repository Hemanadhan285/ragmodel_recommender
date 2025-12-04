"""
mongo_client.py

Simple MongoDB client wrapper for KB entries and query logs.
"""

import os
from typing import List, Dict, Any, Optional
from pymongo import MongoClient, ASCENDING, DESCENDING
from dotenv import load_dotenv
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB", "rag_recommender_db")

_client: Optional[MongoClient] = None

def get_client():
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
    return _client

def get_db():
    return get_client()[DB_NAME]

# -------------------------------
# KB CRUD
# -------------------------------

def insert_kb_entry(entry: Dict[str, Any]) -> str:
    """
    Insert a KB entry. If an entry with the same name exists, replace it.
    """
    db = get_db()
    existing = db.kb.find_one({"name": entry.get("name")})
    if existing:
        db.kb.replace_one({"_id": existing["_id"]}, entry)
        return str(existing["_id"])
    else:
        res = db.kb.insert_one(entry)
        return str(res.inserted_id)

def update_kb_entry(entry_id, update: Dict[str, Any]):
    db = get_db()
    db.kb.update_one({"_id": entry_id}, {"$set": update})

def get_kb_entries(filter: Dict = {}, limit: int = 100):
    db = get_db()
    return list(db.kb.find(filter).limit(limit))

def get_kb_entry_by_name(name: str):
    db = get_db()
    return db.kb.find_one({"name": name})

def clear_kb_collection():
    """
    Delete all KB entries in MongoDB.
    """
    db = get_db()
    db.kb.delete_many({})

# -------------------------------
# Query history
# -------------------------------

def log_query(history_item: Dict[str, Any]) -> str:
    db = get_db()
    res = db.history.insert_one(history_item)
    return str(res.inserted_id)

def get_history(limit: int = 100):
    db = get_db()
    return list(db.history.find().sort([("timestamp", DESCENDING)]).limit(limit))
