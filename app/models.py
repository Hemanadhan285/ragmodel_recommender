"""
Pydantic models for KBEntry, LLMScoreItem, HybridResult, HistoryLog
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class KBEntry(BaseModel):
    name: str
    description: str
    mechanism: str
    strengths: List[str]
    weaknesses: List[str]
    keywords: List[str]
    example_queries: List[str]
    ascii_diagram: str

class LLMScoreItem(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    reasoning: Optional[str] = ""

class HybridResult(BaseModel):
    name: str
    final_score: float
    embed_score: float
    llm_score: float
    reasoning: Optional[str] = ""

class HistoryLog(BaseModel):
    problem: str
    domain: str
    constraints: Dict[str, Any]
    recommended: List[HybridResult]
    timestamp: datetime
