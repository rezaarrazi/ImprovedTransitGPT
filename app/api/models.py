"""Pydantic models for API"""
from pydantic import BaseModel
from typing import Optional, Dict, Any, List


class ChatRequest(BaseModel):
    message: str
    model: str
    gtfs_feed: str
    allow_viz: bool = False
    retry_code: bool = True


class ChatResponse(BaseModel):
    response: str
    code_output: Optional[Dict[str, Any]] = None
    success: bool
    error: Optional[str] = None
    execution_time: Optional[float] = None


class FeedInfo(BaseModel):
    name: str
    file_loc: str
    distance_unit: str
    pickle_loc: str


class ModelInfo(BaseModel):
    name: str
    provider: str

