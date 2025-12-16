from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    inputs: List[str] = Field(..., description="List of image URLs or local file paths")
    enable_formula: bool = True
    enable_table: bool = True


class ExtractResponse(BaseModel):
    results: Dict[str, Any]
    backend: str
    version: str
