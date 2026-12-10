from pydantic import BaseModel, Field
from typing import List

class AnalyzeRequest(BaseModel):
    topic: str

class PaperResult(BaseModel):
    title: str
    link: str
    similarity: float

class AnalyzeResponse(BaseModel):
    average_similarity: float
    results: List[PaperResult]

class TopicResult(BaseModel):
    topic_id: str = Field(min_length=1)
    topic_en: str = Field(min_length=1)