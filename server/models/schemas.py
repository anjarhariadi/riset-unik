from pydantic import BaseModel, ConfigDict, Field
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
    model_config = ConfigDict(str_strip_whitespace=True)
    # also the /analyze-yapping request body, so the user-edited topics hit these checks
    topic_id: str = Field(min_length=1, max_length=300)
    topic_en: str = Field(min_length=1, max_length=300)