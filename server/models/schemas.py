from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import List, Literal, Optional

class AnalyzeRequest(BaseModel):
    topic: str

class PaperResult(BaseModel):
    title: str
    link: str
    similarity: float
    source: str = ""
    year: Optional[int] = None
    venue: Optional[str] = None
    # which yapping topic found it; None in topic mode
    lang: Optional[Literal["id", "en"]] = None

    @field_validator("title")
    @classmethod
    def capitalize_words(cls, title: str) -> str:
        # only the first letter changes, so acronyms (COVID-19, IPM) survive; all-caps titles are lowered first
        if title.isupper():
            title = title.lower()
        return " ".join(w[:1].upper() + w[1:] for w in title.split())

class AnalyzeResponse(BaseModel):
    average_similarity: float
    results: List[PaperResult]

class TopicResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    # also the /analyze-yapping request body, so the user-edited topics hit these checks
    topic_id: str = Field(min_length=1, max_length=300)
    topic_en: str = Field(min_length=1, max_length=300)