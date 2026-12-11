import re
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

# PydanticCustomError keeps the message verbatim (a plain ValueError gets a "Value error, " prefix);
# main.py sends it to the user as the 400 detail


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topic: str

    @field_validator("topic")
    @classmethod
    def check_topic(cls, topic: str) -> str:
        if len(topic.split()) < 5:
            raise PydanticCustomError("topic", "Topik harus terdiri dari minimal 5 kata.")
        if not re.fullmatch(r"[a-zA-Z0-9\s.,()\-&]+", topic):
            raise PydanticCustomError("topic", "Topik mengandung karakter tidak valid. Gunakan huruf, angka, dan tanda baca umum.")
        return topic


class YappingRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topic: str

    @field_validator("topic")
    @classmethod
    def check_length(cls, topic: str) -> str:
        if len(topic.split()) < 15:
            raise PydanticCustomError("topic", "Yappingmu harus minimal 15 kata. Kalau masukking pendek, mending pakai mode topik biasa.")
        return topic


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
    summarize_similarity: float
    results: List[PaperResult]

class TopicResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    # also the /analyze-yapping request body, so the user-edited topics hit these checks
    topic_id: str = Field(min_length=1, max_length=300)
    topic_en: str = Field(min_length=1, max_length=300)