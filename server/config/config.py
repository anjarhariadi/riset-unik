from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RisetUnik"
    # topic generator: providers are tried in this order, ones without a key are skipped
    llm_providers: str = "groq,gemini"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    google_api_key: str = ""
    gemini_model: str = "gemini-flash-lite-latest"
    s2_api_key: str
    openalex_api_key: str
    m2v_model_id: str = "minishlab/potion-base-8M"

    model_config = SettingsConfigDict(env_file=".env")

@lru_cache
def get_settings():
    return Settings()
