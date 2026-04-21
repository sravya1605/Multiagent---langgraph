from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    OPENAI_API_KEY: str = "your-openai-api-key-here"
    LLM_MODEL: str = "gpt-3.5-turbo"
    MAX_TOKENS: int = 800
    QUALITY_THRESHOLD: float = 0.75   # Critic score needed to accept answer

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
