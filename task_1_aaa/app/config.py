from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""  # If set, use Anthropic API (fast); otherwise fall back to CLI
    api_key: str = ""  # Optional endpoint protection
    claude_model: str = "claude-sonnet-4-6"
    claude_cli_timeout: int = 150
    claude_cli_replan_timeout: int = 90

    # GCP / Gemini settings
    gemini_api_key: str = ""  # Gemini API key (from aistudio.google.com/apikey) — simplest option
    gcp_project_id: str = ""  # GCP project ID — for Vertex AI (alternative to API key)
    gcp_region: str = "europe-west1"  # Vertex AI region
    gemini_model: str = "gemini-2.5-flash"
    use_gemini: bool = False  # Master switch: Gemini-first, Claude fallback
    gemini_for_replan: bool = False  # Use Gemini for re-plans too (start conservative)

    class Config:
        env_file = (".env", ".env.local")  # .env.local overrides .env
        extra = "ignore"  # Allow extra env vars without error


settings = Settings()
