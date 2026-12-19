import os

from dataclasses import dataclass
from dotenv import load_dotenv


PROVIDER_API_KEYS = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass(frozen=True)
class AppSettings:

    app_env: str
    model_provider: str
    model_name: str

    temperature: float
    max_tokens: int
    timeout_seconds: int
    max_retries: int


def load_settings() -> AppSettings:

    # Identify application environment
    app_env = os.getenv(
        "APP_ENV",
        "development"
    ).strip().lower()

    if app_env == "development":

        load_dotenv(
            ".env.development",
            override=False
        )

    elif app_env != "production":

        raise ValueError(
            f"Unsupported environment: {app_env}"
        )

    # Read model configuration
    provider = os.getenv(
        "MODEL_PROVIDER", ""
    ).strip().lower()

    if provider not in PROVIDER_API_KEYS:

        raise ValueError(
            f"Unsupported provider: {provider}"
        )

    model_name = os.getenv("MODEL_NAME", "").strip()

    if not model_name:
        raise RuntimeError("MODEL_NAME is required")

    # Validate API key availability
    api_key_env = PROVIDER_API_KEYS[provider]

    if not os.getenv(api_key_env):

        raise RuntimeError(
            f"Missing required environment variable: "
            f"{api_key_env}"
        )

    # Read and validate model parameters
    try:

        temperature = float(
            os.getenv("TEMPERATURE", "0.2")
        )

        max_tokens = int(
            os.getenv("MAX_TOKENS", "400")
        )

        timeout_seconds = int(
            os.getenv("TIMEOUT_SECONDS", "30")
        )

        max_retries = int(
            os.getenv("MAX_RETRIES", "2")
        )

    except ValueError as exc:

        raise RuntimeError(
            "Invalid model parameter configuration"
        ) from exc

    if (
        temperature < 0
        or max_tokens <= 0
        or timeout_seconds <= 0
        or max_retries < 0
    ):
        raise ValueError(
            "Model parameters contain invalid values"
        )

    return AppSettings(
        app_env=app_env,
        model_provider=provider,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries
    )
