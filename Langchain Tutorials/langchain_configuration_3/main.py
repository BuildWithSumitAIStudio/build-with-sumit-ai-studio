from langchain.chat_models import init_chat_model

from config import load_settings


def main():

    # Load application configuration
    settings = load_settings()

    # Build provider-specific model identifier
    model_id = (
        f"{settings.model_provider}:"
        f"{settings.model_name}"
    )

    # Initialize LangChain chat model
    model = init_chat_model(
        model_id,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries
    )

    print("\nApplication Configuration")
    print("-------------------------")

    print("Environment:", settings.app_env)
    print("Provider:", settings.model_provider)
    print("Model:", settings.model_name)
    print("Temperature:", settings.temperature)
    print("Max Tokens:", settings.max_tokens)

    # Execute a sample request
    response = model.invoke(
        "Explain why configuration management "
        "is important in AI applications."
    )

    print("\nLLM Response:")
    print(response.content)


if __name__ == "__main__":
    main()
