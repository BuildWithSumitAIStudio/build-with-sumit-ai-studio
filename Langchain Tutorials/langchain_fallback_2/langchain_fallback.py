from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
load_dotenv()


# Primary model: OpenAI
openai_model = init_chat_model(
    "openai:gpt-4.1-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

# Fallback model: GROQ
groq_model = init_chat_model(
    "groq:openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
)


from openai import (
    APIConnectionError,
    RateLimitError,
    InternalServerError
)

reliable_model = openai_model.with_fallbacks(
    [groq_model],
    exceptions_to_handle=(
        APIConnectionError,
        RateLimitError,
        InternalServerError
    )
)

response = reliable_model.invoke(
    "Explain RAG in simple terms."
)

print("Response From Model = ",
      response.response_metadata["model_name"])
print("Response = ", response.content)
