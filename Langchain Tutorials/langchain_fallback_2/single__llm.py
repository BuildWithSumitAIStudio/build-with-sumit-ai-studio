from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
load_dotenv()


# Primary model: OpenAI
openai_model = init_chat_model(
    "openai:gpt-4.1-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

response = openai_model.invoke(
    "Explain RAG in simple terms."
)

print("Response From Model = ",
      response.response_metadata["model_name"])
print("Response = ", response.content)
