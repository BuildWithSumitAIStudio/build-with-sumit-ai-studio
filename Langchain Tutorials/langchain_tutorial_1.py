from langchain.chat_models import init_chat_model

GROQ_API_KEY="YOUR GROQ API KEY"

model = init_chat_model(
    model="groq:openai/gpt-oss-120b", api_key=GROQ_API_KEY
)

feedback = """
The product quality is excellent,
but delivery was very slow.
"""

response = model.invoke(
    f"""
    Classify the following customer feedback
    as Positive, Negative, or Neutral.

    Feedback: {feedback}

    Return the classification with a
    one-line explanation.
    """
)

print(response.content)
