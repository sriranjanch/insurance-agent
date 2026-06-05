from google import genai
from app.config import (
    GEMINI_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_EMBEDDING_MODEL,
)

# Create Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)

# Test 1: Generate normal text response
response = client.models.generate_content(
    model=GEMINI_CHAT_MODEL,
    contents="Explain health insurance deductible in one simple sentence."
)

print("Gemini Response:")
print(response)

print("\n" + "-" * 50 + "\n")


# Test 2: Generate embedding vector
embedding_response = client.models.embed_content(
    model=GEMINI_EMBEDDING_MODEL,
    contents="What is a health insurance deductible?"
)

embedding_values = embedding_response.embeddings[0].values

print("Embedding generated successfully.")
print("Embedding vector length:", len(embedding_values))
print("First 5 values:", embedding_values[:])