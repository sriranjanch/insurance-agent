import requests

from app.config import OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL


def get_ollama_embedding(text: str) -> list[float]:
    """
    Generate embedding using Ollama local API.
    """

    url = f"{OLLAMA_BASE_URL}/api/embed"

    payload = {
        "model": OLLAMA_EMBEDDING_MODEL,
        "input": text,
    }

    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()

    # /api/embed returns embeddings as a list of vectors
    embedding = data["embeddings"][0]

    return embedding


if __name__ == "__main__":
    text = "Insurance is a way to transfer financial risk."

    embedding = get_ollama_embedding(text)

    print("Ollama embedding generated successfully.")
    print("Model:", OLLAMA_EMBEDDING_MODEL)
    print("Embedding dimension:", len(embedding))
    print("First 5 values:", embedding[:5])