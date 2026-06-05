import time

import chromadb
import requests

from app.config import (
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME,
)
from app.logging_config import setup_logger


logger = setup_logger(__name__)


class RetrievalService:
    """
    Creates query embedding using Ollama and retrieves relevant chunks from ChromaDB.
    """

    def __init__(self):
        logger.info("Initializing RetrievalService...")
        logger.info(f"ChromaDB path: {CHROMA_DB_PATH}")
        logger.info(f"Chroma collection: {CHROMA_COLLECTION_NAME}")
        logger.info(f"Ollama URL: {OLLAMA_BASE_URL}")
        logger.info(f"Ollama embedding model: {OLLAMA_EMBEDDING_MODEL}")

        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

        self.collection = self.chroma_client.get_collection(
            name=CHROMA_COLLECTION_NAME
        )

        logger.info(f"Connected to ChromaDB. Collection count: {self.collection.count()}")

    def create_query_embedding(self, question: str) -> list[float]:
        """
        Convert user question into embedding using Ollama.
        """

        logger.info("Creating embedding for user question using Ollama...")
        logger.info(f"Question length: {len(question)} characters")

        start_time = time.time()

        url = f"{OLLAMA_BASE_URL}/api/embed"

        payload = {
            "model": OLLAMA_EMBEDDING_MODEL,
            "input": question,
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=120,
            )

            response.raise_for_status()

        except requests.exceptions.ConnectionError as error:
            logger.error("Could not connect to Ollama.")
            logger.error("Make sure Ollama is running on http://localhost:11434")
            raise error

        except requests.exceptions.Timeout as error:
            logger.error("Ollama embedding request timed out.")
            raise error

        except requests.exceptions.HTTPError as error:
            logger.error("Ollama returned HTTP error.")
            logger.error(f"Response text: {response.text}")
            raise error

        data = response.json()

        embeddings = data.get("embeddings")

        if not embeddings:
            logger.error(f"Ollama response did not contain embeddings: {data}")
            raise ValueError("No embedding returned from Ollama.")

        query_embedding = embeddings[0]

        end_time = time.time()

        logger.info("Question embedding created successfully.")
        logger.info(f"Embedding dimension: {len(query_embedding)}")
        logger.info(f"Ollama embedding time: {end_time - start_time:.2f} seconds")

        return query_embedding

    def search(self, question: str, top_k: int = 5) -> list[dict]:
        """
        Search ChromaDB and return top matching chunks.
        """

        logger.info("Starting retrieval from ChromaDB...")
        logger.info(f"Top K: {top_k}")

        query_embedding = self.create_query_embedding(question)

        logger.info("Submitting query embedding to ChromaDB...")

        start_time = time.time()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        end_time = time.time()

        logger.info(f"ChromaDB query completed in {end_time - start_time:.2f} seconds")

        retrieved_chunks = []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        logger.info(f"Retrieved {len(documents)} chunks from ChromaDB")

        for index, document in enumerate(documents):
            metadata = metadatas[index]
            distance = distances[index]

            logger.info(
                f"Chunk {index + 1}: "
                f"page={metadata.get('page_number')}, "
                f"chunk={metadata.get('chunk_index')}, "
                f"distance={distance}"
            )

            retrieved_chunks.append(
                {
                    "content": document,
                    "source": metadata.get("source"),
                    "page_number": metadata.get("page_number"),
                    "chunk_index": metadata.get("chunk_index"),
                    "distance": distance,
                }
            )

        logger.info("Retrieval step completed.")

        return retrieved_chunks


if __name__ == "__main__":
    retriever = RetrievalService()

    question = "What is pure risk?"

    results = retriever.search(
        question=question,
        top_k=5,
    )

    print("\nRetrieved Chunks Preview:")
    for i, item in enumerate(results, start=1):
        print(f"\nResult {i}")
        print(f"Page: {item['page_number']}")
        print(f"Distance: {item['distance']}")
        print(item["content"][:500])