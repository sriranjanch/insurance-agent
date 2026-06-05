import re
import time
from pathlib import Path

import chromadb
import requests
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import (
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    CHROMA_DB_PATH,
    RAW_DATA_PATH,
    CHROMA_COLLECTION_NAME,
)


def clean_text(text: str) -> str:
    """
    Clean text extracted from the PDF.
    """

    # Replace strange PDF object character if present
    text = text.replace("\uFFFC", " ")

    # Remove repeated spaces, tabs, and newlines
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def find_pdf_file() -> Path:
    """
    Find LOMA PDF inside data/raw folder.
    """

    raw_path = Path(RAW_DATA_PATH)

    possible_files = [
        raw_path / "LOMA 280.pdf",
        raw_path / "LOMA 280(1).pdf",
    ]

    for file_path in possible_files:
        if file_path.exists():
            return file_path

    raise FileNotFoundError(
        "LOMA PDF not found. Please place 'LOMA 280.pdf' inside data/raw folder."
    )


def read_pdf_pages(pdf_path: Path) -> list[dict]:
    """
    Read PDF page by page.
    """

    print(f"Reading PDF: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_data = []

    for page_index, page in enumerate(reader.pages):
        page_number = page_index + 1

        raw_text = page.extract_text() or ""
        cleaned_text = clean_text(raw_text)

        if cleaned_text:
            pages_data.append(
                {
                    "page_number": page_number,
                    "text": cleaned_text,
                }
            )

    print(f"Total pages with text: {len(pages_data)}")
    return pages_data


def create_recursive_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    Create RecursiveCharacterTextSplitter.

    It tries to keep paragraphs and sentences together before splitting smaller.
    """

    return RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )


def create_chunks_from_pages(pages_data: list[dict]) -> list[dict]:
    """
    Convert PDF pages into chunks using RecursiveCharacterTextSplitter.
    """

    text_splitter = create_recursive_text_splitter()
    all_chunks = []

    for page in pages_data:
        page_number = page["page_number"]
        page_text = page["text"]

        page_chunks = text_splitter.split_text(page_text)

        for chunk_index, chunk_text in enumerate(page_chunks):
            cleaned_chunk = clean_text(chunk_text)

            if cleaned_chunk:
                all_chunks.append(
                    {
                        "text": cleaned_chunk,
                        "metadata": {
                            "source": "LOMA 280.pdf",
                            "page_number": page_number,
                            "chunk_index": chunk_index,
                            "embedding_model": OLLAMA_EMBEDDING_MODEL,
                        },
                    }
                )

    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks


def embed_texts_with_ollama(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a batch of texts using Ollama.

    Ollama runs locally at http://localhost:11434.
    """

    url = f"{OLLAMA_BASE_URL}/api/embed"

    payload = {
        "model": OLLAMA_EMBEDDING_MODEL,
        "input": texts,
    }

    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()

    data = response.json()

    embeddings = data.get("embeddings")

    if not embeddings:
        raise ValueError(f"No embeddings returned from Ollama. Response: {data}")

    return embeddings


def reset_chroma_collection(chroma_client) -> None:
    """
    Delete existing Chroma collection.

    This prevents duplicate ID errors and avoids mixing Gemini embeddings
    with Ollama embeddings.
    """

    try:
        chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
        print(f"Deleted existing collection: {CHROMA_COLLECTION_NAME}")
    except Exception:
        print("No existing collection found. Creating a new one.")


def store_chunks_in_chroma(chunks: list[dict]) -> None:
    """
    Store chunks, metadata, and Ollama embeddings in ChromaDB.
    """

    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    reset_chroma_collection(chroma_client)

    collection = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME
    )

    print(f"Using Chroma collection: {CHROMA_COLLECTION_NAME}")
    print(f"Using Ollama embedding model: {OLLAMA_EMBEDDING_MODEL}")

    # Keep batch size small for local Ollama stability
    batch_size = 10

    for start_index in range(0, len(chunks), batch_size):
        batch = chunks[start_index:start_index + batch_size]

        documents = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]

        ids = [
            f"loma_280_page_{item['metadata']['page_number']}_chunk_{item['metadata']['chunk_index']}"
            for item in batch
        ]

        print(
            f"Embedding and storing chunks "
            f"{start_index + 1} to {start_index + len(batch)} "
            f"of {len(chunks)}"
        )

        try:
            embeddings = embed_texts_with_ollama(documents)

            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot connect to Ollama. Please make sure Ollama is running."
            )

        except requests.exceptions.HTTPError as error:
            raise RuntimeError(
                f"Ollama API error: {error}. "
                f"Check if model '{OLLAMA_EMBEDDING_MODEL}' is pulled."
            )

        # Small pause so local machine does not get overloaded
        time.sleep(0.2)

    print("All chunks stored successfully in ChromaDB.")
    print(f"Final ChromaDB count: {collection.count()}")


def main():
    """
    Main ingestion pipeline.

    Flow:
    1. Find LOMA PDF
    2. Read PDF pages
    3. Split text using RecursiveCharacterTextSplitter
    4. Generate embeddings locally using Ollama
    5. Store chunks and embeddings in ChromaDB
    """

    pdf_path = find_pdf_file()

    pages_data = read_pdf_pages(pdf_path)

    chunks = create_chunks_from_pages(pages_data)

    store_chunks_in_chroma(chunks)


if __name__ == "__main__":
    main()