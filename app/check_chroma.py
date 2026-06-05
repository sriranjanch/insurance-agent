import chromadb
from app.config import CHROMA_DB_PATH, CHROMA_COLLECTION_NAME

print("Chroma path:", CHROMA_DB_PATH)
print("Collection name:", CHROMA_COLLECTION_NAME)

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

print("Available collections:")
for c in client.list_collections():
    print("-", c.name)

collection = client.get_collection(CHROMA_COLLECTION_NAME)
print("Collection count:", collection.count())