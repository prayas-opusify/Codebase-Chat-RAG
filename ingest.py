from pathlib import Path
from typing import List, Tuple
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

"""
Ingest Python source files from the local `flask/` directory into a Qdrant collection.

Steps:
- Walk the `flask/` directory and read all `.py` files.
- Split content into overlapping chunks for better retrieval.
- Embed chunks using SentenceTransformer embeddings.
- Create the Qdrant collection if it doesn't exist and upsert points with payloads.
"""

# Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "flask"
SOURCE_DIR = Path("flask")  # relative to repository root


def ensure_collection(client: QdrantClient, encoder: SentenceTransformerEmbeddings, collection_name: str) -> None:
    """Create the collection with correct vector size if it does not exist."""
    # Determine embedding size dynamically
    vector_size = len(encoder.embed_query("dimension probe"))

    try:
        client.get_collection(collection_name=collection_name)
        # Collection exists
        return
    except Exception:
        # Create collection if not found
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )


def collect_documents(base_dir: Path) -> List[Tuple[str, str]]:
    """Collect (text, source_path) pairs from all Python files in base_dir."""
    if not base_dir.exists():
        raise FileNotFoundError(
            f"Source directory '{base_dir}' not found. Please clone the Flask repo into '{base_dir}'."
        )

    py_files = sorted([p for p in base_dir.rglob("*.py") if p.is_file()])
    docs: List[Tuple[str, str]] = []

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for path in py_files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            # Skip files that can't be read
            continue

        for chunk in splitter.split_text(text):
            docs.append((chunk, str(path)))

    return docs


def build_points(encoder: SentenceTransformerEmbeddings, docs: List[Tuple[str, str]]) -> List[PointStruct]:
    """Embed text chunks and create Qdrant PointStructs with payloads."""
    texts = [t for t, _ in docs]
    vectors = encoder.embed_documents(texts)

    points: List[PointStruct] = []
    for (text, source), vector in zip(docs, vectors):
        payload = {"source": source, "text": text}
        points.append(
            PointStruct(id=str(uuid4()), vector=vector, payload=payload)
        )
    return points


def ingest() -> None:
    client = QdrantClient(QDRANT_URL)
    encoder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    ensure_collection(client, encoder, COLLECTION_NAME)

    print(f"Scanning '{SOURCE_DIR}' for Python files...")
    docs = collect_documents(SOURCE_DIR)
    if not docs:
        print("No Python files found to ingest. Ensure the Flask repository is present under 'flask/'.")
        return

    print(f"Preparing embeddings for {len(docs)} chunks...")
    points = build_points(encoder, docs)

    print(f"Upserting {len(points)} points into Qdrant collection '{COLLECTION_NAME}' at {QDRANT_URL}...")
    # Upsert in reasonably sized batches to avoid very large payloads
    batch_size = 256
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)

    print("Ingestion complete.")


if __name__ == "__main__":
    ingest()