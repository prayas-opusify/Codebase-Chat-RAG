import os
import subprocess
from pathlib import Path
from typing import List, Tuple

import gradio as gr
from qdrant_client import QdrantClient
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.schema import Document
from langchain_community.vectorstores import Qdrant as QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration ---
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
DEFAULT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "flask")
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K_DEFAULT = int(os.environ.get("TOP_K", "5"))
SERVER_DIR = Path(os.environ.get("SERVER_DIR", "server"))

# --- Initialize Clients (once) ---
client = QdrantClient(QDRANT_URL)
embeddings = SentenceTransformerEmbeddings(model_name=MODEL_NAME)


def list_collections() -> List[str]:
    try:
        cols = client.get_collections().collections
        return [c.name for c in cols]
    except Exception:
        return []


def get_vectorstore(collection_name: str) -> QdrantVectorStore:
    # Configure to use 'text' as the content payload key to match existing payloads
    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embeddings=embeddings,
        content_payload_key="text",
    )


def _extract_text(payload: dict) -> str | None:
    """Try several common keys to extract the stored text from payload."""
    if payload is None:
        return None
    for key in ("text", "page_content", "content", "document"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def retrieve(query: str, k: int, collection_name: str) -> List[Document]:
    """Retrieve top-k chunks by querying Qdrant directly and building Documents safely."""
    if not query.strip():
        return []
    # Validate collection exists
    if collection_name not in list_collections():
        raise ValueError(f"Collection '{collection_name}' does not exist. Click 'Refresh Collections' if you just created it.")

    query_vec = embeddings.embed_query(query)
    res = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        limit=k,
        with_payload=True,
        with_vectors=False,
    )

    docs: List[Document] = []
    for p in res.points:
        payload = p.payload or {}
        text = _extract_text(payload)
        if not isinstance(text, str):
            # Skip malformed points with no text
            continue
        # Build metadata from payload but avoid duplicating large text
        meta = {k: v for k, v in (payload or {}).items() if k not in {"text", "page_content"}}
        score = getattr(p, "score", None)
        if score is not None:
            meta["score"] = score
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def format_results(docs: List[Document], collection_name: str | None = None) -> str:
    if not docs:
        return "No results found."
    header = f"--- Top Matches (collection: {collection_name}) ---\n" if collection_name else "--- Top Matches ---\n"
    out_lines: List[str] = [header]
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "")
        score = d.metadata.get("score")  # may be absent depending on retriever
        score_str = f" (score: {score:.4f})" if isinstance(score, (float, int)) else ""
        out_lines.append(f"{i}. Source: {src}{score_str}")
        out_lines.append("\n" + d.page_content.strip() + "\n")
        out_lines.append("------------------------------\n")
    return "\n".join(out_lines)


def search_fn(query: str, k: int, collection_name: str) -> str:
    try:
        docs = retrieve(query, k, collection_name)
        return format_results(docs, collection_name)
    except Exception as e:
        return f"Error: {e}"


# ---------------- Ingestion Helpers ----------------
def ensure_server_dir() -> None:
    SERVER_DIR.mkdir(parents=True, exist_ok=True)


def repo_name_from_url(url: str) -> str:
    base = url.rstrip("/").split("/")[-1]
    if base.endswith(".git"):
        base = base[:-4]
    return base or "repo"


def git_clone_or_update(url: str, dest: Path) -> Tuple[bool, str]:
    """Clone the repo if dest doesn't exist; otherwise pull. Returns (ok, log)."""
    try:
        if dest.exists() and (dest / ".git").exists():
            # git pull
            cmd = ["git", "-C", str(dest), "pull", "--ff-only"]
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            return True, f"Updated existing repo at {dest}\n{out}"
        else:
            if dest.exists():
                # If directory exists but not a git repo, we can still attempt 'git clone' into subdir
                # Use dest as-is; ensure empty
                pass
            cmd = ["git", "clone", url, str(dest)]
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
            return True, f"Cloned into {dest}\n{out}"
    except subprocess.CalledProcessError as e:
        return False, f"Git error:\n{e.output}"


def collect_text_chunks(root: Path) -> Tuple[List[str], List[dict]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts: List[str] = []
    metas: List[dict] = []
    for path in root.rglob("*.py"):
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for chunk in splitter.split_text(content):
            texts.append(chunk)
            metas.append({"source": str(path)})
    return texts, metas


def index_repo(url: str, collection_name: str) -> str:
    if not url.strip():
        return "Please provide a repository URL."
    ensure_server_dir()
    dest = SERVER_DIR / repo_name_from_url(url)
    ok, log = git_clone_or_update(url, dest)
    if not ok:
        return log

    texts, metas = collect_text_chunks(dest)
    if not texts:
        return f"No Python files found to index in {dest}."

    vs = get_vectorstore(collection_name)
    try:
        vs.add_texts(texts=texts, metadatas=metas)
    except Exception:
        # If the collection doesn't exist or schema mismatch, create a fresh one via from_texts
        QdrantVectorStore.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metas,
            collection_name=collection_name,
            url=QDRANT_URL,
            content_payload_key="text",
        )
    return f"Indexed {len(texts)} chunks into collection '{collection_name}'.\nRepository path: {dest}\n\nGit log:\n{log}"


with gr.Blocks(title="Codebase RAG Search (LangChain + Qdrant)") as demo:
    gr.Markdown("""
    # Codebase RAG Search
    - Ingest: Clone a repo and index it into a Qdrant collection.
    - Search: Query any collection using semantic search.
    """)

    with gr.Tab("Search"):
        with gr.Row():
            collections_dd = gr.Dropdown(choices=list_collections(), value=DEFAULT_COLLECTION, label="Collection", interactive=True)
            refresh_btn = gr.Button("Refresh Collections")
        with gr.Row():
            query_in = gr.Textbox(label="Question", placeholder="How do you define a route in Flask?", lines=2)
        with gr.Row():
            k_in = gr.Slider(1, 20, value=TOP_K_DEFAULT, step=1, label="Top K")
        submit_btn = gr.Button("Search")
        results_out = gr.Markdown()

        refresh_btn.click(fn=lambda: gr.update(choices=list_collections()), inputs=None, outputs=[collections_dd])
        submit_btn.click(fn=search_fn, inputs=[query_in, k_in, collections_dd], outputs=[results_out])
        query_in.submit(fn=search_fn, inputs=[query_in, k_in, collections_dd], outputs=[results_out])

    with gr.Tab("Ingest"):
        gr.Markdown("Clone a repository and index it into Qdrant.")
        with gr.Row():
            repo_url_in = gr.Textbox(label="Git Repository URL", placeholder="https://github.com/pallets/flask.git")
        with gr.Row():
            collection_in = gr.Textbox(label="Collection Name", placeholder="my-repo-collection", value="my-repo")
        ingest_btn = gr.Button("Clone & Index")
        ingest_log = gr.Markdown()

        def ingest_action(url: str, coll: str):
            coll = (coll or repo_name_from_url(url)).strip() or "repo"
            msg = index_repo(url, coll)
            # After indexing, refresh collections dropdown
            return msg, gr.update(choices=list_collections(), value=coll)

        ingest_btn.click(fn=ingest_action, inputs=[repo_url_in, collection_in], outputs=[ingest_log, collections_dd])


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
