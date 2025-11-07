import os
import glob
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Folder containing your .txt documents
DOCS_DIR = "docs"

# Load embedding model
MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -----------------------------
# Load documents from folder
# -----------------------------
def load_docs():
    docs = []
    paths = []

    for file_path in glob.glob(os.path.join(DOCS_DIR, "*.txt")):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
                if text:
                    docs.append(text)
                    paths.append(os.path.basename(file_path))
        except Exception as e:
            print("Error reading:", file_path, e)

    return docs, paths


# Load on import
DOC_TEXTS, DOC_PATHS = load_docs()
DOC_EMBEDS = MODEL.encode(DOC_TEXTS, normalize_embeddings=True) if DOC_TEXTS else None


# -----------------------------
# Retrieval function
# -----------------------------
def retrieve(query, top_k=5):
    """Return top-k most relevant document chunks."""
    if DOC_EMBEDS is None or len(DOC_TEXTS) == 0:
        return []

    q_embed = MODEL.encode([query], normalize_embeddings=True)
    sims = cosine_similarity(q_embed, DOC_EMBEDS)[0]
    idxs = np.argsort(sims)[::-1][:top_k]

    results = []
    for rank, i in enumerate(idxs, start=1):
        results.append({
            "rank": rank,
            "text": DOC_TEXTS[i],
            "source": DOC_PATHS[i],
            "score": float(sims[i])
        })
    return results


# -----------------------------
# Build LLM prompt
# -----------------------------
def build_prompt(question, retrieved):
    context = ""

    for i, r in enumerate(retrieved):
        context += f"[{i+1}] {r['text'][:800]}\n\n"

    prompt = f"""
You are a compliance assistant for Indian startups.
Answer ONLY using the provided context.
If the context does not contain the answer, say:
"Information not available in the provided sources."

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
"""

    return prompt
