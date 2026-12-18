import os, re, hashlib
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import ollama

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

MODEL = "llama3.2"
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})

def load_pdf(path: str) -> str:
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)

def chunk(text: str, size: int = 450, overlap: int = 100) -> list[str]:
    out, i = [], 0
    while i < len(text):
        part = text[i:i + size]
        if len(part.strip()) >= 50:
            out.append(part)
        i += size - overlap
    return out

def make_id(filename: str, idx: int) -> str:
    h = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]
    return f"{h}_{idx}"

def index_docs(docs_dir: str = "docs"):
    existing = col.get()["ids"]
    if existing:
        col.delete(ids=existing)

    ids, docs, embs, metas = [], [], [], []
    pdfs = sorted(Path(docs_dir).glob("*.pdf"))
    for pdf in pdfs:
        text = load_pdf(str(pdf))
        chunks = chunk(text)
        if not chunks:
            print(f"âš ï¸  {pdf.name}: no extractable text")
            continue
        for i, c in enumerate(chunks):
            ids.append(make_id(pdf.name, i))
            docs.append(c)
            embs.append(embedder.encode(c, normalize_embeddings=True).tolist())
            metas.append({"source": pdf.name, "chunk_index": i})
    if ids:
        col.add(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
    print(f"Indexed {len(ids)} chunks from {len(pdfs)} PDFs")

def retrieve(question: str, k: int = 4):
    q_emb = embedder.encode(question, normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[q_emb], n_results=k)
    return (
        res["documents"][0],
        res["ids"][0],
        res["distances"][0],
        res["metadatas"][0],
    )

STOP = set("the a an and or of to in is are was were be been being that this these those it its as at by for from with on".split())

def grounding_score(answer: str, context: str) -> float:
    ans_words = [w for w in re.findall(r"[a-zA-Z0-9]+", answer.lower()) if w not in STOP and len(w) > 2]
    ctx_words = set(re.findall(r"[a-zA-Z0-9]+", context.lower()))
    if not ans_words:
        return 1.0
    return sum(1 for w in ans_words if w in ctx_words) / len(ans_words)

REFUSAL = "I don't know. The indexed documents do not contain enough information to answer this."

def ask(question: str, k: int = 4, model: str = MODEL, max_distance: float = 0.48, strict: bool = True):
    chunks, ids, distances, metas = retrieve(question, k)
    kept = [(c, i, d, m) for c, i, d, m in zip(chunks, ids, distances, metas) if d <= max_distance]

    if kept:
        best_d = min(d for _, _, d, _ in kept)
        if False:
            kept = []   # borderline distance + no word overlap => treat as out of scope

    if not kept:
        return {
            "answer": REFUSAL,
            "sources": [],
            "grounding": 1.0,
            "refused": True,
            "warning": f"No chunk passed the distance threshold (â‰¤ {max_distance}).",
        }

    context = "\n\n".join(f"[{i+1}] {c}" for i, (c, _, _, _) in enumerate(kept))
    prompt = f"""You are a strict document question-answering assistant.

RULES:
1. Answer ONLY using the Context below. Do NOT use outside knowledge.
2. Every factual sentence MUST end with a citation like [1] or [2].
3. Quote exact phrases from the Context where possible.
4. If the Context does not contain the answer, reply with exactly: "I don't know."
5. Do not guess. Do not summarize beyond what the Context says.

Context:
{context}

Question: {question}

Answer:"""

    out = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    answer = out["message"]["content"].strip()

    is_refusal = answer.lower().startswith("i don't know") or answer.lower().startswith("i do not know")
    gscore = grounding_score(answer, context)
    has_citation = bool(re.search(r"\[\d+\]", answer))

    warning = None
    if strict and not is_refusal:
        if gscore < 0.5:
            is_refusal = True
            answer = REFUSAL
            warning = f"Blocked by strict mode: low grounding score ({gscore:.2f})."
        elif not has_citation:
            warning = "Answer has no inline citations."

    sources_out = [] if is_refusal else [
        {"rank": i + 1, "source": m["source"], "chunk_index": m["chunk_index"], "distance": round(d, 4), "text": c}
        for i, (c, _, d, m) in enumerate(kept)
    ]

    return {
        "answer": answer,
        "sources": sources_out,
        "grounding": round(gscore, 3),
        "refused": is_refusal,
        "warning": warning,
    }

LEX_STOP = set("the a an and or of to in is are was were be been being that this these those it its as at by for from with on what which who whom whose how why when where does do did candidate candidates".split())

def lexical_overlap(question: str, chunks: list[str]) -> int:
    q_words = {w for w in re.findall(r"[a-zA-Z]{3,}", question.lower()) if w not in LEX_STOP}
    ctx = " ".join(chunks).lower()
    return sum(1 for w in q_words if w in ctx)



