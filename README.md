@'
# AskMyDocs-RAG

RAG-based document Q&A assistant with source citations, a cosine-distance refusal gate, grounding checks, and a documented failure analysis.

## Features
- PDF ingestion, chunking (450 chars, 100 overlap), and ChromaDB vector store using cosine distance
- Embeddings: `BAAI/bge-small-en-v1.5` (normalized)
- Local LLM generation via Ollama (`llama3.2`, temperature 0.0)
- Retrieval gate: chunks with cosine distance > `max_distance` (default 0.48) are dropped before calling the LLM
- Refuses out-of-scope questions with `sources: 0` when no chunk passes the threshold
- Grounding score + citation check surfaced as warnings in the UI
- Streamlit chat UI with sidebar controls (top-k, max distance, strict mode) and expandable source chunks
- Pytest suite for relevant queries and out-of-scope refusals
- Distance calibration script (`calibrate.py`) and failure log (`FAILURES.md`)

## Architecture
PDF -> chunks -> normalized bge-small-en-v1.5 embeddings -> ChromaDB (cosine) -> top-k retrieval -> distance threshold gate -> strict grounded prompt -> Ollama llama3.2 -> answer + sources + grounding score

## Requirements
- Windows / macOS / Linux
- Python 3.11+
- Ollama installed and running locally with `llama3.2` pulled

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2