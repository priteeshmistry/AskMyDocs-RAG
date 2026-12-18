# Failure Analysis Log

This document tracks observed failures, root causes, and fixes during development of AskMyDocs-RAG.

| # | Failure observed | Root cause | Fix / mitigation | Status |
|---|---|---|---|---|
| 1 | Out-of-scope questions were answered instead of refused | Top-k retrieval always sent 4 chunks to the LLM regardless of relevance; prompt alone was too weak | Added cosine-distance threshold gate before calling the LLM | Resolved |
| 2 | Relevant queries (e.g. skills) falsely refused after adding `max_distance=0.5` | MiniLM (`all-MiniLM-L6-v2`) cosine distances were compressed on short CV chunks: relevant best 0.56-0.76 vs irrelevant best 0.82-0.96, so 0.5 rejected valid chunks | Calibrated with `calibrate.py`; switched embedder to `BAAI/bge-small-en-v1.5` with normalized embeddings; re-calibrated (relevant best 0.37-0.46, irrelevant best 0.49-0.53); set `max_distance=0.48` | Resolved |
| 3 | "What is the attendance policy?" passed one chunk at `max_distance=0.5` | Borderline irrelevant chunk had distance 0.490 (< 0.5) | Lowered default threshold to 0.48; query now refused before LLM call with `sources: 0` | Resolved |
| 4 | Grounded answers sometimes lacked inline `[1]` citations | LLM ignored citation instruction on some outputs | Added citation check in `ask()`; UI surfaces warning "Answer has no inline citations." Also tried stricter prompt wording | Mitigated |
| 5 | "What is the candidate's education?" refused even though best distance was 0.4618 | Experimental lexical-overlap gate cleared `kept` when no literal query word appeared in chunk | Removed lexical gate after diagnosing with `debug_edu.py`; threshold gate alone handles current corpus | Resolved |
| 6 | Warning text displayed `Ã¢â€°Â¤ 0.48` in UI | Non-ASCII `<=` character corrupted by PowerShell UTF-8 handling | Replaced with ASCII `<=` in `rag.py` | Resolved |

| 7 | "What is the attendance policy?" passed chunk 10 (`| Verify Credential`, 19 chars) | Tiny junk chunk from PDF layout matched almost any query at distance 0.4377 | Added minimum chunk length filter: `len(part.strip()) >= 50` in `chunk()`; re-indexed (9 chunks) | Resolved |
| 8 | Education falsely refused at `max_distance=0.45` | Best education chunk is 0.4618; threshold 0.45 rejected it | Reverted threshold to 0.48; for LLM-level refusals, return `sources: []` so refused answers don't expose unused chunks | Resolved |

| 9 | "give me python code to print hello world" returned hallucinated code | Query contained "Python" so 4 CV chunks passed the threshold; LLM answered from training data | Strict mode now blocks answers with grounding < 0.5, returns refusal with `sources: 0`, and warns "Blocked by strict mode" | Resolved |

## Known tradeoff

At `max_distance=0.48`, recall is reduced for some relevant queries:
- "skills" keeps 2 of 4 retrieved chunks (next chunk at 0.491)
- "education" keeps 1 of 4 retrieved chunks (next chunk at 0.486)

This tradeoff favors refusal precision over full recall. A larger document corpus would widen the relevant/irrelevant distance gap and allow a better-calibrated threshold.

## Reproducibility

Run `python calibrate.py` to re-check distance separation after any changes to chunk size, embedding model, or documents. Run `python -m pytest tests/ -v` before and after changes.
