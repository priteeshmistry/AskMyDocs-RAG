from rag import ask

RELEVANT = [
    ("What are the candidate skills?", "Java"),
    ("What databases does the candidate know?", "PostgreSQL"),
    ("What certifications does the candidate have?", "freeCodeCamp"),
    ("What is the candidate's education?", None),
]

REFUSALS = [
    "Who won the 2018 World Cup?",
    "What is the attendance policy?",
    "Explain quantum entanglement.",
]

def test_relevant_queries():
    for q, expected in RELEVANT:
        r = ask(q)
        assert not r["refused"], f"Unexpected refusal for: {q}"
        assert r["sources"], f"No sources for: {q}"
        assert r["grounding"] >= 0.5, f"Low grounding for: {q} -> {r['grounding']}"
        if expected:
            assert expected.lower() in r["answer"].lower(), f"Missing '{expected}' in: {r['answer']}"

def test_out_of_scope_refused():
    for q in REFUSALS:
        r = ask(q)
        assert r["refused"], f"Should have refused: {q}"
        assert len(r["sources"]) == 0, f"Expected threshold gate to drop all chunks for: {q}"
