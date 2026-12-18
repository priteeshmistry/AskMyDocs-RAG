from rag import retrieve

QUERIES = [
    # (question, is_expected_to_be_answerable)
    ("What are the candidate skills?", True),
    ("What databases does the candidate know?", True),
    ("What certifications does the candidate have?", True),
    ("What is the candidate's education?", True),
    ("Who won the 2018 World Cup?", False),
    ("What is the attendance policy?", False),
    ("Explain quantum entanglement.", False),
]

for q, relevant in QUERIES:
    _, _, distances, metas = retrieve(q, 5)
    tag = "RELEVANT  " if relevant else "IRRELEVANT"
    print(f"\n{tag} | {q}")
    for m, d in zip(metas, distances):
        print(f"    chunk {m['chunk_index']:>2}  distance={d:.3f}  sim={1 - d:.3f}")