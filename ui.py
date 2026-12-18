import streamlit as st
from rag import ask, col

st.set_page_config(page_title="AskMyDocs", page_icon="📚", layout="wide")
st.title("📚 AskMyDocs")
st.caption("RAG over your PDFs - answers only from indexed chunks")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Top-k chunks", 1, 8, 4)
    max_dist = st.slider("Max distance", 0.2, 0.8, 0.48, 0.01)
    strict = st.toggle("Strict mode", True)

    st.divider()
    metas = col.get().get("metadatas") or []
    sources = sorted({m["source"] for m in metas if m})
    st.write("**Indexed documents**")
    for s in sources:
        n = sum(1 for m in metas if m["source"] == s)
        st.write(f"- {s} ({n} chunks)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("data"):
            d = m["data"]
            st.caption(f"grounding: {d['grounding']} | chunks: {len(d['sources'])}")
            if d.get("warning"):
                st.warning(d["warning"])
            if d["sources"]:
                with st.expander("Sources"):
                    for s in d["sources"]:
                        st.markdown(f"**[{s['rank']}] {s['source']} chunk {s['chunk_index']}** - distance {s['distance']}")
                        st.code(s["text"][:500])

if q := st.chat_input("Ask a question about the documents..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            r = ask(q, k=k, max_distance=max_dist, strict=strict)
        st.markdown(r["answer"])
        st.caption(f"grounding: {r['grounding']} | chunks: {len(r['sources'])}")
        if r.get("warning"):
            st.warning(r["warning"])
        if r["sources"]:
            with st.expander("Sources"):
                for s in r["sources"]:
                    st.markdown(f"**[{s['rank']}] {s['source']} chunk {s['chunk_index']}** - distance {s['distance']}")
                    st.code(s["text"][:500])

    st.session_state.messages.append({"role": "assistant", "content": r["answer"], "data": r})
