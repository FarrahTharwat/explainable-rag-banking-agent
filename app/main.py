"""
Streamlit front end.

Shows: question input, generated answer, source chunks used,
claim-level attribution (which source text each claim came from,
and how well it's supported), and an escalation flag when the
weakest claim isn't well grounded.

Usage: streamlit run app/main.py
"""

import sys
from pathlib import Path

# streamlit run only puts app/'s own directory on sys.path, not the project
# root, so `import src...` fails unless we add it ourselves.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.graph.build_graph import build_graph

st.set_page_config(page_title="Explainable RAG Banking Agent")
st.title("Explainable RAG Banking Agent")
st.caption("Ask a question in Arabic or English about CBE consumer protection circulars.")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

query = st.text_input(
    "Your question",
    placeholder="What happens if I break my savings certificate early?",
)

if st.button("Ask") and query.strip():
    with st.spinner("Retrieving and generating a grounded answer..."):
        try:
            result = st.session_state.graph.invoke({"query": query, "k": 5})
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            result = None

    if result:
        if result.get("escalate"):
            st.warning("This question has been flagged for human review (low confidence).")
        else:
            st.success("Answer grounded in retrieved source text.")

        st.subheader("Answer")
        st.write(result.get("answer_text") or "_No answer could be generated from the available source text._")

        st.metric("Overall confidence", f"{result.get('confidence', 0):.2f}")

        st.subheader("Claims and their sources")
        chunks_by_id = {c["chunk_id"]: c for c in result.get("chunks", [])}
        attributions = result.get("attributions", [])

        if not attributions:
            st.write("_No claims were generated for this question._")

        for a in attributions:
            chunk = chunks_by_id.get(a.get("source_chunk_id"))
            icon = "✅" if a.get("supported") else "⚠️"
            with st.expander(f"{icon} {a['text']}  (score: {a['score']:.2f})"):
                if chunk:
                    st.caption(f"Source: {chunk['metadata'].get('section', 'Unknown section')}")
                    st.write(chunk["text"])
                else:
                    st.write("_Source chunk not found._")
