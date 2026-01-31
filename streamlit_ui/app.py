import os
import requests
import streamlit as st

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8001/rag/answer")

st.set_page_config(page_title="System Design Interview Assistant", layout="wide")
st.title("🧠 System Design Interview Assistant (RAG + LLaMA)")

question = st.text_input("Question", placeholder="e.g., Design a URL shortener")
constraints = st.text_area("Constraints (optional)", placeholder="e.g., 100M DAU, low latency, global")

col1, col2 = st.columns([1, 1])
with col1:
    top_k = st.slider("Top-K retrieval", 2, 10, 5)

if st.button("Generate Answer"):
    if not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            r = requests.post(FASTAPI_URL, json={
                "question": question,
                "constraints": constraints or None,
                "top_k": top_k
            }, timeout=180)

        if r.status_code != 200:
            st.error(f"FastAPI error: {r.status_code}")
        else:
            data = r.json()
            st.subheader("Answer")
            st.write(data["answer"])

            with st.expander("Retrieved Context"):
                for i, c in enumerate(data.get("context_used", []), 1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(c)
