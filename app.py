"""Local demo for Enterprise Knowledge RAG."""
import streamlit as st
from common import json_ready
from enterprise_rag import run

st.set_page_config(page_title="Enterprise Knowledge RAG",layout="wide")
st.title("Enterprise Knowledge RAG")
st.caption("Synthetic data | Educational business case | Human review")
st.info("Answer internal policy questions with cited document evidence and abstention.")
use_llm=st.sidebar.checkbox("Use configured local Ollama model",disabled=not True)
if st.button("Run evaluation",type="primary"):
    try:
        with st.spinner("Running the demo"):
            result=json_ready(run(use_llm=use_llm))
        st.subheader("Evaluation")
        st.json(result["evaluation"])
        st.subheader("Decision support")
        st.write(result["decision"])
        with st.expander("Full example outputs"):
            st.json(result)
    except Exception as exc:
        st.error(str(exc))
