import streamlit as st
from rag import retrieve, build_prompt
from hf_llm import generate_llm_answer

st.set_page_config(page_title="Startup Compliance Assistant", layout="wide")
st.title("Startup Compliance Assistant 🇮🇳")
st.caption("RAG chatbot using Mistral-7B-Instruct-v0.3 via Hugging Face")

if "history" not in st.session_state:
    st.session_state.history = []

q = st.chat_input("Ask about DPIIT, GST, Income Tax, MCA, Labour, EPFO…")
if q:
    st.session_state.history.append(("user", q))
    hits = retrieve(q, top_k=5)
    prompt = build_prompt(q, hits)
    answer = generate_llm_answer(prompt)
    st.session_state.history.append(("assistant", answer))
    st.session_state.history.append(("sources", hits))

for role, msg in st.session_state.history:
    if role == "user":
        st.chat_message("user").write(msg)
    elif role == "assistant":
        st.chat_message("assistant").markdown(msg)
    else:
        with st.expander("Sources retrieved"):
            for h in msg:
                st.markdown(f"**[{h['rank']}]** {h['source']} — score {h['score']:.3f}")
