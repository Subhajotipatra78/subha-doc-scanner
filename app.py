import asyncio
import os
import sys
import streamlit as st

try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except FileNotFoundError:
    pass

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from agent_client import run_agent_query

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Subha Doc Scanner", page_icon="📄", layout="wide")
st.title("📄 Subha Doc Scanner")
st.caption("LangGraph + MCP + ChromaDB RAG")

with st.sidebar:
    st.header("Upload & Scan Document")
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "csv", "txt", "md", "docx", "png", "jpg", "jpeg", "webp"],
    )

    if uploaded_file is not None:
        save_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("Scan & Index Document", type="primary", use_container_width=True):
            with st.spinner(f"Scanning '{uploaded_file.name}' via MCP..."):
                prompt = f"Scan and index the document located at '{save_path}'."
                answer, tools_used = asyncio.run(run_agent_query(prompt))
                st.success(answer)
                if tools_used:
                    with st.expander("MCP Tools Called"):
                        for t in tools_used:
                            st.code(t, language="text")

    st.divider()
    if st.button("List Indexed Documents", use_container_width=True):
        with st.spinner("Checking vector store via MCP..."):
            answer, _ = asyncio.run(run_agent_query("List all indexed documents."))
            st.info(answer)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.form("question_form", clear_on_submit=True):
    col1, col2 = st.columns([6, 1])
    with col1:
        user_prompt = st.text_input(
            "Ask a question",
            placeholder="Ask a question about your scanned documents...",
            label_visibility="collapsed",
        )
    with col2:
        submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

if submitted and user_prompt.strip():
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.spinner("Agent thinking & calling MCP tools..."):
        answer, tools_used = asyncio.run(run_agent_query(user_prompt))
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "tools": tools_used}
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tools"):
            with st.expander("MCP Tools Called"):
                for t in msg["tools"]:
                    st.code(t, language="text")