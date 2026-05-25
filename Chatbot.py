import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import ArxivLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

import google.generativeai as genai
from arxiv import HTTPError


# =========================
# LOAD ENV
# =========================
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    st.error("❌ Please set GOOGLE_API_KEY in .env file")
    st.stop()

genai.configure(api_key=API_KEY)

# Stable model
model = genai.GenerativeModel("models/gemini-flash-latest")


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Research RAG Chatbot", layout="wide")

st.title("📚 Research Paper Assistant (RAG)")
st.write("Conversational Research Assistant (Chat Mode)")


# =========================
# SAFE ARXIV LOADER (FIX)
# =========================
def safe_arxiv_load(loader, retries=3):
    for i in range(retries):
        try:
            time.sleep(3)  # polite delay
            return loader.load()
        except HTTPError:
            wait_time = 5 * (i + 1)
            st.warning(f"⚠️ arXiv rate limit hit. Retrying in {wait_time}s...")
            time.sleep(wait_time)

    st.error("❌ Failed to fetch from arXiv. Try again later.")
    return []


# =========================
# SUBQUERY GENERATION
# =========================
def generate_subqueries(query):
    prompt = f"""
    Generate 3 short academic search queries for:

    {query}
    """
    try:
        res = model.generate_content(prompt)
        return [line.strip("-•123. ") for line in res.text.split("\n") if line.strip()][:3]
    except:
        return [query]


# =========================
# DETECT PAPER
# =========================
def detect_paper(query, docs):
    query = query.lower()

    for i, doc in enumerate(docs):
        title = doc.metadata.get("Title", "").lower()

        if f"paper {i+1}" in query:
            return i

        if title and title[:20] in query:
            return i

    return None


# =========================
# BUILD CHATBOT (FIXED)
# =========================
@st.cache_resource(show_spinner=False)
def build_chatbot(field):

    # Reduced load to avoid rate limit
    loader = ArxivLoader(
        query=field,
        load_max_docs=5,
        load_all_available_meta=True
    )

    docs = safe_arxiv_load(loader)

    if not docs:
        return None, []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    def ask_question(query, chat_history):

        selected_idx = detect_paper(query, docs)

        if selected_idx is not None:
            selected_title = docs[selected_idx].metadata.get("Title", "")

            context_docs = [
                c for c in chunks
                if selected_title in c.metadata.get("Title", "")
            ][:6]

            source = f"Paper {selected_idx+1}: {selected_title}"

        else:
            subqueries = generate_subqueries(query)

            all_docs = []
            for sq in subqueries:
                time.sleep(1)  # prevent rapid calls
                all_docs.extend(retriever.invoke(sq))

            unique_docs = list({d.page_content: d for d in all_docs}.values())
            context_docs = unique_docs[:6]
            source = "Multiple papers"

        context = "\n\n".join([doc.page_content for doc in context_docs])
        history = "\n".join(chat_history[-6:])

        prompt = f"""
        You are a research assistant.

        RULES:
        - Use ONLY provided context
        - No hallucination
        - If not found → say "Not found in context"

        Conversation:
        {history}

        Context:
        {context}

        Question:
        {query}

        Provide:
        - Answer
        - Key Insights
        - Research Ideas
        """

        response = model.generate_content(prompt)
        return response.text, source

    return ask_question, docs


# =========================
# SESSION STATE
# =========================
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
    st.session_state.docs = None
    st.session_state.chat_history = []


# =========================
# INPUT FIELD
# =========================
field = st.text_input("🔍 Enter research field (be specific):")


# =========================
# BUILD BUTTON (FIXED)
# =========================
if st.button("Generate Papers & Build Chatbot"):
    if field:
        if st.session_state.qa_chain is None:
            with st.spinner("Building chatbot..."):
                qa_chain, docs = build_chatbot(field)
                st.session_state.qa_chain = qa_chain
                st.session_state.docs = docs
                st.session_state.chat_history = []
            st.success("✅ Ready!")
        else:
            st.info("⚡ Chatbot already built. Start chatting!")


# =========================
# SHOW PAPERS
# =========================
if st.session_state.docs:
    st.subheader("📄 Top Papers")
    for i, doc in enumerate(st.session_state.docs):
        st.write(f"**Paper {i+1}:** {doc.metadata.get('Title')}")
        st.write(f"Authors: {doc.metadata.get('Authors')}")
        st.write("---")


# =========================
# CHAT UI
# =========================
if st.session_state.qa_chain:
    st.subheader("💬 Chat")

    # Display history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        elif msg["role"] == "assistant":
            with st.chat_message("assistant"):
                st.write(msg["content"])
                st.markdown(f"📌 *{msg['source']}*")

    # Input box
    user_query = st.chat_input("Ask your question...")

    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, source = st.session_state.qa_chain(
                    user_query,
                    [m["content"] for m in st.session_state.chat_history]
                )
                st.write(response)
                st.markdown(f"📌 *{source}*")

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response,
            "source": source
        })