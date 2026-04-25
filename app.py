# ===============================
# app.py
# Smart Upgraded Agentic RAG PDF Chatbot
# Run: streamlit run app.py
# ===============================

import os
import hashlib
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
print(os.getenv("SERPAPI_API_KEY"))

# ==================================================
# Imports
# ==================================================
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SerpAPIWrapper

# ==================================================
# Streamlit Config
# ==================================================
st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")
st.title("RAG PDF Chatbot")

# ==================================================
# Session State
# ==================================================
defaults = {
    "messages": [],
    "vectorstore": None,
    "pdf_hash": None,
    "pages": 0,
    "chunks": 0,
    "mode": "-"
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==================================================
# Model
# ==================================================
MODEL_NAME = "gpt-4o"

# ==================================================
# Cached Resources
# ==================================================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

@st.cache_resource
def load_llm():
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=0
    )

embeddings = load_embeddings()
llm = load_llm()

# ==================================================
# Utility Functions
# ==================================================
def file_hash(uploaded_file):
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


def load_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name

    loader = PyPDFLoader(path)
    docs = loader.load()      # page by page
    return docs


def create_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=150
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks):
    return FAISS.from_documents(chunks, embeddings)


# ==================================================
# Smart Query Rewrite
# ==================================================
def smart_query(question):

    # Handle short queries directly
    if len(question.split()) <= 2:
        return f"Explain {question} in detail from the uploaded document"

    prompt = f"""
Rewrite the user question for best semantic retrieval from PDF.

Question:
{question}

Return only rewritten query.
"""
    try:
        return llm.invoke(prompt).content.strip()
    except:
        return question


# ==================================================
# Retrieval
# ==================================================
def retrieve_docs(query, k):

    if k == 0:
        return []

    # Better than similarity search
    docs = st.session_state.vectorstore.max_marginal_relevance_search(
        query,
        k=k
    )

    return docs


# ==================================================
# Generate Answer
# ==================================================
def generate_answer(question, docs):

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
Use ONLY the context below.

If answer exists:
Return clear concise answer.

If partial answer exists:
Use available information.

If no answer:
Return ONLY NOT_FOUND

Context:
{context}

Question:
{question}
"""

    try:
        ans = llm.invoke(prompt).content.strip()
        return ans
    except:
        return "NOT_FOUND"


# ==================================================
# Validate Answer
# ==================================================
def valid_answer(ans):

    if not ans:
        return False

    if len(ans.strip()) < 8:
        return False

    if "NOT_FOUND" in ans.upper():
        return False

    return True


# ==================================================
# Web Search
# ==================================================
import os

def web_search(question):
    try:
        key = os.getenv("SERPAPI_API_KEY")
        if not key:
            return "SERPAPI_API_KEY missing"

        search = SerpAPIWrapper(serpapi_api_key=key)
        result = search.run(question)
        return result

    except Exception as e:
        return f"Web search error: {str(e)}"


# ==================================================
# Pages Used
# ==================================================
def get_pages(docs):
    pages = set()

    for d in docs:
        page = d.metadata.get("page", 0) + 1
        pages.add(page)

    return sorted(list(pages))


# ==================================================
# Sidebar
# ==================================================
with st.sidebar:

    st.header("⚙️ Controls")

    top_k = st.slider("Top K Retrieval", 0, 4, 3)

    show_chunks = st.checkbox("Show Retrieved Chunks")

    st.markdown("---")
    st.write("Model:", MODEL_NAME)
    st.write("Pages:", st.session_state.pages)
    st.write("Chunks:", st.session_state.chunks)
    st.write("Mode:", st.session_state.mode)

    st.write(
        "Vector DB:",
        "✅ Ready" if st.session_state.vectorstore else "❌"
    )

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ==================================================
# Upload PDF
# ==================================================
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    current_hash = file_hash(uploaded_file)

    if st.session_state.pdf_hash != current_hash:

        with st.spinner("Loading PDF..."):

            docs = load_pdf(uploaded_file)
            chunks = create_chunks(docs)
            db = build_vectorstore(chunks)

            st.session_state.vectorstore = db
            st.session_state.pdf_hash = current_hash
            st.session_state.pages = len(docs)
            st.session_state.chunks = len(chunks)

        st.success("✅ Vector Store is Ready")

    else:
        st.info("Using cached vector DB")


# ==================================================
# Chat History
# ==================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ==================================================
# Chat Input
# ==================================================
question = st.chat_input("Ask your question")

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            final_answer = ""

            # ==========================================
            # K=0 Direct Web Search
            # ==========================================
            if top_k == 0:

                web = web_search(question)

                if web:
                    final_answer = f"🌐 Answer from Web Search\n\n{web}"
                    st.session_state.mode = "Web"
                else:
                    final_answer = "❌ Answer not available"

            else:

                # ======================================
                # Step 1 Smart Query Rewrite
                # ======================================
                improved_query = smart_query(question)

                # ======================================
                # Step 2 Retrieve
                # ======================================
                docs = retrieve_docs(improved_query, top_k)

                if show_chunks:
                    with st.expander("Retrieved Chunks"):
                        for i, d in enumerate(docs, 1):
                            pg = d.metadata.get("page", 0) + 1
                            st.write(f"Chunk {i} | Page {pg}")
                            st.write(d.page_content[:500])
                            st.divider()

                # ======================================
                # Step 3 Try PDF Answer First
                # ======================================
                if docs:

                    ans = generate_answer(question, docs)

                    if valid_answer(ans):

                        pages = get_pages(docs)

                        final_answer = (
                            f"📄 Answer from PDF (Pages {pages})\n\n{ans}"
                        )

                        st.session_state.mode = "PDF"

                # ======================================
                # Step 4 Fallback Retrieval
                # ======================================
                if final_answer == "":

                    second_query = f"{question} explain features details"

                    docs2 = retrieve_docs(second_query, top_k)

                    ans2 = generate_answer(question, docs2)

                    if valid_answer(ans2):

                        pages = get_pages(docs2)

                        final_answer = (
                            f"🔁 Fallback Answer from PDF (Pages {pages})\n\n{ans2}"
                        )

                        st.session_state.mode = "Fallback"

                # ======================================
                # Step 5 Web Search
                # ======================================
                if final_answer == "":

                    web = web_search(question)

                    if web:
                        final_answer = f"🌐 Answer from Web Search\n\n{web}"
                        st.session_state.mode = "Web"
                    else:
                        final_answer = "❌ Answer not available in PDF or Web"

            st.markdown(final_answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": final_answer}
    )
