import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# --------------------------------
# Page Configuration
# --------------------------------
st.set_page_config(
    page_title="C++ RAG Chatbot",
    layout="wide"
)

st.title("💬 C++ RAG Chatbot using Ollama")

# --------------------------------
# Load and Process Documents
# --------------------------------
@st.cache_resource
def load_vectorstore():

    # Load text file
    loader = TextLoader(
        "C++_Introduction.txt",
        encoding="utf-8"
    )

    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    final_docs = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector database
    db = FAISS.from_documents(
        final_docs,
        embeddings
    )

    return db


# Load database
db = load_vectorstore()

# --------------------------------
# Load Ollama Model
# --------------------------------
llm = Ollama(
    model="gemma2:2b"
)

# --------------------------------
# Chat Interface
# --------------------------------
user_question = st.text_input(
    "Ask a question about C++:"
)

if user_question:

    with st.spinner("Thinking..."):

        # Retrieve relevant chunks
        docs = db.similarity_search(
            user_question,
            k=3
        )

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are a helpful C++ tutor.

Answer the question using only the provided context.
If the answer is not available in the context, say:
"I could not find the answer in the provided document."

Context:
{context}

Question:
{user_question}

Answer:
"""

        # Generate answer
        response = llm.invoke(prompt)

        st.subheader("Answer")
        st.write(response)

        # Optional: Show retrieved context
        with st.expander("Retrieved Context"):
            st.write(context)