import os
import tempfile

import streamlit as st
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="American Express Report Analyser", layout="wide")

DEFAULT_PDF_PATH = "Amex_Report.pdf"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"


# ---------- Loading ----------

@st.cache_data(show_spinner=False)
def load_pdf(pdf_path: str):
    """Load a PDF from disk and return a DataFrame of page text."""
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        df = pd.DataFrame([
            {
                "text": doc.page_content,
                "page": doc.metadata.get("page", None),
            }
            for doc in documents
        ])
        return df
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None


@st.cache_resource(show_spinner=False)
def load_vector_store(df_json: str):
    """Build a FAISS retriever from a JSON-serialized DataFrame.

    We pass a JSON string (not the DataFrame itself) as the cache key so
    Streamlit can hash it reliably.
    """
    df = pd.read_json(df_json)
    if df is None or df.empty:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    documents = []

    for idx, text in df["text"].astype(str).items():
        chunks = splitter.split_text(text)
        for chunk in chunks:
            documents.append(Document(page_content=chunk, metadata={"row_index": idx}))

    if not documents:
        return None

    try:
        embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)
        db = FAISS.from_documents(documents, embeddings)
    except Exception as e:
        st.error(
            "Could not create embeddings. Make sure Ollama is running "
            f"and the 'nomic-embed-text' model is pulled.\n\nDetails: {e}"
        )
        return None

    return db.as_retriever()


# ---------- UI ----------

st.title("🔍 American Express Report Analyser")

with st.sidebar:
    st.header("Report Source")
    uploaded_file = st.file_uploader("Upload a PDF report", type=["pdf"])
    st.caption(
        f"If no file is uploaded, the app will look for "
        f"'{DEFAULT_PDF_PATH}' in the current directory."
    )

# Resolve which PDF path to use
pdf_path = None
if uploaded_file is not None:
    tmp_dir = tempfile.mkdtemp()
    pdf_path = os.path.join(tmp_dir, uploaded_file.name)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
elif os.path.exists(DEFAULT_PDF_PATH):
    pdf_path = DEFAULT_PDF_PATH

if pdf_path is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

with st.spinner("Loading report..."):
    df = load_pdf(pdf_path)

if df is None or df.empty:
    st.error("Unable to load PDF. Please check the file and try again.")
    st.stop()

with st.spinner("Indexing report for search..."):
    retriever = load_vector_store(df.to_json())

if retriever is None:
    st.error(
        "Unable to create the search index. Check that Ollama is running "
        "locally (`ollama serve`) and that the 'nomic-embed-text' model "
        "is available (`ollama pull nomic-embed-text`)."
    )
    st.stop()

st.success(f"Loaded report with {len(df)} page(s). Ask a question below.")

query = st.text_input("Enter your requirement (e.g., 'Give a summary of the report')")

if query:
    with st.spinner("Finding most relevant sections..."):
        try:
            docs = retriever.invoke(query)

            if not docs:
                st.warning("No relevant documents found.")
            else:
                row_indices = sorted({doc.metadata.get("row_index", 0) for doc in docs})
                row_indices = [i for i in row_indices if i in df.index]
                top_df = df.loc[row_indices].head(10)

                context_text = ""
                for _, row in top_df.iterrows():
                    text_val = str(row.get("text", "N/A"))[:500]
                    context_text += f"\nText: {text_val}\nPage: {row.get('page', 'N/A')}\n---\n"

                system_prompt = (
                    "You are a helpful assistant analyzing a business report.\n"
                    "From the provided context, answer the user's question clearly and concisely.\n"
                    "Use only information from the context provided.\n"
                    "If the context doesn't contain relevant information, say you don't have "
                    "enough information to answer.\n\n"
                    f"Context:\n{context_text}"
                )

                llm = ChatOllama(model="llama3.2:1b", base_url=OLLAMA_BASE_URL)
                response = llm.invoke(
                    [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=query),
                    ]
                )

                st.markdown("### 📊 Analysis Results")
                st.markdown(response.content)

                with st.expander("📄 View Source Pages"):
                    st.dataframe(
                        top_df[["page", "text"]].head(10),
                        use_container_width=True,
                        height=400,
                    )

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.info(
                "Make sure Ollama is running (`ollama serve`) with the required "
                "models pulled: `ollama pull llama3.2:1b` and "
                "`ollama pull nomic-embed-text`."
            )