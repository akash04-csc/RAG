import streamlit as st
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="American Express Report Analyser", layout="wide")

# Load PDF
@st.cache_data
def load_pdf(pdf_path):
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        # Convert to DataFrame
        df = pd.DataFrame([{
            "text": doc.page_content,
            "page": doc.metadata.get("page", None)
        } for doc in documents])
        
        return df
    except FileNotFoundError:
        st.error(f"PDF file not found: {pdf_path}")
        return None

# Create or load vector store
@st.cache_resource
def load_vector_store(df):
    if df is None or df.empty:
        return None
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )
    documents = []
    
    for idx, text in df['text'].astype(str).items():
        chunks = splitter.split_text(text)
        for chunk in chunks:
            documents.append(
                Document(page_content=chunk, metadata={"row_index": idx})
            )
    
    if not documents:
        return None
    
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(documents, embeddings)
    return db.as_retriever()

# Load data
df = load_pdf("Amex_Report.pdf")

if df is None:
    st.error("Unable to load PDF. Please check the file path.")
    st.stop()

retriever = load_vector_store(df)

if retriever is None:
    st.error("Unable to create vector store. Please check the PDF content.")
    st.stop()

# Setup model
llm = ChatOllama(model="llama3.2:1b")

# Streamlit UI
st.title("🔍 American Express Report Analyser")

query = st.text_input("Enter your requirement (e.g., 'Give a summary of the report')")

if query:
    with st.spinner("Finding most relevant sections..."):
        try:
            # Retrieve relevant documents
            docs = retriever.invoke(query)
            
            if not docs:
                st.warning("No relevant documents found.")
            else:
                # Get unique row indices and avoid duplicates
                row_indices = list({doc.metadata.get("row_index", 0) for doc in docs})
                top_df = df.loc[row_indices].head(10)
                
                # Build context text
                context_text = ""
                for _, row in top_df.iterrows():
                    # Handle missing columns gracefully
                    context_text += f"""
Text: {row.get('text', 'N/A')[:500]}
Page: {row.get('page', 'N/A')}
---
"""
                
                # System prompt
                system_prompt = """You are a helpful assistant analyzing a business report. 
From the provided context, answer the user's question clearly and concisely.
Use only information from the context provided.
If the context doesn't contain relevant information, say you don't have enough information to answer.

Context:
{}""".format(context_text)
                
                # Get response from LLM
                response = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=query)
                ])
                
                # Display results
                st.markdown("### 📊 Analysis Results")
                st.markdown(response.content)
                
                # Show source information
                with st.expander("📄 View Source Pages"):
                    st.dataframe(
                        top_df[['page', 'text']].head(10),
                        use_container_width=True,
                        height=400
                    )
        
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            st.info("Make sure Ollama is running with the required models (llama3.2:1b and nomic-embed-text)")
