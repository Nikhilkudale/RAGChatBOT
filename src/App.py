import streamlit as st
from pypdf import PdfReader

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


st.title("📄 Chat with PDF")


# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)


# Extract text from PDF
def extract_text(pdf):

    reader = PdfReader(pdf)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted

    return text


# Split text into chunks
def get_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,      # smaller chunks = less RAM
        chunk_overlap=30
    )

    return splitter.split_text(text)


# Load embedding model ONLY ONCE
@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# Create vector database ONLY ONCE
@st.cache_resource
def create_vectorstore(chunks):

    embeddings = load_embeddings()

    vectorstore = FAISS.from_texts(
        chunks,
        embedding=embeddings
    )

    return vectorstore


# Run only after PDF upload
if uploaded_file:

    st.success("PDF Uploaded Successfully!")

    
    # Extract text
    raw_text = extract_text(uploaded_file)

    
    # Split into chunks
    chunks = get_chunks(raw_text)

    
    # Create vector DB
    vectorstore = create_vectorstore(chunks)

    
    # Ask question
    question = st.text_input("Ask Question")

    
    if question:

        # Search similar chunks
        docs = vectorstore.similarity_search(
            question,
            k=3
        )

        st.write("### Relevant Answer")

        
        # Show best answer
        st.write(docs[0].page_content)

