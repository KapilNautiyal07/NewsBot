import os
import streamlit as st
import pickle
import time
from dotenv import load_dotenv

# LangChain + Hugging Face imports
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_community.llms import HuggingFaceHub
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Streamlit UI
st.title("🤖 NewsBot: News Research Tool (Hugging Face Edition)")
st.sidebar.title("📰 Enter News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_huggingface.pkl"

main_placeholder = st.empty()

# --- Initialize Hugging Face model ---
# You can use any suitable model from HF Hub (flan-t5, mistral, etc.)
llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-large",
    temperature=0.7,
    max_length=512,
    task="text2text-generation"
)
chat_model = ChatHuggingFace(llm=llm)


# --- Process URLs and create FAISS vector store ---
if process_url_clicked:
    loader = UnstructuredURLLoader(urls=[u for u in urls if u.strip() != ""])
    main_placeholder.text("🕓 Loading data from URLs...")
    data = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000,
        chunk_overlap=100,
    )
    main_placeholder.text("🧩 Splitting text into chunks...")
    docs = text_splitter.split_documents(data)

    main_placeholder.text("⚙️ Creating embeddings with Hugging Face...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)

    main_placeholder.text("💾 Saving FAISS index...")
    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

    st.success("✅ URLs processed and stored successfully!")

# --- Question Answering Section ---
query = st.text_input("💬 Ask a question about the articles:")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever)

        result = chain({"question": query}, return_only_outputs=True)

        st.header("🧠 Answer:")
        st.write(result.get("answer", "No answer found."))

        sources = result.get("sources", "")
        if sources:
            st.subheader("📚 Sources:")
            for source in sources.split("\n"):
                st.write(source)