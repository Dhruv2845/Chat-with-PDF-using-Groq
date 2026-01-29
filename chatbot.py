import streamlit as st
import os
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_classic.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
collection_name = os.getenv("CHROMA_COLLECTION_NAM")

chroma_client = chromadb.PersistentClient(path="./VectorDB")
embeddings = SentenceTransformerEmbeddings(
    model_name = "all-MiniLM-L6-V2",
    model_kwargs = {'local_files_only' : True}
    )

def fetch_pdf_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()
    return document

def get_text_chunks(raw_text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
    chunks = text_splitter.split_documents(raw_text)
    return chunks

def vector_store(chunks):
    vector_store = Chroma.from_documents(
        chunks,
        embedding = embeddings,
        persist_directory = "chromadb_index"
    )
    vector_store.persist()

def get_conversational_chain():
    prompt_template = """
    Answer the question in a very detailed way as the context is provided. Use that context to learn and then answer the question as detailed as possible.
    If the answer is not provided in the context, don't give false answers. Just say "The context provided does not match with the question asked.".\n
    context: \n{context}\n
    question: \n{question}\n

    Answer:
    """

    model = ChatGroq(
        api_key = groq_api_key,
        model_name = "openai/gpt-oss-120b",
        temperature = 0.2,
        max_tokens = 1024
    )

    prompt = PromptTemplate(template = prompt_template, input_variables = ["context", "question"])
    chain = load_qa_chain(model, chain_type = "stuff", prompt = prompt)

    return chain

def user_input(user_query):
    new_db = Chroma(persist_directory="chromadb_index", embedding_function=embeddings)
    docs = new_db.similarity_search(user_query)

    chain = get_conversational_chain()
    response = chain(
        {"input_documents":docs, "question":user_query},
        return_only_outputs = True
    )

    return response

def main():
    # base_path = os.path.dirname(__file__) 
    # pdf_docs = os.path.join(base_path, "pdf", "Impact_of_modern_technology_in_education.pdf")
    
    raw_text = fetch_pdf_text("temp_file.pdf")
    text_chunks = get_text_chunks(raw_text)
    vector_store(text_chunks)

    user_query = input()
    if user_query:
        user_input(user_query)

if __name__ == "__main__":
    main()
