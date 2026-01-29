import streamlit as st
import os
from chatbot import fetch_pdf_text, get_text_chunks, vector_store, user_input

st.set_page_config(page_title="PDF Insights Bot", layout="wide")
st.title("Chat with PDF using Groq")

with st.sidebar:
    st.header("Document Setup")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if st.button("Build Knowledge"):
        if uploaded_file:
            with open("temp_file.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Processing..."):
                raw_text = fetch_pdf_text("temp_file.pdf")
                chunks = get_text_chunks(raw_text)
                vector_store(chunks)
                st.success("Database Ready!")

        else:
            st.error("Please upload a file first!!")

st.write("---")
query = st.text_input("Ask a question about the document.")

if query:
    with st.spinner("Querying Groq..."):
        response = user_input(query)
        answer_text = response.get("output_text", "")
        clean_answer = answer_text.replace("\\n", "\n")

        st.markdown("### Response:")
        st.markdown(clean_answer)