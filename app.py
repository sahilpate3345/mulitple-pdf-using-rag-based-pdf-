import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
from datetime import datetime
import asyncio

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate

# Fix asyncio loop error for Streamlit
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# ------------------ TEXT EXTRACTION ------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            content = page.extract_text()
            if content:
                text += content
    return text

# ------------------ TEXT SPLITTING ------------------
def get_text_chunks(text):
    if not text or not text.strip():
        return []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    print(f"✅ Created {len(chunks)} chunks.")
    return chunks

# ------------------ VECTOR STORE CREATION ------------------
def get_vector_store(text_chunks):
    if not text_chunks:
        raise ValueError("No valid text chunks found for FAISS embedding.")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    print("✅ FAISS index created and saved locally.")
    return vector_store

# ------------------ QA CHAIN ------------------
def get_conversational_chain(api_key):
    prompt_template = """
    Use the given context to answer the question in detail.
    If the answer is not present in the context, say "Answer not available in the provided context."
    Context:\n{context}\n
    Question:\n{question}\n
    Answer:
    """
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=api_key
    )
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# ------------------ USER QUERY HANDLER ------------------
def user_input(user_question, api_key, pdf_docs, conversation_history):
    if not api_key or not pdf_docs:
        st.warning("Please upload PDFs and provide a Google API key.")
        return

    text = get_pdf_text(pdf_docs)
    text_chunks = get_text_chunks(text)
    if not text_chunks:
        st.error("No text found in uploaded PDFs.")
        return

    get_vector_store(text_chunks)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    docs = new_db.similarity_search(user_question)
    chain = get_conversational_chain(api_key)
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    response_output = response['output_text'].strip()

    # Remove unwanted lines
    unwanted_phrases = [
        "your resume contains",
        "your document contains",
        "the pdf contains",
        "here is what i found",
        "your file contains",
        "the following information",
        "based on the provided document",
        "this document contains"
    ]
    lines = response_output.splitlines()
    cleaned_lines = [line for line in lines if not any(phrase in line.lower() for phrase in unwanted_phrases)]
    response_output = "\n".join(cleaned_lines).strip()
    if not response_output:
        response_output = "Answer not available in the provided context."

    # Save chat history
    pdf_names = [pdf.name for pdf in pdf_docs]
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conversation_history.append(
        (user_question, response_output, "Gemini 2.5 Flash", timestamp, ", ".join(pdf_names))
    )

    # Display chat
    st.markdown(
        f"""
        <style>
            .chat-message {{
                padding: 1.2rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
                display: flex;
            }}
            .chat-message.user {{ background-color: #2b313e; }}
            .chat-message.bot {{ background-color: #475063; }}
            .chat-message .avatar img {{
                width: 60px;
                height: 60px;
                border-radius: 50%;
                object-fit: cover;
            }}
            .chat-message .message {{
                width: 80%;
                padding-left: 1rem;
                color: white;
                white-space: pre-wrap;
            }}
        </style>
        <div class="chat-message user">
            <div class="avatar"><img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png"></div>
            <div class="message">{user_question}</div>
        </div>
        <div class="chat-message bot">
            <div class="avatar"><img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp"></div>
            <div class="message">{response_output}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Download chat history
    if conversation_history:
        df = pd.DataFrame(conversation_history, columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>📥 Download conversation</button></a>'
        st.sidebar.markdown(href, unsafe_allow_html=True)

# ------------------ MAIN APP ------------------
def main():
    st.set_page_config(page_title="Chat with PDFs", page_icon="📚")
    st.header("💬 Chat with Multiple PDFs (RAG using Gemini 2.5 Flash + FAISS)")

    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []

    st.sidebar.title("📂 Options")
    api_key = st.sidebar.text_input("Enter your Google API Key:")
    st.sidebar.markdown("[Get your API key here](https://ai.google.dev/)")
    pdf_docs = st.sidebar.file_uploader("Upload Multiple PDF Files", accept_multiple_files=True)

    if st.sidebar.button("🧠 Process PDFs"):
        if pdf_docs:
            with st.spinner("Processing your PDFs..."):
                text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(text)
                if not chunks:
                    st.sidebar.error("No readable text found in PDFs!")
                else:
                    get_vector_store(chunks)
                    st.sidebar.success(f"✅ Processed {len(pdf_docs)} PDF(s) successfully!")
        else:
            st.sidebar.warning("Please upload at least one PDF.")

    if st.sidebar.button("🔄 Reset Chat"):
        st.session_state.conversation_history = []
        st.sidebar.success("Chat history cleared!")

    user_question = st.text_input("Ask something from your uploaded PDFs:")

    if user_question and api_key:
        user_input(user_question, api_key, pdf_docs, st.session_state.conversation_history)
    elif user_question and not api_key:
        st.warning("Please enter your Google API key to proceed.")

if __name__ == "__main__":
    main()
