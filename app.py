import streamlit as st
import uuid
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.memory import ConversationBufferMemory

# -----------------------------
# 1. Load Persisted ChromaDB
# -----------------------------
embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_function
)

retriever = db.as_retriever(search_kwargs={"k": 3})

# -----------------------------
# 2. Streamlit App Setup
# -----------------------------
st.set_page_config(page_title=" Local RAG Chatbot", layout="wide")
st.title(" Local RAG Chatbot")

# Sidebar: Select LLM
model_choice = st.sidebar.radio("Choose LLM:", ["LLaMA 3 (8B)", "Mistral (7B)"])
if model_choice == "LLaMA 3 (8B)":
    llm = Ollama(model="llama3:latest") 
else:
    llm = Ollama(model="mistral:latest")

# Sidebar: Session Handling
if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# -----------------------------
# 3. Custom RAG Prompt
# -----------------------------
prompt_template = """
You are a helpful assistant. Use the following context to answer the question.
- Only use information from the context.
- If the answer is not in the context, say: "I don’t know".
- Do not guess or make up information.
- Keep answers concise and accurate.

Context:
{context}

Question: {question}

Answer:
"""

RAG_PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# -----------------------------
# 4. Memory + Conversational RAG Chain
# -----------------------------
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    combine_docs_chain_kwargs={"prompt": RAG_PROMPT}
)

# -----------------------------
# 5. Chat UI
# -----------------------------
user_input = st.chat_input("Ask a question about the documents...")

if user_input:
    response = qa_chain.invoke({"question": user_input})
    answer = response["answer"]

    # Save to session history
    st.session_state.chat_history.append(("User", user_input))
    st.session_state.chat_history.append(("Bot", answer))

# Display chat history
for role, msg in st.session_state.chat_history:
    if role == "User":
        st.chat_message("user").write(msg)
    else:
        st.chat_message("assistant").write(msg)
