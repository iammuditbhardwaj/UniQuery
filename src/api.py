from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

# -----------------------------
# Initialize App
# -----------------------------
app = FastAPI(title="University RAG API")

# Global variables (initialized later)
model = None
index = None
chunks = None
chat_history = []


# -----------------------------
# Startup Event (Load Resources Safely)
# -----------------------------
@app.on_event("startup")
def load_resources():
    global model, index, chunks

    print("🚀 Loading models and FAISS index...")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("faiss_index.bin")

    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    print("✅ System Ready")


# -----------------------------
# Request Schema
# -----------------------------
class QueryRequest(BaseModel):
    question: str


# -----------------------------
# Search Function
# -----------------------------
def search(query, top_k=3):
    global chat_history, model, index, chunks

    if chat_history:
        last_user_question = chat_history[-1]["user"]
        enhanced_query = last_user_question + " " + query
    else:
        enhanced_query = query

    query_vector = model.encode([enhanced_query])
    query_vector = np.array(query_vector).astype("float32")
    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, top_k)

    return [chunks[idx] for idx in indices[0]]


# -----------------------------
# Answer Generation
# -----------------------------
def generate_answer(query, context_chunks):
    global chat_history

    context = "\n\n".join(context_chunks)

    history_text = ""
    for turn in chat_history:
        history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"

    prompt = f"""
You are a helpful university assistant.

Conversation so far:
{history_text}

Use the following context to answer the question.
If answer is not found in context, say you don't know.

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response["message"]["content"]

    chat_history.append({
        "user": query,
        "assistant": answer
    })

    if len(chat_history) > 5:
        chat_history.pop(0)

    return answer

@app.get("/")
def home():
    return {"message": "University RAG API is running 🚀"}
# -----------------------------
# API Endpoint
# -----------------------------
@app.post("/chat")
def chat(request: QueryRequest):
    retrieved_chunks = search(request.question)
    answer = generate_answer(request.question, retrieved_chunks)
    return {"answer": answer}