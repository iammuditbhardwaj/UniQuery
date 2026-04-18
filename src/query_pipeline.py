import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

print("FULL RAG PIPELINE STARTED")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# -------- Conversation Memory --------
chat_history = []


# -------- Load FAISS Index --------
def load_index():
    print("Loading FAISS index...")
    index = faiss.read_index("faiss_index.bin")

    print("Loading stored chunks...")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


# -------- Search Function --------
def search(query, index, chunks, top_k=3):
    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")

    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        results.append(chunks[idx])

    return results


# -------- Generate Answer (With Memory) --------
def generate_answer(query, context_chunks):
    global chat_history

    context = "\n\n".join(context_chunks)

    # Build conversation history
    history_text = ""
    for turn in chat_history:
        history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"

    prompt = f"""
You are a helpful university assistant.

Conversation so far:
{history_text}

Use the following context to answer the question.
If the answer is not found in context, say you don't know.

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

    # Save memory
    chat_history.append({
        "user": query,
        "assistant": answer
    })

    # Keep only last 5 turns
    if len(chat_history) > 5:
        chat_history.pop(0)

    return answer


# -------- Main --------
if __name__ == "__main__":
    index, chunks = load_index()

    while True:
        user_query = input("\nAsk your question (or type 'exit'): ")

        if user_query.lower() == "exit":
            break

        retrieved_chunks = search(user_query, index, chunks)

        answer = generate_answer(user_query, retrieved_chunks)

        print("\n🤖 Answer:\n")
        print(answer)
        print("=" * 60)