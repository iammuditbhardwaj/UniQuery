print("SCRIPT STARTED")

import os
import faiss
import numpy as np
import pickle

from sentence_transformers import SentenceTransformer

DATA_FOLDER = "../rag-project-data"

# -------- Load All Text Files --------
def load_all_documents(folder_path):
    documents = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                    documents.append(text)
    return documents


# -------- Chunking --------
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


# -------- Generate Embeddings (LOCAL - FREE) --------
model = SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(chunks):
    embeddings = model.encode(chunks)
    return embeddings


# -------- Store in FAISS --------
def store_embeddings(embeddings, chunks):
    print("Creating FAISS index...")

    embeddings = np.array(embeddings).astype("float32")
    dimension = embeddings.shape[1]
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print("Saving FAISS index to disk...")
    faiss.write_index(index, "faiss_index.bin")

    print("Saving chunks to disk...")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("✅ FAISS index and chunks saved successfully.")

    return index


# -------- Main Execution --------
if __name__ == "__main__":

    print("Loading documents...")
    docs = load_all_documents(DATA_FOLDER)

    print("Chunking...")
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)

    print(f"Total chunks created: {len(all_chunks)}")

    print("Generating embeddings...")
    embeddings = generate_embeddings(all_chunks)

    print("Storing in FAISS index...")
    index = store_embeddings(embeddings, all_chunks)

    print("✅ Embeddings generated and stored successfully.")