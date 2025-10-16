import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline
import os

# -------------------- Load CSV --------------------
csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "security_logs.csv")
df = pd.read_csv(csv_path)
print(f"✅ Loaded {len(df)} logs from '{csv_path}'")

# -------------------- Create embeddings --------------------
print("Creating embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")
log_texts = df.astype(str).apply(lambda x: " | ".join(x), axis=1).tolist()
embeddings = model.encode(log_texts, show_progress_bar=True)

# -------------------- Build FAISS index --------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)
print("✅ FAISS index ready")

# -------------------- Setup LLM for answers --------------------
llm = pipeline("text-generation", model="distilgpt2")

# -------------------- Query function --------------------
def query_logs(query_text, top_k=5):
    query_vec = model.encode([query_text])
    D, I = index.search(query_vec, k=top_k)
    relevant_logs = df.iloc[I[0]]
    
    context = "\n".join(relevant_logs.astype(str).apply(lambda x: " | ".join(x), axis=1))
    prompt = f"Context:\n{context}\n\nQuestion: {query_text}\nAnswer:"
    
    ans = llm(prompt, max_length=200, do_sample=True, temperature=0.7)
    response = ans[0]["generated_text"].split("Answer:")[-1].strip()
    
    return response, relevant_logs

# -------------------- Example usage --------------------
if __name__ == "__main__":
    query_text = input("Enter your query: ")
    answer, logs = query_logs(query_text)
    
    print("\n=== AI Answer ===")
    print(answer)
    print("\n=== Top 5 Relevant Logs ===")
    print(logs)

