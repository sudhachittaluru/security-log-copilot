import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline
import os

st.title("🛡 Security Log Copilot")

# -------------------- Load CSV --------------------
csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "security_logs.csv")
df = pd.read_csv(csv_path)

# -------------------- Create embeddings --------------------
@st.cache_data
def create_embeddings(df):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    log_texts = df.astype(str).apply(lambda x: " | ".join(x), axis=1).tolist()
    embeddings = model.encode(log_texts, show_progress_bar=True)
    return model, embeddings

model, embeddings = create_embeddings(df)

# -------------------- Build FAISS index --------------------
@st.cache_data
def build_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

index = build_index(embeddings)

# -------------------- Setup LLM --------------------
@st.cache_resource
def get_llm():
    return pipeline("text-generation", model="distilgpt2")

llm = get_llm()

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

# -------------------- Streamlit UI --------------------
query_text = st.text_input("Enter your security query:")

if query_text:
    with st.spinner("Analyzing logs..."):
        answer, top_logs = query_logs(query_text)
    
    st.subheader("AI Answer")
    st.write(answer)
    
    st.subheader("Top 5 Relevant Logs")
    st.dataframe(top_logs)
