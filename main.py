# pip install chromadb sentence-transformers pandas

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

# Load your table CSV (issuance_number, subject, admin_type, etc.)
df = pd.read_csv("./data/manifest.csv")

# Create documents (use full_text if you have it; fallback to subject)
docs = []
metas = []
ids = []

for i, row in df.iterrows():
    text = str(row["Subject"])
    docs.append(text)
    metas.append({
        "issuance_number": str(row["Issuance Number"]),
        "admin_type": str(row["Admin Type"]),
        "document_posted": str(row["Document Posted"]),
        "document_date": str(row["Document Date"]),
        "published_in": str(row.get("Published In", "")),
    })
    ids.append(f"doc_{i}")

# Embeddings
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = embed_model.encode(docs, normalize_embeddings=True).tolist()

# Vector DB
client = chromadb.Client()
col = client.get_or_create_collection("doh_policies")

col.add(documents=docs, metadatas=metas, ids=ids, embeddings=embeddings)

# Query
query = "dengue surveillance guidelines"
q_emb = embed_model.encode([query], normalize_embeddings=True).tolist()

results = col.query(query_embeddings=q_emb, n_results=5)

for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    print(meta["issuance_number"], "-", doc)