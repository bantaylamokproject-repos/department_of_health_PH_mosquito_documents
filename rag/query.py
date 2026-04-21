from typing import Dict, Any, List
import chromadb
from sentence_transformers import SentenceTransformer

def retrieve(
    question: str,
    persist_dir: str = "data/chroma",
    collection_name: str = "doh_policies",
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    k: int = 8,
    where: Dict[str, Any] | None = None,
):
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection(collection_name)

    embed_model = SentenceTransformer(embedding_model_name)
    q_emb = embed_model.encode([question], normalize_embeddings=True).tolist()

    res = col.query(query_embeddings=q_emb, n_results=k, where=where)
    hits = []
    for i in range(len(res["ids"][0])):
        hits.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "meta": res["metadatas"][0][i],
            "distance": res["distances"][0][i],
        })
    return hits

#just coding here for some video purposes 
