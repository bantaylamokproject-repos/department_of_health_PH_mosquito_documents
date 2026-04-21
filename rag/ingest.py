import os, re
from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer
from .pdf_extract import extract_pdf_text

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    # simple word-based chunker
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += max(1, chunk_size - overlap)
    return chunks

def infer_issuance_number(filename: str) -> str:
    # try to find patterns like 2025-0007, 2020-0047-A, etc.
    m = re.search(r"\b(\d{4}-\d{4}(?:-[A-Z])?)\b", filename)
    return m.group(1) if m else os.path.splitext(os.path.basename(filename))[0]

def ingest_pdfs(
    pdf_paths: List[str],
    persist_dir: str = "data/chroma",
    collection_name: str = "doh_policies",
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 900,
    overlap: int = 150,
):
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection(collection_name)

    embed_model = SentenceTransformer(embedding_model_name)

    ids, docs, metas = [], [], []
    for pdf_path in pdf_paths:
        issuance = infer_issuance_number(os.path.basename(pdf_path))
        pages = extract_pdf_text(pdf_path)

        for pg in pages:
            if not pg.text:
                continue
            for j, ch in enumerate(chunk_text(pg.text, chunk_size=chunk_size, overlap=overlap)):
                doc_id = f"{issuance}__p{pg.page}__c{j}"
                ids.append(doc_id)
                docs.append(ch)
                metas.append({
                    "issuance_number": issuance,
                    "source_file": os.path.basename(pdf_path),
                    "page": pg.page,
                })

    if not docs:
        return {"added": 0, "note": "No extractable text found. PDFs might be scanned."}

    embs = embed_model.encode(docs, normalize_embeddings=True).tolist()
    col.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
    return {"added": len(docs), "collection": collection_name}

#just gonna code here for video purposes hahahaha
#and some uses for the NICER video
