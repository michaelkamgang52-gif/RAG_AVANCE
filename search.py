import os
from functools import lru_cache
from typing import List

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

DB_DIR = "db/"
PASSAGE_PREFIX = "passage: "
RRF_K = 60
TOP_K_BM25 = 20
TOP_K_SEMANTIC = 20
TOP_K_FINAL = 5

def _strip_prefix(text: str) -> str:
    return text[len(PASSAGE_PREFIX):] if text.startswith(PASSAGE_PREFIX) else text

@lru_cache(maxsize=1)
def _get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        model_kwargs={"device": "cpu"},
    )

@lru_cache(maxsize=1)
def _get_vectorstore():
    return Chroma(
        collection_name="contrats",
        persist_directory=DB_DIR,
        embedding_function=_get_embeddings(),
    )

@lru_cache(maxsize=1)
def _get_bm25_retriever():
    db = _get_vectorstore()
    db_data = db.get(include=["documents", "metadatas"])
    docs = db_data.get("documents", [])
    metadatas = db_data.get("metadatas", [])
    if not docs:
        return None
    cleaned_docs = [
        Document(page_content=_strip_prefix(doc), metadata=meta)
        for doc, meta in zip(docs, metadatas)
    ]
    retriever = BM25Retriever.from_documents(cleaned_docs)
    retriever.k = TOP_K_BM25
    return retriever

@lru_cache(maxsize=1)
def _get_reranker():
    return CrossEncoder("BAAI/bge-reranker-base")

def _reciprocal_rank_fusion(ranked_lists: List[List[Document]], weights: List[float], k: int = RRF_K) -> List[Document]:
    scores = {}
    docs_by_key = {}
    for ranked_docs, weight in zip(ranked_lists, weights):
        for rank, doc in enumerate(ranked_docs):
            key = _strip_prefix(doc.page_content)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            docs_by_key[key] = doc
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [docs_by_key[key] for key, _ in fused]

def hybrid_search_with_rerank(query: str, top_k: int = TOP_K_FINAL) -> List[Document]:
    """Exécute la recherche hybride BM25 + Dense suivie d'un Reranking."""
    if not query or not query.strip():
        return []

    vectorstore = _get_vectorstore()
    semantic_docs = vectorstore.similarity_search("query: " + query, k=TOP_K_SEMANTIC)

    bm25_retriever = _get_bm25_retriever()
    if bm25_retriever is None:
        print("⚠️ Aucun document trouvé dans la base.")
        return []

    keyword_docs = bm25_retriever.invoke(query)
    fused_docs = _reciprocal_rank_fusion([semantic_docs, keyword_docs], weights=[0.5, 0.5], k=RRF_K)

    if not fused_docs:
        return []

    reranker = _get_reranker()
    pairs = [[query, _strip_prefix(doc.page_content)] for doc in fused_docs]
    scores = reranker.predict(pairs)
    scored_docs = sorted(zip(fused_docs, scores), key=lambda x: x[1], reverse=True)

    return [
        Document(page_content=_strip_prefix(doc.page_content), metadata=doc.metadata)
        for doc, _ in scored_docs[:top_k]
    ]
