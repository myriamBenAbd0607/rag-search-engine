"""Module de retrieval : indexe des chunks en mémoire et retrouve les plus pertinents
pour une requête donnée, par similarité cosinus.

Pas besoin de base vectorielle externe (FAISS server, Pinecone, etc.) : le volume
de données par recherche (quelques dizaines de chunks) est assez petit pour que
numpy suffise largement, en mémoire, le temps d'une requête.
"""

import numpy as np

from chunking import chunk_text
from embeddings import embed_texts, embed_query


def build_chunk_index(sources: list[dict]) -> list[dict]:
    """
    Découpe le texte de chaque source en chunks et retourne une liste de dicts
    avec les clés : text, source_title, source_link.
    """
    all_chunks = []
    for source in sources:
        pieces = chunk_text(source["text"])
        for piece in pieces:
            all_chunks.append({
                "text": piece,
                "source_title": source["title"],
                "source_link": source["link"],
            })
    return all_chunks


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Calcule la similarité cosinus entre un vecteur et chaque ligne d'une matrice."""
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return matrix_norm @ query_norm


def retrieve_relevant_chunks(query: str, chunks: list[dict], top_k: int = 8) -> list[dict]:
    """
    Retourne les `top_k` chunks les plus pertinents sémantiquement pour la requête,
    triés par pertinence décroissante. Chaque chunk retourné inclut son score.
    """
    if not chunks:
        return []

    chunk_texts = [c["text"] for c in chunks]
    chunk_vectors = embed_texts(chunk_texts)
    query_vector = embed_query(query)

    scores = cosine_similarity(query_vector, chunk_vectors)
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        chunk = dict(chunks[idx])
        chunk["score"] = float(scores[idx])
        results.append(chunk)

    return results