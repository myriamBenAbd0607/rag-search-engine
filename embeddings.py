"""Module d'embeddings : transforme du texte en vecteurs numériques pour la recherche sémantique.

Utilise sentence-transformers avec un modèle léger (all-MiniLM-L6-v2, ~80 Mo),
téléchargé une seule fois et exécuté localement. Aucun service externe, aucune
clé API, aucun coût — contrairement à des solutions comme OpenAI Embeddings
ou des bases vectorielles cloud (Pinecone, Weaviate Cloud, etc.).
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Charge le modèle d'embeddings une seule fois (mise en cache)."""
    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode une liste de textes en vecteurs. Retourne un tableau (n, dim)."""
    if not texts:
        return np.empty((0, 384))
    model = get_model()
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def embed_query(query: str) -> np.ndarray:
    """Encode une seule requête en vecteur. Retourne un tableau (dim,)."""
    model = get_model()
    return model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0]