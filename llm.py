"""Module LLM : envoie les passages pertinents (retrieval) au modèle et retourne une réponse synthétisée.

Utilise l'API gratuite de Groq (aucun paiement requis, pas de restriction de projet).
"""

import os
from groq import Groq

SYSTEM_PROMPT = """Tu es un assistant de recherche. On te fournit une question ainsi que
des passages extraits de pages web, sélectionnés car sémantiquement pertinents pour cette
question (via recherche vectorielle). Réponds à la question de façon claire et concise en
te basant UNIQUEMENT sur ces passages. Si les passages ne permettent pas de répondre,
dis-le clairement. Cite les sources pertinentes entre parenthèses avec leur numéro
(ex: (Source 2))."""


def synthesize_answer(query: str, chunks: list[dict]) -> str:
    """
    Envoie la question et les passages pertinents (issus du retrieval sémantique)
    au LLM et retourne une réponse synthétisée.

    chunks : liste de dicts avec les clés "text", "source_title", "source_link", "score"
             (voir retrieval.retrieve_relevant_chunks)
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY manquant dans le fichier .env")

    client = Groq(api_key=api_key)

    # Regrouper les chunks par source pour numéroter proprement les sources
    seen_links = {}
    context_blocks = []
    for chunk in chunks:
        link = chunk["source_link"]
        if link not in seen_links:
            seen_links[link] = len(seen_links) + 1
        source_num = seen_links[link]
        context_blocks.append(
            f"[Source {source_num}] {chunk['source_title']} ({link})\n{chunk['text']}\n"
        )
    context = "\n".join(context_blocks)

    user_message = f"Question : {query}\n\nPassages pertinents :\n{context}"

    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        model="llama-3.3-70b-versatile",
    )

    return chat_completion.choices[0].message.content