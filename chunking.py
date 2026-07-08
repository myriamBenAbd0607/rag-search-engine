"""Module de chunking : découpe un texte long en passages plus courts et cohérents.

Le chunking est une étape clé du RAG : on ne peut pas embedder ni faire de
recherche sémantique efficace sur un bloc de texte de 5000 mots. On le
découpe en passages de taille raisonnable, avec un léger chevauchement pour
ne pas couper une idée en plein milieu.
"""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Découpe un texte en chunks de taille approximative `chunk_size` caractères,
    avec un chevauchement de `overlap` caractères entre chunks consécutifs.

    Le découpage essaie de couper sur un espace pour éviter de couper un mot.
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size

        if end < text_len:
            # Chercher le dernier espace avant la limite pour ne pas couper un mot
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Avancer avec chevauchement, en s'assurant de progresser
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks