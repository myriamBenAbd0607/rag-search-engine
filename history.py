"""Module de gestion de l'historique des recherches.

Persiste l'historique dans un fichier JSON local pour qu'il survive
entre les sessions / redémarrages de l'application.
"""

import json
import os
from datetime import datetime

HISTORY_FILE = "search_history.json"
MAX_HISTORY_ITEMS = 50


def load_history() -> list[dict]:
    """Charge l'historique depuis le fichier JSON. Retourne une liste vide si absent/corrompu."""
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_history(history: list[dict]) -> None:
    """Sauvegarde l'historique dans le fichier JSON."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


def add_entry(history: list[dict], query: str, answer: str, sources: list[dict]) -> list[dict]:
    """Ajoute une nouvelle entrée en tête de l'historique et le tronque si besoin."""
    entry = {
        "query": query,
        "answer": answer,
        "sources": [{"title": s["title"], "link": s["link"]} for s in sources],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    history = [entry] + history
    history = history[:MAX_HISTORY_ITEMS]
    save_history(history)
    return history


def clear_history() -> list[dict]:
    """Vide l'historique."""
    save_history([])
    return []