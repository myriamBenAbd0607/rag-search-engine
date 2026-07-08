"""Module de scraping : récupère et nettoie le texte principal d'une page web."""

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RAGSearchBot/1.0)"
}


def fetch_page_text(url: str, max_chars: int = 8000) -> str:
    """
    Télécharge une page web et retourne son texte principal nettoyé.

    Retourne une chaîne vide en cas d'erreur (page inaccessible, timeout, etc.)
    plutôt que de faire planter tout le pipeline.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=8)
        response.raise_for_status()
    except requests.RequestException:
        return ""

    soup = BeautifulSoup(response.text, "html.parser")

    # Retirer les éléments qui ne contiennent pas de contenu utile
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)

    return text[:max_chars]


if __name__ == "__main__":
    # Test rapide du module
    sample_text = fetch_page_text("https://fr.wikipedia.org/wiki/Intelligence_artificielle")
    print(sample_text[:500])