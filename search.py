"""Module de recherche web : interroge SerpAPI et retourne une liste d'URLs pertinentes."""

import os
from serpapi import GoogleSearch


def search_web(query: str, num_results: int = 5) -> list[dict]:
    """
    Effectue une recherche web et retourne une liste de résultats.

    Chaque résultat est un dict avec les clés : title, link, snippet.
    """
    api_key = os.getenv("SERPAPI_KEY")
    if not api_key:
        raise ValueError("SERPAPI_KEY manquant dans le fichier .env")

    params = {
        "q": query,
        "api_key": api_key,
        "num": num_results,
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    organic_results = results.get("organic_results", [])

    return [
        {
            "title": r.get("title", ""),
            "link": r.get("link", ""),
            "snippet": r.get("snippet", ""),
        }
        for r in organic_results[:num_results]
    ]


if __name__ == "__main__":
    # Test rapide du module
    from dotenv import load_dotenv
    load_dotenv()

    results = search_web("qu'est-ce que le RAG en IA")
    for r in results:
        print(f"- {r['title']}\n  {r['link']}\n")