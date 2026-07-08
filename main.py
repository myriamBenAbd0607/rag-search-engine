"""Point d'entrée du moteur de recherche : orchestre recherche -> scraping -> chunking
-> embeddings -> retrieval sémantique -> synthèse LLM."""

from dotenv import load_dotenv

from search import search_web
from scraper import fetch_page_text
from retrieval import build_chunk_index, retrieve_relevant_chunks
from llm import synthesize_answer

load_dotenv()


def run_search(query: str, num_results: int = 5, top_k: int = 8) -> str:
    print(f"\nRecherche en cours pour : {query}\n")

    results = search_web(query, num_results=num_results)
    if not results:
        return "Aucun résultat trouvé pour cette recherche."

    sources = []
    for result in results:
        print(f"  Lecture de : {result['title']}")
        text = fetch_page_text(result["link"])
        if text:
            sources.append({
                "title": result["title"],
                "link": result["link"],
                "text": text,
            })

    if not sources:
        return "Impossible de récupérer le contenu des pages trouvées."

    print("\nDécoupage en passages et calcul des embeddings...")
    chunks = build_chunk_index(sources)

    print(f"Recherche des {top_k} passages les plus pertinents parmi {len(chunks)}...")
    relevant_chunks = retrieve_relevant_chunks(query, chunks, top_k=top_k)

    print("\nSynthèse de la réponse...\n")
    answer = synthesize_answer(query, relevant_chunks)
    return answer


if __name__ == "__main__":
    user_query = input("Pose ta question : ")
    final_answer = run_search(user_query)
    print("=" * 60)
    print(final_answer)
    print("=" * 60)