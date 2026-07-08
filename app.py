"""Interface web du moteur de recherche RAG, avec Streamlit."""

import streamlit as st
from dotenv import load_dotenv

from search import search_web
from scraper import fetch_page_text
from retrieval import build_chunk_index, retrieve_relevant_chunks
from llm import synthesize_answer
from history import load_history, add_entry, clear_history

load_dotenv()

st.set_page_config(page_title="RAG Search", page_icon="🔎", layout="centered")

# --- Initialisation de l'état de session ---
if "history" not in st.session_state:
    st.session_state.history = load_history()
if "pending_query" not in st.session_state:
    st.session_state.pending_query = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None  # (query, answer, chunks)


def run_pipeline(query: str, num_results: int, top_k: int):
    """Exécute recherche -> scraping -> chunking -> retrieval -> synthèse, avec statut."""
    with st.status("Recherche en cours...", expanded=True) as status:
        st.write("Recherche des sources sur le web...")
        results = search_web(query, num_results=num_results)

        if not results:
            status.update(label="Aucun résultat trouvé", state="error")
            st.stop()

        sources = []
        for result in results:
            st.write(f"Lecture de : {result['title']}")
            text = fetch_page_text(result["link"])
            if text:
                sources.append({
                    "title": result["title"],
                    "link": result["link"],
                    "text": text,
                })

        if not sources:
            status.update(label="Impossible de récupérer le contenu des pages", state="error")
            st.stop()

        st.write("Découpage en passages et calcul des embeddings...")
        chunks = build_chunk_index(sources)

        st.write(f"Recherche sémantique des {top_k} passages les plus pertinents parmi {len(chunks)}...")
        relevant_chunks = retrieve_relevant_chunks(query, chunks, top_k=top_k)

        st.write("Synthèse de la réponse par le LLM...")
        answer = synthesize_answer(query, relevant_chunks)

        status.update(label="Terminé", state="complete")

    st.session_state.history = add_entry(st.session_state.history, query, answer, sources)
    st.session_state.last_result = (query, answer, relevant_chunks)


# --- Sidebar : historique des recherches ---
with st.sidebar:
    st.header("🕘 Historique")

    if st.session_state.history:
        if st.button("🗑️ Effacer l'historique", use_container_width=True):
            st.session_state.history = clear_history()
            st.session_state.last_result = None
            st.rerun()

        st.divider()

        for i, entry in enumerate(st.session_state.history):
            label = entry["query"] if len(entry["query"]) <= 40 else entry["query"][:37] + "..."
            if st.button(label, key=f"hist_{i}", use_container_width=True, help=entry["timestamp"]):
                # Réaffiche directement la réponse déjà générée (pas de nouvel appel API)
                st.session_state.last_result = (entry["query"], entry["answer"], [])
                st.session_state.pending_query = entry["query"]
                st.rerun()
            st.caption(entry["timestamp"])
    else:
        st.caption("Aucune recherche pour l'instant.")

# --- Zone principale ---
st.title("🔎 RAG Search")
st.caption("Un moteur de recherche qui combine recherche web, retrieval sémantique et synthèse par IA")

query = st.text_input(
    "Pose ta question :",
    value=st.session_state.pending_query,
    placeholder="Qu'est-ce que le RAG en intelligence artificielle ?",
)

col1, col2, col3 = st.columns([1, 1, 3])
with col1:
    num_results = st.selectbox("Sources web", [3, 5, 8], index=1)
with col2:
    top_k = st.selectbox("Passages retenus", [4, 8, 12], index=1)
with col3:
    launch = st.button("Rechercher", type="primary", use_container_width=True)

if launch and query:
    st.session_state.pending_query = ""
    run_pipeline(query, num_results, top_k)
elif launch and not query:
    st.warning("Merci d'entrer une question avant de lancer la recherche.")

# --- Affichage du dernier résultat (nouvelle recherche ou entrée d'historique) ---
if st.session_state.last_result:
    result_query, answer, relevant_chunks = st.session_state.last_result

    st.subheader("Réponse")
    st.write(answer)

    if relevant_chunks:
        with st.expander(f"🔍 Voir les {len(relevant_chunks)} passages utilisés (retrieval sémantique)"):
            for i, chunk in enumerate(relevant_chunks, start=1):
                st.markdown(
                    f"**{i}. [{chunk['source_title']}]({chunk['source_link']})** "
                    f"— score de pertinence : `{chunk['score']:.2f}`"
                )
                st.caption(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))