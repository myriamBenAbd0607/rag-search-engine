# 🔎 RAG Search

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-personal-lightgrey)

> Repo : [github.com/myriamBenAbd0607/rag-search-engine](https://github.com/myriamBenAbd0607/rag-search-engine)

Un moteur de recherche qui combine **recherche web**, **retrieval sémantique** et **synthèse par IA** pour répondre à une question en se basant sur des sources récentes du web, plutôt que sur la seule mémoire d'un LLM.

## Comment ça marche

Le pipeline suit une architecture RAG (Retrieval-Augmented Generation) classique en 5 étapes :

1. **Recherche web** (`search.py`) — la question est envoyée à [SerpAPI](https://serpapi.com/) pour récupérer une liste de pages pertinentes.
2. **Scraping** (`scraper.py`) — le texte principal de chaque page est extrait et nettoyé (scripts, styles, nav, footer retirés) avec BeautifulSoup.
3. **Chunking** (`chunking.py`) — chaque page est découpée en passages de ~800 caractères avec un léger chevauchement, pour ne pas embedder des blocs trop longs ni couper une idée en deux.
4. **Embeddings & retrieval sémantique** (`embeddings.py`, `retrieval.py`) — chaque passage est vectorisé localement avec `sentence-transformers` (modèle `all-MiniLM-L6-v2`), puis les passages les plus proches de la question (similarité cosinus) sont sélectionnés.
5. **Synthèse** (`llm.py`) — les passages les plus pertinents sont envoyés à un LLM (Groq, `llama-3.3-70b-versatile`) qui rédige une réponse concise en citant ses sources.

Deux points d'entrée sont disponibles :
- `main.py` — version en ligne de commande.
- `app.py` — interface web avec Streamlit, avec historique persistant des recherches.

## Prérequis

- Python 3.10+
- Une clé API [SerpAPI](https://serpapi.com/) (recherche web)
- Une clé API [Groq](https://console.groq.com/) (gratuite, synthèse LLM)

## Installation

```bash
git clone https://github.com/myriamBenAbd0607/rag-search-engine.git
cd rag-search-engine
python -m venv venv
source venv/bin/activate  # ou venv\Scripts\activate sous Windows
pip install -r requirements.txt
```

Crée un fichier `.env` à la racine du projet avec tes clés :

```
SERPAPI_KEY=ta_cle_serpapi
GROQ_API_KEY=ta_cle_groq
```

## Utilisation

### En ligne de commande

```bash
python main.py
```

Puis tape ta question quand elle est demandée.

### Interface web (Streamlit)

```bash
streamlit run app.py --server.fileWatcherType none
```

> 💡 L'option `--server.fileWatcherType none` évite des erreurs liées au file-watcher de Streamlit qui tente d'inspecter tous les sous-modules de la librairie `transformers` (dont certains dépendent de `torchvision`, non installé et non nécessaire ici). Sans cette option, la page peut rester blanche au premier lancement sur Windows.

L'interface permet de choisir le nombre de sources web à consulter (3, 5 ou 8) et le nombre de passages retenus pour la synthèse (4, 8 ou 12), et conserve un historique des recherches consultable dans la barre latérale.

## Structure du projet

```
.
├── app.py            # Interface Streamlit
├── main.py            # Point d'entrée en ligne de commande
├── search.py          # Recherche web via SerpAPI
├── scraper.py          # Extraction du texte des pages
├── chunking.py          # Découpage du texte en passages
├── embeddings.py        # Vectorisation locale (sentence-transformers)
├── retrieval.py          # Indexation et recherche sémantique des chunks
├── llm.py              # Synthèse de la réponse (Groq)
├── history.py           # Persistance de l'historique des recherches
└── requirements.txt
```

## Pistes d'amélioration

- Paralléliser le scraping des sources pour accélérer la recherche.
- Mettre en cache les embeddings par URL pour éviter de ré-encoder du contenu déjà vu.
- Gérer les erreurs d'API (Groq, SerpAPI) avec des messages clairs côté interface.
- Ajouter un mode streaming pour la génération de la réponse.
- Rendre les citations `(Source N)` cliquables vers l'URL réelle.
- Ajouter un fallback de recherche web gratuit (sans dépendre uniquement de SerpAPI).

## Dépannage

**Page Streamlit blanche au premier lancement (Windows)**
Lance l'app avec le file-watcher désactivé :
```bash
streamlit run app.py --server.fileWatcherType none
```

**`ModuleNotFoundError: No module named 'torchvision'` dans les logs**
Ce message n'est pas bloquant : Streamlit tente d'inspecter des sous-modules de `transformers` liés au traitement d'images, non utilisés par ce projet (on utilise seulement `sentence-transformers` pour du texte). Ignorable, ou évitable avec l'option ci-dessus.

**Premier lancement lent**
Le modèle d'embeddings `all-MiniLM-L6-v2` (~90 Mo) est téléchargé une seule fois au premier lancement (via Hugging Face). Les lancements suivants seront beaucoup plus rapides, le modèle étant mis en cache localement.

**`ValueError: SERPAPI_KEY manquant` ou `GROQ_API_KEY manquant`**
Vérifie que ton fichier `.env` existe bien à la racine du projet et contient les deux clés (voir section [Installation](#installation)).

## Licence

Projet personnel — à adapter selon tes besoins.