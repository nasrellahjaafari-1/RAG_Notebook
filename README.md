# RAG_1 - Chat RAG (Streamlit + LangChain + OpenRouter ou modèles locaux)

## Lancer avec Docker
    copy .env.example .env      # puis mettre votre clé OpenRouter (fichier en UTF-8/ASCII)
    docker compose up --build
Ouvrir http://localhost:8501

## 100 % local (sans clé API)
1. Chat : "Local (Ollama)" -> `qwen2.5:1.5b` -> "Télécharger le modèle" (une seule fois)
2. Embeddings : "Local (gratuit)"
3. "Tester les connexions", ajouter des documents, "Construire la base de connaissances", puis poser vos questions.

## Technologies
LangChain (découpage, embeddings, base vectorielle, chaîne prompt | modèle | parseur),
fastembed (embeddings locaux), Ollama (chat local), OpenRouter (modèles en ligne), Streamlit.
Les modèles sont gardés dans ./models (embeddings) et ./ollama (chat).
Si vous changez de modèle d'embedding, reconstruisez la base de connaissances.
