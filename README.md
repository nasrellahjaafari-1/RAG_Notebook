# RAG_1 - Chat RAG (Streamlit + OpenRouter + embeddings locaux ou API)

## Lancer avec Docker
    copy .env.example .env      # puis mettre votre clé OpenRouter (fichier en UTF-8/ASCII)
    docker compose up --build
Ouvrir http://localhost:8501

## Utilisation
1. Barre latérale : clé API, modèle de chat, source des embeddings (local ou API)
2. Bouton "Tester les connexions" : vérifie la clé, le modèle de chat et l'embedding
3. Ajouter des documents puis "Construire la base de connaissances"
4. Poser des questions

Les modèles locaux sont téléchargés une fois dans ./models (monté dans Docker).
Si vous changez de modèle d'embedding, reconstruisez la base de connaissances.
