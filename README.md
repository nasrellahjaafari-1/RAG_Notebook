# RAG_1 — Chat with your documents (Streamlit + LangChain)

🇬🇧 English · [🇫🇷 Français ci-dessous](#-français)

A simple RAG (Retrieval-Augmented Generation) web app. Upload PDF / TXT / MD files and ask questions about them.
It runs **100 % locally by default** (no API key needed) and can optionally use [OpenRouter](https://openrouter.ai).

## Features

- 💬 Streamlit chat with streaming answers and the sources used
- 🌐 Interface in **English (default) and French** — switch in the sidebar
- 🖥️ **Local models selected by default**: chat with Qwen 2.5 1.5B (Ollama) and embeddings with fastembed
- ☁️ Optional OpenRouter models for chat and/or embeddings (default: `nvidia/nemotron-3.5-super-vl:free`)
- ⚙️ Change the model in the sidebar, download local models with a progress bar
- 🔌 **Test connections** button: checks the API key, the chat model and the embedding model
- 📎 **Automatic knowledge base**: it is built as soon as you add documents
- 🕘 **History page**: every chat is saved (messages + its own documents); open, delete, or start a **new chat**
- 🎨 Theme follows your system (light / dark)
- 🧱 Simple, commented code built with LangChain

## Quick start (Docker)

Requirements: Docker Desktop (running).

```bash
git clone https://github.com/NasroJaaf/RAG_1.git
cd RAG_1
docker compose up --build
```

Open <http://localhost:8501>, then:

1. In the sidebar, click **Download the model** (once, about 1 GB for Qwen 1.5B).
2. Add your documents — the knowledge base is built automatically.
3. Ask your questions.

Using OpenRouter (optional): copy `.env.example` to `.env` and put your key inside, or paste it in the sidebar
after choosing "OpenRouter (API)". The `.env` file must be saved as UTF-8 / ASCII (on Windows PowerShell use
`Set-Content -Path .env -Value "OPENROUTER_API_KEY=sk-or-..." -Encoding ascii`). Never commit it.

## Without Docker

```bash
pip install -r requirements.txt
# install Ollama from https://ollama.com and keep it running (for the local chat model)
streamlit run app.py
```

## How it works

```
documents → read → split into chunks → embeddings → vector store      (built automatically)
question  → embedding → closest chunks → prompt | LLM | parser → answer
```

| File | Role |
|---|---|
| `app.py` | Entry point: language, sidebar settings, navigation |
| `chat_page.py` | Chat page + automatic knowledge-base building |
| `history_page.py` | Chat history page (open / delete / new chat) |
| `backend.py` | The RAG steps with LangChain, model checks, Ollama helpers |
| `chat_store.py` | Saves chats and knowledge bases as JSON files |
| `i18n.py` | English / French texts |
| `.streamlit/config.toml` | Streamlit config (theme left on "system") |

Data folders (kept on your PC through Docker volumes, ignored by git): `models/` (embedding models),
`ollama/` (chat models), `data/` (saved chats).

## Tips

- If you change the embedding model, click **Rebuild the knowledge base** (each chat remembers the model it was built with).
- A 1.5B model on CPU is slow and less accurate than online models; try `qwen2.5:3b` ("Other...") for better answers.
- "Cannot connect to the Docker API": start Docker Desktop and wait for "Engine running".
- Theme: it follows the system by default; change it in the app menu (⋮ → Settings → Theme). Do not set `theme.base` in `.streamlit/config.toml`.

---

# 🇫🇷 Français

[🇬🇧 English above](#rag_1--chat-with-your-documents-streamlit--langchain)

Une application web RAG (génération augmentée par récupération) simple. Envoyez des fichiers PDF / TXT / MD et posez-leur des questions.
Elle fonctionne **100 % en local par défaut** (aucune clé API nécessaire) et peut utiliser [OpenRouter](https://openrouter.ai) en option.

## Fonctionnalités

- 💬 Chat Streamlit avec réponses en streaming et sources utilisées
- 🌐 Interface en **anglais (par défaut) et en français** — à changer dans la barre latérale
- 🖥️ **Modèles locaux sélectionnés par défaut** : chat avec Qwen 2.5 1.5B (Ollama) et embeddings avec fastembed
- ☁️ Modèles OpenRouter en option pour le chat et/ou les embeddings (par défaut : `nvidia/nemotron-3.5-super-vl:free`)
- ⚙️ Changement de modèle dans la barre latérale, téléchargement des modèles locaux avec barre de progression
- 🔌 Bouton **Tester les connexions** : vérifie la clé API, le modèle de chat et le modèle d'embedding
- 📎 **Base de connaissances automatique** : construite dès l'ajout de documents
- 🕘 **Page Historique** : chaque chat est enregistré (messages + ses propres documents) ; ouvrir, supprimer ou commencer un **nouveau chat**
- 🎨 Le thème suit votre système (clair / sombre)
- 🧱 Code simple et commenté, construit avec LangChain

## Démarrage rapide (Docker)

Prérequis : Docker Desktop (démarré).

```bash
git clone https://github.com/NasroJaaf/RAG_1.git
cd RAG_1
docker compose up --build
```

Ouvrez <http://localhost:8501>, puis :

1. Dans la barre latérale, cliquez sur **Télécharger le modèle** (une seule fois, environ 1 Go pour Qwen 1.5B).
2. Ajoutez vos documents — la base de connaissances se construit automatiquement.
3. Posez vos questions.

Utiliser OpenRouter (facultatif) : copiez `.env.example` en `.env` et mettez-y votre clé, ou collez-la dans la barre latérale
après avoir choisi « OpenRouter (API) ». Le fichier `.env` doit être enregistré en UTF-8 / ASCII (sous PowerShell :
`Set-Content -Path .env -Value "OPENROUTER_API_KEY=sk-or-..." -Encoding ascii`). Ne le publiez jamais sur GitHub.

## Sans Docker

```bash
pip install -r requirements.txt
# installez Ollama depuis https://ollama.com et laissez-le tourner (pour le chat local)
streamlit run app.py
```

## Fonctionnement

```
documents → lecture → découpage en morceaux → embeddings → base vectorielle   (construite automatiquement)
question  → embedding → morceaux les plus proches → prompt | LLM | parseur → réponse
```

| Fichier | Rôle |
|---|---|
| `app.py` | Point d'entrée : langue, réglages de la barre latérale, navigation |
| `chat_page.py` | Page de chat + construction automatique de la base de connaissances |
| `history_page.py` | Page Historique (ouvrir / supprimer / nouveau chat) |
| `backend.py` | Les étapes RAG avec LangChain, vérifications des modèles, aides Ollama |
| `chat_store.py` | Sauvegarde des chats et des bases de connaissances en fichiers JSON |
| `i18n.py` | Textes anglais / français |
| `.streamlit/config.toml` | Configuration Streamlit (thème laissé sur « système ») |

Dossiers de données (gardés sur votre PC via les volumes Docker, ignorés par git) : `models/` (modèles d'embedding),
`ollama/` (modèles de chat), `data/` (chats enregistrés).

## Conseils

- Si vous changez de modèle d'embedding, cliquez sur **Reconstruire la base de connaissances** (chaque chat retient le modèle avec lequel sa base a été construite).
- Un modèle de 1,5 milliard de paramètres sur processeur est lent et moins précis que les modèles en ligne ; essayez `qwen2.5:3b` (« Autre... ») pour de meilleures réponses.
- « Cannot connect to the Docker API » : lancez Docker Desktop et attendez « Engine running ».
- Thème : il suit le système par défaut ; changez-le dans le menu de l'application (⋮ → Settings → Theme). Ne définissez pas `theme.base` dans `.streamlit/config.toml`.
