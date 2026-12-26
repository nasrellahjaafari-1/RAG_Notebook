"""
backend.py - la logique RAG, en étapes simples (commentées pour débutants).

RAG = Retrieval-Augmented Generation :
  1. LIRE       le document en texte brut
  2. DÉCOUPER   le texte en petits morceaux (chunks)
  3. EMBEDDER   transformer chaque morceau en vecteur (liste de nombres qui représente le SENS)
  4. RETROUVER  garder les morceaux les plus proches de la question
  5. GÉNÉRER    donner ces morceaux + la question au LLM pour qu'il réponde

Nouveautés de cette version :
  - embeddings LOCAUX (gratuits, sur votre machine) avec la bibliothèque fastembed
  - fonctions de VÉRIFICATION : clé API, modèle de chat, modèle d'embedding
"""

import os
from functools import lru_cache

import httpx                      # pour appeler directement l'API OpenRouter (vérifications)
import numpy as np                # calcul rapide sur des listes de nombres
from openai import OpenAI         # OpenRouter utilise le même format d'API qu'OpenAI
from pypdf import PdfReader       # lecture des PDF

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Dossier où les modèles locaux sont téléchargés puis gardés (évite de les retélécharger).
# Dans Docker, ce dossier est relié à ./models sur votre PC (voir docker-compose.yml).
MODELS_DIR = os.getenv("MODELS_DIR", "./models")

# Quelques modèles locaux prêts à l'emploi (tous supportés par fastembed).
LOCAL_MODEL_PRESETS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # FR / AR / EN, léger
    "BAAI/bge-small-en-v1.5",                                       # anglais, très léger
    "intfloat/multilingual-e5-large",                               # multilingue, précis mais lourd (~2 Go)
]


def get_client(api_key):
    """Crée la connexion à OpenRouter (utilisée pour les embeddings API ET le chat)."""
    return OpenAI(base_url=OPENROUTER_URL, api_key=api_key)


# =====================================================================
#  VÉRIFICATIONS (retournent toujours un couple : (ok: bool, message: str))
# =====================================================================
def check_api_key(api_key):
    """Vérifie que la clé OpenRouter est valide (appel à /auth/key)."""
    if not api_key:
        return False, "Aucune clé API saisie."
    try:
        r = httpx.get(f"{OPENROUTER_URL}/auth/key",
                      headers={"Authorization": f"Bearer {api_key}"}, timeout=15)
    except httpx.HTTPError as e:
        return False, f"Impossible de joindre OpenRouter (réseau / pare-feu ?) : {e}"
    if r.status_code == 200:
        return True, "Clé API valide, connexion à OpenRouter OK."
    if r.status_code in (401, 403):
        return False, "Clé API refusée (invalide, supprimée ou révoquée)."
    return False, f"Réponse inattendue d'OpenRouter : HTTP {r.status_code}."


@lru_cache(maxsize=1)
def _list_openrouter_models():
    """Télécharge la liste publique des modèles OpenRouter (gardée en mémoire)."""
    r = httpx.get(f"{OPENROUTER_URL}/models", timeout=20)
    r.raise_for_status()
    return {m["id"] for m in r.json()["data"]}


def check_chat_model(client, model):
    """Vérifie que le modèle de chat existe puis le teste avec une toute petite question."""
    try:
        if model not in _list_openrouter_models():
            return False, f"Le modèle « {model} » n'existe pas dans la liste OpenRouter (vérifiez l'id exact)."
    except Exception:
        pass  # si la liste est inaccessible, on passe directement au test réel
    try:
        client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Dis OK."}], max_tokens=5)
        return True, f"Modèle de chat « {model} » disponible."
    except Exception as e:
        return False, f"Le modèle de chat « {model} » ne répond pas : {e}"


def check_embedding_model(client, embedding_model):
    """Teste le modèle d'embedding (local ou API) en vectorisant un mot."""
    try:
        if embedding_model.startswith("local:"):
            name = embedding_model.replace("local:", "", 1)
            from fastembed import TextEmbedding
            supported = {m["model"] for m in TextEmbedding.list_supported_models()}
            if name not in supported:
                return False, f"« {name} » n'est pas supporté par fastembed."
        vec = embed(client, ["test"], embedding_model)
        return True, f"Embedding « {embedding_model} » OK (dimension {vec.shape[1]})."
    except Exception as e:
        return False, f"Embedding « {embedding_model} » en échec : {e}"


# =====================================================================
#  ÉTAPE 1 : LIRE
# =====================================================================
def read_file(uploaded_file):
    """Retourne tout le texte d'un fichier .pdf, .txt ou .md."""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


# =====================================================================
#  ÉTAPE 2 : DÉCOUPER
# =====================================================================
def split_into_chunks(text, chunk_size=800, overlap=100):
    """
    Coupe le texte en morceaux de `chunk_size` caractères.
    `overlap` = caractères partagés entre deux morceaux voisins, pour qu'une
    phrase coupée au milieu apparaisse entière dans l'un des deux.
    """
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += chunk_size - overlap
    return chunks


# =====================================================================
#  ÉTAPE 3 : EMBEDDER (local ou via OpenRouter)
# =====================================================================
@lru_cache(maxsize=2)
def _load_local_model(name):
    """Charge un modèle local UNE seule fois (le chargement est lent), puis le garde en mémoire."""
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=name, cache_dir=MODELS_DIR)


def embed(client, texts, embedding_model):
    """
    Transforme chaque texte en vecteur. Deux sources possibles :
      - "local:NOM_DU_MODELE" -> calcul sur VOTRE machine (gratuit, sans API)
      - sinon                 -> API d'embeddings d'OpenRouter
    """
    if embedding_model.startswith("local:"):
        model = _load_local_model(embedding_model.replace("local:", "", 1))
        return np.array(list(model.embed(texts)))

    vectors = []
    for i in range(0, len(texts), 64):          # lots de 64 pour rester sous les limites de l'API
        batch = texts[i:i + 64]
        response = client.embeddings.create(model=embedding_model, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors)


# =====================================================================
#  ÉTAPE 4 : RETROUVER
# =====================================================================
def retrieve(client, question, chunks, chunk_vectors, embedding_model, top_k=4):
    """Retourne les `top_k` morceaux dont le sens est le plus proche de la question."""
    q_vec = embed(client, [question], embedding_model)[0]

    # Similarité cosinus = (a . b) / (|a| * |b|)  -> 1 = même sens
    scores = chunk_vectors @ q_vec / (
        np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q_vec)
    )
    best = np.argsort(scores)[::-1][:top_k]      # indices des meilleurs scores
    return [chunks[i] for i in best]


# =====================================================================
#  ÉTAPE 5 : GÉNÉRER
# =====================================================================
def generate_answer(client, model, question, context_chunks, history):
    """
    Construit le prompt = consignes + morceaux retrouvés + question,
    puis renvoie la réponse du LLM mot par mot (yield = envoyer un morceau à la fois).
    """
    context = "\n\n---\n\n".join(context_chunks)
    system_prompt = (
        "You are a helpful assistant. Answer ONLY using the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"CONTEXT:\n{context}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages += history                                    # anciens messages du chat
    messages.append({"role": "user", "content": question})

    stream = client.chat.completions.create(model=model, messages=messages, stream=True)
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content
