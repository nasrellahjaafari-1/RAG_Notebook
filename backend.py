"""
backend.py - la logique RAG, en étapes simples (commentées pour débutants).

RAG = Retrieval-Augmented Generation :
  1. LIRE       le document en texte brut
  2. DÉCOUPER   le texte en petits morceaux (chunks)
  3. EMBEDDER   transformer chaque morceau en vecteur (liste de nombres qui représente le SENS)
  4. RETROUVER  garder les morceaux les plus proches de la question
  5. GÉNÉRER    donner ces morceaux + la question au LLM pour qu'il réponde

Deux choix indépendants :
  - EMBEDDINGS : locaux (fastembed, gratuit) ou via l'API OpenRouter
  - CHAT       : modèle local léger (Ollama, ex. Qwen 1.5B) ou modèle OpenRouter
Des fonctions de VÉRIFICATION testent la clé API, les modèles et le serveur Ollama.
"""

import json
import os
from functools import lru_cache

import httpx                      # pour appeler directement les API (vérifications, Ollama)
import numpy as np                # calcul rapide sur des listes de nombres
from openai import OpenAI         # OpenRouter ET Ollama utilisent le même format d'API qu'OpenAI
from pypdf import PdfReader       # lecture des PDF

OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Adresse du serveur Ollama (le moteur qui fait tourner le petit modèle de chat local).
# Dans Docker : http://ollama:11434 (réglé dans docker-compose.yml). Sans Docker : localhost.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Dossier où les modèles d'embedding locaux sont téléchargés puis gardés.
MODELS_DIR = os.getenv("MODELS_DIR", "./models")

# Modèles d'embedding locaux prêts à l'emploi (supportés par fastembed).
LOCAL_MODEL_PRESETS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # FR / AR / EN, léger
    "BAAI/bge-small-en-v1.5",                                       # anglais, très léger
    "intfloat/multilingual-e5-large",                               # multilingue, précis mais lourd (~2 Go)
]

# Petits modèles de chat locaux (noms Ollama). Le premier est celui demandé : Qwen 1.5B.
LOCAL_CHAT_PRESETS = [
    "qwen2.5:1.5b",
    "qwen2.5:0.5b",
    "llama3.2:1b",
    "gemma3:1b",
]


def get_client(api_key):
    """Connexion à OpenRouter (embeddings par API et/ou chat en ligne)."""
    return OpenAI(base_url=OPENROUTER_URL, api_key=api_key or "none")


def get_chat_client(source, api_key):
    """
    Retourne le client à utiliser pour le CHAT :
      - source == "local"  -> serveur Ollama sur votre machine (la clé est ignorée mais obligatoire pour la lib)
      - sinon              -> OpenRouter
    """
    if source == "local":
        return OpenAI(base_url=f"{OLLAMA_URL}/v1", api_key="ollama")
    return get_client(api_key)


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
    """Vérifie que le modèle de chat OpenRouter existe puis le teste avec une mini-question."""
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
#  MODÈLE DE CHAT LOCAL (Ollama)
# =====================================================================
def list_local_chat_models():
    """Liste les modèles déjà installés dans Ollama (ex. ['qwen2.5:1.5b'])."""
    r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def is_local_model_installed(name):
    """True si le modèle est installé. Retourne None si Ollama est injoignable."""
    try:
        installed = list_local_chat_models()
    except Exception:
        return None
    return name in installed or f"{name}:latest" in installed


def pull_local_model(name):
    """
    Télécharge un modèle dans Ollama. C'est un GÉNÉRATEUR : à chaque `yield`,
    on renvoie l'avancement (status, completed, total) pour afficher une barre de progression.
    """
    with httpx.stream("POST", f"{OLLAMA_URL}/api/pull", json={"model": name}, timeout=None) as r:
        if r.status_code != 200:
            raise RuntimeError(r.read().decode())
        for line in r.iter_lines():
            if line:
                yield json.loads(line)


def check_local_chat_model(name):
    """Vérifie : serveur Ollama joignable -> modèle installé -> modèle qui répond."""
    installed = is_local_model_installed(name)
    if installed is None:
        return False, (f"Serveur Ollama injoignable ({OLLAMA_URL}). "
                       "Avec Docker, vérifiez que le service « ollama » tourne.")
    if not installed:
        return False, f"« {name} » n'est pas installé : cliquez sur « Télécharger le modèle »."
    try:
        get_chat_client("local", "").chat.completions.create(
            model=name, messages=[{"role": "user", "content": "Dis OK."}], max_tokens=5)
        return True, f"Modèle local « {name} » prêt."
    except Exception as e:
        return False, f"Le modèle local « {name} » ne répond pas : {e}"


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
    """Charge un modèle d'embedding local UNE seule fois (c'est lent), puis le garde en mémoire."""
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
def generate_answer(chat_client, model, question, context_chunks, history):
    """
    Construit le prompt = consignes + morceaux retrouvés + question,
    puis renvoie la réponse du LLM mot par mot (yield = envoyer un morceau à la fois).
    `chat_client` peut être OpenRouter OU Ollama : le code est identique.
    """
    context = "\n\n---\n\n".join(context_chunks)
    system_prompt = (
        "You are a helpful assistant. Answer ONLY using the context below. "
        "If the answer is not in the context, say you don't know. "
        "Reply in the same language as the question.\n\n"
        f"CONTEXT:\n{context}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    messages += history                                    # anciens messages du chat
    messages.append({"role": "user", "content": question})

    stream = chat_client.chat.completions.create(model=model, messages=messages, stream=True)
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content
