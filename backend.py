"""
backend.py - la logique RAG, écrite avec LANGCHAIN (commentée pour débutants).

LangChain fournit des briques toutes prêtes. Notre pipeline devient :

  1. LIRE       le document en texte brut                  (pypdf)
  2. DÉCOUPER   le texte en morceaux                       (RecursiveCharacterTextSplitter)
  3. EMBEDDER   morceaux -> vecteurs, puis les stocker     (Embeddings + InMemoryVectorStore)
  4. RETROUVER  les morceaux proches de la question        (retriever)
  5. GÉNÉRER    prompt | modèle | parseur  = une "chaîne"  (ChatPromptTemplate | ChatOpenAI | StrOutputParser)

Deux choix indépendants :
  - EMBEDDINGS : locaux (fastembed, gratuit) ou via l'API OpenRouter
  - CHAT       : modèle local léger (Ollama, ex. Qwen 1.5B) ou modèle OpenRouter
OpenRouter ET Ollama parlent le format d'API OpenAI, donc la même classe ChatOpenAI sert aux deux.
"""

import json
import os
from functools import lru_cache

import httpx                                              # appels directs aux API (vérifications, Ollama)
from langchain_core.embeddings import Embeddings          # classe de base pour fabriquer un modèle d'embedding
from langchain_core.output_parsers import StrOutputParser # transforme la réponse du modèle en simple texte
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore   # base vectorielle en mémoire (sans installation)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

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

# Petits modèles de chat locaux (noms Ollama). Le premier est Qwen 1.5B.
LOCAL_CHAT_PRESETS = ["qwen2.5:1.5b", "qwen2.5:0.5b", "llama3.2:1b", "gemma3:1b"]


# =====================================================================
#  MODÈLES LANGCHAIN : embeddings et chat
# =====================================================================
@lru_cache(maxsize=2)
def _load_local_model(name):
    """Charge un modèle d'embedding local UNE seule fois (c'est lent), puis le garde en mémoire."""
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=name, cache_dir=MODELS_DIR)


class LocalEmbeddings(Embeddings):
    """
    Notre propre modèle d'embedding LangChain, branché sur fastembed (tourne sur votre machine).
    Il suffit d'écrire 2 méthodes pour que LangChain sache l'utiliser :
      - embed_documents : plusieurs textes -> plusieurs vecteurs (pour l'indexation)
      - embed_query     : une question     -> un vecteur
    """

    def __init__(self, model_name):
        self.model = _load_local_model(model_name)

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def get_embeddings(embedding_model, api_key):
    """
    Retourne un objet "embeddings" LangChain. Deux sources possibles :
      - "local:NOM_DU_MODELE" -> calcul sur VOTRE machine (gratuit, sans API)
      - sinon                 -> API d'embeddings d'OpenRouter
    """
    if embedding_model.startswith("local:"):
        return LocalEmbeddings(embedding_model.replace("local:", "", 1))
    return OpenAIEmbeddings(
        model=embedding_model,
        base_url=OPENROUTER_URL,
        api_key=api_key or "none",
        check_embedding_ctx_length=False,   # OpenRouter attend du texte brut (pas de découpage en tokens OpenAI)
        chunk_size=64,                      # on envoie les textes par lots de 64
    )


def get_chat_model(source, model, api_key, max_tokens=None):
    """
    Retourne le modèle de CHAT LangChain :
      - source == "local" -> serveur Ollama sur votre machine (la clé est ignorée mais obligatoire pour la lib)
      - sinon             -> OpenRouter
    """
    if source == "local":
        return ChatOpenAI(model=model, base_url=f"{OLLAMA_URL}/v1", api_key="ollama",
                          max_tokens=max_tokens)
    return ChatOpenAI(model=model, base_url=OPENROUTER_URL, api_key=api_key or "none",
                      max_tokens=max_tokens)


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


def check_chat_model(model, api_key):
    """Vérifie que le modèle de chat OpenRouter existe puis le teste avec une mini-question."""
    try:
        if model not in _list_openrouter_models():
            return False, f"Le modèle « {model} » n'existe pas dans la liste OpenRouter (vérifiez l'id exact)."
    except Exception:
        pass  # si la liste est inaccessible, on passe directement au test réel
    try:
        get_chat_model("openrouter", model, api_key, max_tokens=5).invoke("Dis OK.")
        return True, f"Modèle de chat « {model} » disponible."
    except Exception as e:
        return False, f"Le modèle de chat « {model} » ne répond pas : {e}"


def check_embedding_model(embedding_model, api_key):
    """Teste le modèle d'embedding (local ou API) en vectorisant un mot."""
    try:
        if embedding_model.startswith("local:"):
            name = embedding_model.replace("local:", "", 1)
            from fastembed import TextEmbedding
            supported = {m["model"] for m in TextEmbedding.list_supported_models()}
            if name not in supported:
                return False, f"« {name} » n'est pas supporté par fastembed."
        vector = get_embeddings(embedding_model, api_key).embed_query("test")
        return True, f"Embedding « {embedding_model} » OK (dimension {len(vector)})."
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
        get_chat_model("local", name, "", max_tokens=5).invoke("Dis OK.")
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
    Coupe le texte en morceaux d'environ `chunk_size` caractères.
    Le "Recursive" splitter essaie de couper aux paragraphes, puis aux phrases, puis aux mots :
    les morceaux sont donc plus propres qu'une coupe à longueur fixe.
    `overlap` = caractères partagés entre deux morceaux voisins.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


# =====================================================================
#  ÉTAPE 3 : EMBEDDER + STOCKER
# =====================================================================
def build_vector_store(chunks, embeddings):
    """
    Transforme chaque morceau en vecteur ET le range dans une base vectorielle.
    La base garde le modèle d'embedding : plus tard, la question sera vectorisée
    avec exactement le même modèle (impossible de se tromper).
    """
    if not chunks:
        raise ValueError("Aucun texte trouvé dans les documents (PDF scanné ?).")
    return InMemoryVectorStore.from_texts(chunks, embeddings)


# =====================================================================
#  ÉTAPE 4 : RETROUVER
# =====================================================================
def retrieve(store, question, top_k=4):
    """Retourne les `top_k` morceaux dont le sens est le plus proche de la question (similarité cosinus)."""
    retriever = store.as_retriever(search_kwargs={"k": top_k})
    return [doc.page_content for doc in retriever.invoke(question)]


# =====================================================================
#  ÉTAPE 5 : GÉNÉRER (une "chaîne" LangChain)
# =====================================================================
def generate_answer(llm, question, context_chunks, history):
    """
    Construit la chaîne :  prompt  |  modèle  |  parseur
    Le symbole | envoie la sortie d'une brique vers la suivante.
    `.stream()` renvoie ensuite la réponse morceau par morceau (yield from).
    `llm` peut être OpenRouter OU Ollama : le code est identique.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer ONLY using the context below. "
         "If the answer is not in the context, say you don't know. "
         "Reply in the same language as the question.\n\nCONTEXT:\n{context}"),
        MessagesPlaceholder("history"),        # ici viennent s'insérer les anciens messages du chat
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    yield from chain.stream({
        "context": "\n\n---\n\n".join(context_chunks),
        "history": history,
        "question": question,
    })
