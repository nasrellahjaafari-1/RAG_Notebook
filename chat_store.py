"""
chat_store.py - sauvegarde des chats sur le disque (un petit fichier JSON par chat).

  data/chats/<id>.json  -> titre, messages, infos de la base de connaissances
  data/kb/<id>.json     -> la base vectorielle du chat (vecteurs des documents)

Dans Docker, le dossier data/ est relié à ./data sur votre PC : l'historique survit aux redémarrages.
"""

import json
import os
import time
import uuid

import streamlit as st

import backend

DATA_DIR = os.getenv("DATA_DIR", "./data")
CHATS_DIR = os.path.join(DATA_DIR, "chats")
KB_DIR = os.path.join(DATA_DIR, "kb")


def kb_path(chat_id):
    return os.path.join(KB_DIR, f"{os.path.basename(chat_id)}.json")


def _chat_path(chat_id):
    return os.path.join(CHATS_DIR, f"{os.path.basename(chat_id)}.json")


def new_chat_dict():
    """Un chat vide. Il n'est écrit sur le disque qu'au premier message ou à la première base construite."""
    now = time.time()
    return {"id": uuid.uuid4().hex[:12], "title": "", "created": now, "updated": now,
            "messages": [], "embedding_model": None, "n_chunks": 0}


def save_chat(chat):
    chat["updated"] = time.time()
    os.makedirs(CHATS_DIR, exist_ok=True)
    with open(_chat_path(chat["id"]), "w", encoding="utf-8") as f:
        json.dump(chat, f, ensure_ascii=False, indent=1)


def load_chat(chat_id):
    with open(_chat_path(chat_id), encoding="utf-8") as f:
        return json.load(f)


def list_chats():
    """Tous les chats enregistrés, du plus récent au plus ancien."""
    chats = []
    if os.path.isdir(CHATS_DIR):
        for name in os.listdir(CHATS_DIR):
            try:
                with open(os.path.join(CHATS_DIR, name), encoding="utf-8") as f:
                    chats.append(json.load(f))
            except (OSError, ValueError):
                pass                              # fichier illisible : on l'ignore
    return sorted(chats, key=lambda c: c.get("updated", 0), reverse=True)


def delete_chat(chat_id):
    for path in (_chat_path(chat_id), kb_path(chat_id)):
        if os.path.exists(path):
            os.remove(path)


# ----- aide pour l'état de la session Streamlit -----
def start_new_chat():
    """Commence un chat vide (sans base de connaissances)."""
    st.session_state.chat = new_chat_dict()
    st.session_state.store = None


def open_chat(chat_id, api_key):
    """Rouvre un chat enregistré, avec sa base de connaissances si elle existe."""
    chat = load_chat(chat_id)
    st.session_state.chat = chat
    st.session_state.store = None
    if chat.get("embedding_model") and os.path.exists(kb_path(chat_id)):
        embeddings = backend.get_embeddings(chat["embedding_model"], api_key)
        st.session_state.store = backend.load_vector_store(kb_path(chat_id), embeddings)
