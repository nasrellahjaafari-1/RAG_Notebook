"""
app.py - point d'entrée du site (Streamlit).  Lancer en local :  streamlit run app.py

Ce fichier fait 3 choses, à chaque clic de l'utilisateur :
  1. affiche la barre latérale (langue, bouton "Nouveau chat", réglages des modèles)
  2. range les réglages dans st.session_state.cfg
  3. affiche la page choisie : chat_page.py (le chat) ou history_page.py (l'historique)
"""

import os
import streamlit as st

import backend
import chat_store
from i18n import t

st.set_page_config(page_title="RAG Chat", page_icon="📚")

# Astuce : chaque widget a une `key`. Ainsi, changer de langue (donc de libellé) ne réinitialise pas les réglages.

OTHER = "__other__"   # valeur spéciale du menu déroulant : "Autre..." (nom saisi à la main)

# ---------- 1) Langue (anglais par défaut) ----------
with st.sidebar:
    st.radio(t("language"), ["en", "fr"], format_func={"en": "English", "fr": "Français"}.get,
             key="lang", horizontal=True)

# Un chat vide est créé au premier lancement
if "chat" not in st.session_state:
    chat_store.start_new_chat()

# ---------- 2) Navigation entre les deux pages ----------
pg = st.navigation([
    st.Page("chat_page.py", title=t("nav_chat"), icon="💬", default=True),
    st.Page("history_page.py", title=t("nav_history"), icon="🕘"),
])

# ---------- 3) Barre latérale : nouveau chat + réglages ----------
with st.sidebar:
    if st.button("➕ " + t("new_chat"), type="primary"):
        chat_store.start_new_chat()
        st.switch_page("chat_page.py")

    st.header("⚙️ " + t("settings"))

    # --- Modèle de CHAT : local (Ollama) par défaut, ou OpenRouter ---
    st.subheader("💬 " + t("chat_model"))
    chat_source = st.radio(t("chat_source"), ["local", "openrouter"],
                           format_func=lambda k: t("src_" + k), key="chat_source")
    if chat_source == "local":
        model = st.selectbox(t("local_model"), backend.LOCAL_CHAT_PRESETS + [OTHER],
                             format_func=lambda m: t("other") if m == OTHER else m,
                             key="local_chat_model")
        if model == OTHER:
            model = st.text_input(t("ollama_name"), value="qwen2.5:3b", key="ollama_name")

        # Le modèle est-il déjà installé dans Ollama ?
        installed = backend.is_local_model_installed(model)
        if installed is None:
            st.warning(t("ollama_down"))
        elif installed:
            st.success(t("model_installed"))
        else:
            st.info(t("model_missing"))

        # Bouton de téléchargement avec barre de progression
        if st.button("⬇️ " + t("download")):
            bar = st.progress(0.0, text=t("starting"))
            try:
                for p in backend.pull_local_model(model):
                    if p.get("error"):
                        raise RuntimeError(p["error"])
                    total = p.get("total") or 0
                    done = p.get("completed") or 0
                    bar.progress(min(done / total, 1.0) if total else 0.0, text=p.get("status", ""))
                st.success(t("download_done"))
            except Exception as e:
                st.error(t("download_failed", err=e))
    else:
        model = st.text_input(t("openrouter_model"), value="nvidia/nemotron-3.5-super-vl:free",
                              key="openrouter_model")

    # --- EMBEDDINGS : local (fastembed) par défaut, ou API ---
    st.subheader("🧭 " + t("embeddings"))
    emb_source = st.radio(t("emb_source"), ["local", "api"],
                          format_func=lambda k: t("emb_" + k), key="emb_source")
    if emb_source == "local":
        choice = st.selectbox(t("emb_local_model"), backend.LOCAL_MODEL_PRESETS + [OTHER],
                              format_func=lambda m: t("other") if m == OTHER else m,
                              key="local_emb_model")
        if choice == OTHER:
            choice = st.text_input(t("hf_name"), value="BAAI/bge-base-en-v1.5", key="hf_name")
        embedding_model = "local:" + choice      # le préfixe "local:" dit au backend d'utiliser la machine
    else:
        embedding_model = st.text_input(t("emb_api_model"), value="openai/text-embedding-3-small",
                                    key="emb_api_model")

    top_k = st.slider(t("top_k"), 1, 10, 4, key="top_k")
    chunk_size = st.slider(t("chunk_size"), 200, 2000, 800, step=100, key="chunk_size")

    # --- Clé API : demandée seulement si OpenRouter est utilisé quelque part ---
    needs_key = chat_source == "openrouter" or emb_source == "api"
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if needs_key:
        api_key = st.text_input(t("api_key"), type="password", value=api_key, key="api_key")

    # --- Vérification des connexions ---
    if st.button("🔌 " + t("test")):
        results = []
        with st.spinner(t("checking")):
            key_ok = True
            if needs_key:
                key_ok, key, params = backend.check_api_key(api_key)
                results.append((key_ok, key, params))
            if chat_source == "local":
                results.append(backend.check_local_chat_model(model))
            elif key_ok:
                results.append(backend.check_chat_model(model, api_key))
            if key_ok or emb_source == "local":
                results.append(backend.check_embedding_model(embedding_model, api_key))
        for ok, key, params in results:
            (st.success if ok else st.error)(t(key, **params))

# Les pages lisent les réglages ici
st.session_state.cfg = {
    "api_key": api_key, "chat_source": chat_source, "model": model,
    "emb_source": emb_source, "embedding_model": embedding_model,
    "top_k": top_k, "chunk_size": chunk_size, "needs_key": needs_key,
}

pg.run()
