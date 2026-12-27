"""
chat_page.py - la page de chat.
Dès qu'on ajoute des documents, la base de connaissances se construit AUTOMATIQUEMENT.
"""

import streamlit as st

import backend
import chat_store
from i18n import t

cfg = st.session_state.cfg          # réglages choisis dans la barre latérale (voir app.py)
chat = st.session_state.chat        # le chat en cours (titre, messages...)
chat_id = chat["id"]

st.title("💬 " + (chat["title"] or t("new_chat_title")))


def build_knowledge_base(files):
    """Lire -> découper -> embedder -> sauvegarder la base de CE chat."""
    if cfg["emb_source"] == "api" and not cfg["api_key"]:
        st.error(t("need_key"))
        return
    try:
        with st.spinner(t("indexing")):
            text = "\n".join(backend.read_file(f) for f in files)                  # étape 1
            chunks = backend.split_into_chunks(text, cfg["chunk_size"])           # étape 2
            embeddings = backend.get_embeddings(cfg["embedding_model"], cfg["api_key"])
            store = backend.build_vector_store(chunks, embeddings)                # étape 3
            backend.save_vector_store(store, chat_store.kb_path(chat_id))
        st.session_state.store = store
        chat["embedding_model"] = cfg["embedding_model"]
        chat["n_chunks"] = len(chunks)
        chat_store.save_chat(chat)
        st.success(t("indexed", n=len(chunks)))
    except Exception as e:
        st.error(t("index_failed", err=e))


# ---------- Documents : construction automatique ----------
with st.expander("📎 " + t("documents"), expanded=st.session_state.store is None):
    # La clé du widget contient l'id du chat : chaque chat a son propre envoi de fichiers
    files = st.file_uploader(t("upload"), type=["pdf", "txt", "md"],
                             accept_multiple_files=True, key=f"upload_{chat_id}")
    if files:
        # "Signature" = noms + tailles des fichiers. Si elle change, on reconstruit.
        signature = sorted((f.name, f.size) for f in files)
        if st.session_state.get(f"signature_{chat_id}") != signature:
            st.session_state[f"signature_{chat_id}"] = signature
            build_knowledge_base(files)
        elif st.button("🔄 " + t("rebuild")):      # utile après un changement de réglages
            build_knowledge_base(files)
    if st.session_state.store is not None:
        st.caption(t("kb_ready", n=chat["n_chunks"], model=chat["embedding_model"]))

# ---------- Anciens messages ----------
for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(t("sources")):
                for source in msg["sources"]:
                    st.write(source)

# ---------- Nouvelle question ----------
question = st.chat_input(t("ask"))
if question:
    local_installed = backend.is_local_model_installed(cfg["model"]) if cfg["chat_source"] == "local" else True
    if cfg["needs_key"] and not cfg["api_key"]:
        st.error(t("need_key"))
    elif st.session_state.store is None:
        st.error(t("no_docs"))
    elif local_installed is False:
        st.error(t("model_not_installed", model=cfg["model"]))
    else:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            # Étape 4 : retrouver les morceaux (la base utilise le MÊME modèle d'embedding qu'à l'indexation)
            context = backend.retrieve(st.session_state.store, question, cfg["top_k"])
            # Étape 5 : la chaîne LangChain répond en streaming (on garde les 6 derniers messages seulement,
            # pour rester léger avec un petit modèle)
            llm = backend.get_chat_model(cfg["chat_source"], cfg["model"], cfg["api_key"])
            history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"][-6:]]
            with st.chat_message("assistant"):
                answer = st.write_stream(backend.generate_answer(llm, question, context, history))
                with st.expander(t("sources")):
                    for source in context:
                        st.write(source)
            chat["messages"] += [{"role": "user", "content": question},
                                 {"role": "assistant", "content": answer, "sources": context}]
            if not chat["title"]:
                chat["title"] = question[:50]          # le titre = début de la première question
            chat_store.save_chat(chat)                 # sauvegarde -> le chat apparaît dans l'historique
        except Exception as e:
            st.error(t("error", err=e))
