"""
app.py - le site web (frontend) fait avec Streamlit.
Lancer en local :  streamlit run app.py
Streamlit relance tout ce fichier à chaque clic, donc ce qu'on veut garder
en mémoire est stocké dans `st.session_state`.
"""

import os
import streamlit as st
import backend

st.set_page_config(page_title="RAG Chat", page_icon="📚")
st.title("📚 RAG Chat")

# ---------- BARRE LATÉRALE = RÉGLAGES ----------
with st.sidebar:
    st.header("⚙️ Réglages")
    api_key = st.text_input("Clé API OpenRouter", type="password",
                            value=os.getenv("OPENROUTER_API_KEY", ""))

    # --- 1) Modèle de CHAT : OpenRouter (en ligne) ou local (Ollama) ---
    st.subheader("💬 Modèle de chat")
    chat_source = st.radio("Source du chat", ["OpenRouter (API)", "Local (Ollama)"])
    use_local_chat = chat_source.startswith("Local")
    if use_local_chat:
        model = st.selectbox("Modèle local", backend.LOCAL_CHAT_PRESETS + ["Autre..."])
        if model == "Autre...":
            model = st.text_input("Nom Ollama (ex. qwen2.5:3b)", value="qwen2.5:3b")

        # Affiche si le modèle est déjà installé dans Ollama
        installed = backend.is_local_model_installed(model)
        if installed is None:
            st.warning("Serveur Ollama injoignable.")
        elif installed:
            st.success("Modèle installé ✅")
        else:
            st.info("Modèle non installé ⬇️")

        # Bouton de téléchargement avec barre de progression
        if st.button("⬇️ Télécharger le modèle"):
            bar = st.progress(0.0, text="Démarrage...")
            try:
                for p in backend.pull_local_model(model):
                    if p.get("error"):
                        raise RuntimeError(p["error"])
                    total = p.get("total") or 0
                    done = p.get("completed") or 0
                    bar.progress(min(done / total, 1.0) if total else 0.0,
                                 text=p.get("status", ""))
                st.success("Modèle prêt ! Vous pouvez poser vos questions.")
            except Exception as e:
                st.error(f"Téléchargement impossible : {e}")
    else:
        model = st.text_input("Modèle OpenRouter", value="nvidia/nemotron-3.5-super-vl:free")

    # --- 2) Embeddings : modèle local (fastembed) ou API ---
    st.subheader("🧭 Embeddings")
    source = st.radio("Source des embeddings", ["Local (gratuit)", "OpenRouter (API)"])
    if source.startswith("Local"):
        choice = st.selectbox("Modèle d'embedding local",
                              backend.LOCAL_MODEL_PRESETS + ["Autre..."])
        if choice == "Autre...":
            choice = st.text_input("Nom Hugging Face (supporté par fastembed)",
                                   value="BAAI/bge-base-en-v1.5")
        embedding_model = "local:" + choice          # le préfixe "local:" dit au backend d'utiliser la machine
    else:
        embedding_model = st.text_input("Modèle d'embedding (API)",
                                        value="openai/text-embedding-3-small")

    top_k = st.slider("Morceaux à retrouver", 1, 10, 4)
    chunk_size = st.slider("Taille des morceaux (caractères)", 200, 2000, 800, step=100)

    # La clé OpenRouter n'est nécessaire que si on utilise OpenRouter quelque part
    needs_key = (not use_local_chat) or (not embedding_model.startswith("local:"))

    # --- 3) Bouton de vérification des connexions ---
    if st.button("🔌 Tester les connexions"):
        embed_client = backend.get_client(api_key)
        results = []
        with st.spinner("Vérification en cours..."):
            key_ok = True
            if needs_key:
                key_ok, msg = backend.check_api_key(api_key)
                results.append((key_ok, msg))
            if use_local_chat:
                results.append(backend.check_local_chat_model(model))
            elif key_ok:
                results.append(backend.check_chat_model(embed_client, model))
            if key_ok or embedding_model.startswith("local:"):
                results.append(backend.check_embedding_model(embed_client, embedding_model))
        for ok, message in results:
            (st.success if ok else st.error)(message)

    # --- 4) Documents ---
    files = st.file_uploader("Documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Construire la base de connaissances") and files:
        try:
            with st.spinner("Lecture et vectorisation des documents..."):
                client = backend.get_client(api_key)
                text = "\n".join(backend.read_file(f) for f in files)            # étape 1
                chunks = backend.split_into_chunks(text, chunk_size)             # étape 2
                vectors = backend.embed(client, chunks, embedding_model)         # étape 3
                st.session_state.chunks = chunks
                st.session_state.vectors = vectors
                st.session_state.embedding_model = embedding_model
            st.success(f"Terminé ! {len(chunks)} morceaux indexés.")
        except Exception as e:
            st.error(f"Échec de l'indexation : {e}")

# ---------- CHAT ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:                 # afficher les anciens messages
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Posez une question sur vos documents...")
if question:
    if needs_key and not api_key:
        st.error("Entrez votre clé API OpenRouter, ou choisissez le chat ET les embeddings en local.")
    elif "chunks" not in st.session_state:
        st.error("Ajoutez des documents puis cliquez sur « Construire la base de connaissances ».")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            embed_client = backend.get_client(api_key)
            chat_client = backend.get_chat_client("local" if use_local_chat else "openrouter", api_key)
            # Étape 4 : retrouver les morceaux (MÊME modèle d'embedding que pour l'indexation !)
            context = backend.retrieve(embed_client, question, st.session_state.chunks,
                                       st.session_state.vectors,
                                       st.session_state.embedding_model, top_k)
            # Étape 5 : le LLM (local ou OpenRouter) répond, en streaming
            with st.chat_message("assistant"):
                answer = st.write_stream(
                    backend.generate_answer(chat_client, model, question, context,
                                            st.session_state.messages))
                with st.expander("Sources utilisées"):
                    for c in context:
                        st.write(c)
            st.session_state.messages += [{"role": "user", "content": question},
                                          {"role": "assistant", "content": answer}]
        except Exception as e:
            st.error(f"Erreur : {e}. Cliquez sur « Tester les connexions » pour trouver la cause.")
