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
    model = st.text_input("Modèle de chat", value="nvidia/nemotron-3.5-super-vl:free")

    # --- Choix de la source des embeddings : API ou modèle local ---
    source = st.radio("Embeddings", ["Local (gratuit)", "OpenRouter (API)"])
    if source.startswith("Local"):
        choice = st.selectbox("Modèle local", backend.LOCAL_MODEL_PRESETS + ["Autre..."])
        if choice == "Autre...":
            choice = st.text_input("Nom Hugging Face (supporté par fastembed)",
                                   value="BAAI/bge-base-en-v1.5")
        embedding_model = "local:" + choice          # le préfixe "local:" dit au backend d'utiliser la machine
    else:
        embedding_model = st.text_input("Modèle d'embedding (API)",
                                        value="openai/text-embedding-3-small")

    top_k = st.slider("Morceaux à retrouver", 1, 10, 4)
    chunk_size = st.slider("Taille des morceaux (caractères)", 200, 2000, 800, step=100)

    # --- Bouton de vérification des connexions ---
    if st.button("🔌 Tester les connexions"):
        client = backend.get_client(api_key)
        with st.spinner("Vérification en cours..."):
            checks = [backend.check_api_key(api_key)]
            if checks[0][0]:                          # on teste les modèles seulement si la clé est bonne
                checks.append(backend.check_chat_model(client, model))
                checks.append(backend.check_embedding_model(client, embedding_model))
        for ok, message in checks:
            (st.success if ok else st.error)(message)

    # --- Documents ---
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
    if not api_key:
        st.error("Entrez votre clé API OpenRouter dans la barre latérale.")
    elif "chunks" not in st.session_state:
        st.error("Ajoutez des documents puis cliquez sur « Construire la base de connaissances ».")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        try:
            client = backend.get_client(api_key)
            # Étape 4 : retrouver les morceaux (MÊME modèle d'embedding que pour l'indexation !)
            context = backend.retrieve(client, question, st.session_state.chunks,
                                       st.session_state.vectors,
                                       st.session_state.embedding_model, top_k)
            # Étape 5 : le LLM répond, en streaming
            with st.chat_message("assistant"):
                answer = st.write_stream(
                    backend.generate_answer(client, model, question, context,
                                            st.session_state.messages))
                with st.expander("Sources utilisées"):
                    for c in context:
                        st.write(c)
            st.session_state.messages += [{"role": "user", "content": question},
                                          {"role": "assistant", "content": answer}]
        except Exception as e:
            st.error(f"Erreur : {e}. Cliquez sur « Tester les connexions » pour trouver la cause.")
