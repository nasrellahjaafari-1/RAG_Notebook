"""
history_page.py - la page "Historique" : la liste des chats enregistrés.
Pour chaque chat : ouvrir ou supprimer. Un bouton permet de commencer un nouveau chat.
"""

import time

import streamlit as st

import chat_store
from i18n import t

cfg = st.session_state.cfg
current_id = st.session_state.chat["id"]

st.title("🕘 " + t("history_title"))

if st.button("➕ " + t("new_chat"), type="primary", key="history_new_chat"):
    chat_store.start_new_chat()
    st.switch_page("chat_page.py")

chats = chat_store.list_chats()
if not chats:
    st.info(t("history_empty"))

for chat in chats:
    with st.container(border=True):
        info_col, open_col, delete_col = st.columns([6, 2, 2])
        title = chat["title"] or t("untitled")
        if chat["id"] == current_id:
            title += f"  ·  *{t('current')}*"
        info_col.markdown(f"**{title}**")
        date = time.strftime("%Y-%m-%d %H:%M", time.localtime(chat["updated"]))
        details = [date, t("messages_count", n=len(chat["messages"]))]
        if chat.get("n_chunks"):
            details.append(t("chunks_count", n=chat["n_chunks"]))
        info_col.caption("  ·  ".join(details))

        if open_col.button(t("open"), key=f"open_{chat['id']}"):
            chat_store.open_chat(chat["id"], cfg["api_key"])
            st.switch_page("chat_page.py")
        if delete_col.button(t("delete"), key=f"delete_{chat['id']}"):
            chat_store.delete_chat(chat["id"])
            if chat["id"] == current_id:
                chat_store.start_new_chat()
            st.rerun()
