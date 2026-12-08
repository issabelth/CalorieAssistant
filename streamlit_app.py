import requests
import streamlit as st

import core
import shared

st.set_page_config(page_title="Asystent kalorii", page_icon=":material/nutrition:")

# Bez działającej Ollamy nic nie zadziała — lepiej powiedzieć to od razu.
try:
    models = shared.installed_models()
except requests.RequestException:
    st.error(
        "Uruchom Ollamę (aplikacja Ollama albo `ollama serve`) i odśwież stronę.",
        title="Nie mogę połączyć się z Ollamą",
    )
    st.stop()

missing = [m for m in (core.CHAT_MODEL, core.EMBED_MODEL)
           if not any(name.split(":")[0] == m.split(":")[0] for name in models)]
if missing:
    st.error(f"Pobierz je poleceniem: `ollama pull {' '.join(missing)}`",
             title="Brakuje modeli w Ollamie")
    st.stop()

with st.sidebar:
    chat_models = [m for m in models if not m.startswith(core.EMBED_MODEL)]
    st.selectbox(
        "Model czatu",
        chat_models,
        index=chat_models.index(core.CHAT_MODEL) if core.CHAT_MODEL in chat_models else 0,
        key="model",
        help="Do trybu agenta potrzebny jest model obsługujący narzędzia (np. qwen2.5).",
    )

page = st.navigation([
    st.Page("app_pages/czat.py", title="Czat", icon=":material/chat:", default=True),
    st.Page("app_pages/produkty.py", title="Baza produktów", icon=":material/table:"),
])
page.run()
