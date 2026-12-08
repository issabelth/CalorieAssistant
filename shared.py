"""Zasoby współdzielone przez strony aplikacji Streamlit."""

import streamlit as st

import core


@st.cache_resource(show_spinner="Przygotowuję bazę produktów…")
def get_tools(csv_mtime: float) -> core.NutritionTools:
    """Kolekcja Chroma + narzędzia. Klucz `csv_mtime` sprawia, że po zapisaniu
    zmian w CSV zasób tworzy się od nowa (a Chroma przelicza embeddingi)."""
    collection = core.get_collection()
    return core.NutritionTools(collection, core.load_products())


def tools() -> core.NutritionTools:
    return get_tools(core.CSV_PATH.stat().st_mtime)


@st.cache_data(ttl=60, show_spinner=False)
def installed_models() -> list[str]:
    return core.installed_models()
