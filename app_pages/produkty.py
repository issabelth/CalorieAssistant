import pandas as pd
import streamlit as st

import core

REQUIRED = ["product_id", "category", "name", "kcal_100g", "protein_100g",
            "fat_100g", "carbs_100g", "portion_g"]

st.title("Baza produktów")
st.caption(
    "Tu dopisujesz własne produkty. Po zapisaniu baza wektorowa przelicza się "
    "automatycznie przy następnym pytaniu. Wartości podawaj na 100 g."
)

df = core.load_products()

edited = st.data_editor(
    df,
    num_rows="dynamic",
    hide_index=True,
    key="products_editor",
    alt="Tabela produktów z wartościami odżywczymi na 100 g, do edycji",
    column_config={
        "product_id": st.column_config.TextColumn("ID", required=True, width="small"),
        "category": st.column_config.SelectboxColumn(
            "Kategoria", options=sorted(df["category"].unique()), required=True),
        "name": st.column_config.TextColumn("Nazwa", required=True),
        "description": st.column_config.TextColumn("Opis", width="medium"),
        "keywords": st.column_config.TextColumn(
            "Słowa kluczowe", help="Inne nazwy i skojarzenia — pomagają w wyszukiwaniu"),
        "kcal_100g": st.column_config.NumberColumn("kcal", min_value=0, required=True),
        "protein_100g": st.column_config.NumberColumn("Białko g", min_value=0, required=True),
        "fat_100g": st.column_config.NumberColumn("Tłuszcz g", min_value=0, required=True),
        "carbs_100g": st.column_config.NumberColumn("Węgl. g", min_value=0, required=True),
        "portion_g": st.column_config.NumberColumn("Porcja g", min_value=1, required=True),
        "portion_desc": st.column_config.TextColumn("Opis porcji"),
    },
)


def validate(frame: pd.DataFrame) -> list[str]:
    errors = []
    if frame[REQUIRED].isna().any().any():
        errors.append("Uzupełnij wymagane kolumny: ID, kategoria, nazwa, wartości odżywcze i porcja.")
    ids = frame["product_id"].astype(str).str.strip()
    if ids.duplicated().any():
        errors.append(f"Powtarzające się ID: {', '.join(sorted(set(ids[ids.duplicated()])))}.")
    return errors


def save(frame: pd.DataFrame) -> None:
    """Callback przycisku: wykonuje się PRZED kolejnym przebiegiem skryptu,
    więc tabela narysuje się już z nowego CSV — bez st.rerun()."""
    if errors := validate(frame):
        st.session_state.save_errors = errors
        return
    frame = frame.fillna({"description": "", "keywords": "", "portion_desc": "porcja"})
    frame.to_csv(core.CSV_PATH, index=False)
    # Edytor pamięta zmiany względem starej tabeli — po zapisie trzeba go
    # wyczyścić, inaczej dodane wiersze nałożyłyby się drugi raz.
    del st.session_state["products_editor"]
    st.session_state.saved_notice = True


next_id = f"P{len(df) + 1:03d}"
changed = not edited.equals(df)

with st.container(horizontal=True, vertical_alignment="center"):
    st.button("Zapisz zmiany", icon=":material/save:", type="primary",
              disabled=not changed, on_click=save, args=(edited,))
    st.caption(f"{len(edited)} produktów · sugerowane ID nowego produktu: {next_id}")

for error in st.session_state.pop("save_errors", []):
    st.error(error, title="Nie zapisano")

if st.session_state.pop("saved_notice", False):
    st.success("Baza wektorowa przeliczy się przy następnym pytaniu.", title="Zapisano zmiany")
