import json
import uuid

import pandas as pd
import streamlit as st

import core
import shared

TOOL_LABELS = {
    "calculate_nutrition": ":material/calculate: Liczenie produktu",
    "sum_meal": ":material/restaurant: Sumowanie posiłku",
    "top_products": ":material/leaderboard: Ranking produktów",
    "search_products": ":material/search: Wyszukiwanie w bazie",
    "rewrite_question": ":material/edit_note: Doprecyzowanie pytania",
}
MODES = {
    "Agent": "Model sam wybiera narzędzia: najpierw szuka w bazie, liczy porcje, "
             "sumuje posiłki, robi rankingi.",
    "RAG": "Retriever pobiera k produktów, a model odpowiada tylko na ich podstawie.",
    "Bez RAG": "Sam model, bez bazy — do porównania, jak bardzo zgaduje.",
}
SUGGESTIONS = {
    ":material/egg: Ile kalorii ma jajko?": "Ile kalorii ma jajko?",
    ":material/breakfast_dining: Policz śniadanie":
        "Na śniadanie: 2 kromki chleba żytniego, masło, 2 plastry szynki i pomidor. Ile to kalorii?",
    ":material/leaderboard: Najwięcej białka w nabiale": "Który produkt z nabiału ma najwięcej białka?",
    ":material/help: Produkt spoza bazy": "Ile kalorii ma kebab?",
}

messages = st.session_state.setdefault("messages", [])


def new_chat() -> None:
    st.session_state.messages = []


with st.sidebar:
    st.segmented_control("Tryb", list(MODES), default="Agent", key="mode",
                         required=True)
    st.caption(MODES[st.session_state.mode])
    if st.session_state.mode == "Agent":
        st.toggle("Szacuj produkty spoza bazy", value=True, key="estimates",
                  help="Najpierw zawsze szukam w bazie. Gdy produktu w niej nie ma, "
                       "włączone: podaję szacunek z wiedzy modelu (wyraźnie oznaczony); "
                       "wyłączone: odpowiadam, że produktu nie ma w bazie.")
    st.slider("Liczba pobieranych produktów (k)", 1, 8, 4, key="k",
              help="Ile produktów retriever przekazuje modelowi w trybie RAG "
                   "i w narzędziu wyszukiwania agenta.")
    st.button("Nowa rozmowa", icon=":material/edit_square:", width="stretch",
              on_click=new_chat)


def step_detail(step: dict) -> str:
    args = json.dumps(step["arguments"], ensure_ascii=False)
    try:
        result = json.dumps(json.loads(step["result"]), ensure_ascii=False, indent=2)
        lang = "json"
    except (json.JSONDecodeError, TypeError):
        result, lang = step["result"], "text"
    return f"Argumenty: `{args}`\n\n```{lang}\n{result}\n```"


def render_sources(sources: list[dict], key: str) -> None:
    df = pd.DataFrame(sources)[["product_id", "name", "distance"]]
    st.dataframe(
        df, hide_index=True, key=key,
        column_config={"product_id": "ID", "name": "Produkt", "distance": "Dystans"},
        alt="Produkty pobrane przez retriever; mniejszy dystans to lepsze dopasowanie",
    )


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if steps := msg.get("steps"):
            s = msg["seconds"]
            with st.status(f"Agent użył narzędzi ({s:.1f} s)", type="compact", state="complete"):
                for step in steps:
                    with st.status(TOOL_LABELS.get(step["tool"], step["tool"]),
                                   type="step", state="complete"):
                        st.markdown(step_detail(step))
        render_body(msg)


def render_body(msg: dict) -> None:
    """Źródła, treść i tryb — wspólne dla historii i świeżej odpowiedzi."""
    if sources := msg.get("sources"):
        with st.expander(f"Źródła ({len(sources)})", icon=":material/source:"):
            render_sources(sources, key=f"src_{msg['id']}")
    st.markdown(msg["content"])
    if estimated := msg.get("estimated"):
        st.caption(f":orange[:material/warning:] **Szacunek z wiedzy modelu, brak w bazie:** "
                   f"{', '.join(estimated)}. Dla dokładnych wartości dopisz produkt "
                   f"w zakładce „Baza produktów”.")
    if msg["role"] == "assistant" and msg.get("mode"):
        st.caption(f"Tryb: {msg['mode']}")


st.title("Asystent kalorii")

prompt = st.chat_input("Np. ile kalorii ma 150 g skyru z garścią borówek?",
                       submit_mode="disable")

if not messages:
    st.caption("Zapytaj o kalorie produktu, całego posiłku albo porównaj produkty z bazy.")
    suggestions = st.empty()
    picked = suggestions.pills("Przykładowe pytania", list(SUGGESTIONS),
                               label_visibility="collapsed")
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

for msg in messages:
    render_message(msg)

if prompt:
    mode, k, model = st.session_state.mode, st.session_state.k, st.session_state.model
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    render_message(user_msg)

    tools = shared.tools()
    tools.search_k = k
    tools.allow_estimates = st.session_state.get("estimates", True)
    reply = {"id": uuid.uuid4().hex, "role": "assistant", "mode": mode}

    with st.chat_message("assistant"):
        if mode == "Agent":
            history = [{"role": m["role"], "content": m["content"]}
                       for m in messages[-6:] if m.get("mode", "Agent") == "Agent"]
            with st.status(":shimmer[Myślę…]", type="compact") as thinking:
                def show_step(step: dict) -> None:
                    s = thinking.status(TOOL_LABELS.get(step["tool"], step["tool"]),
                                        type="step", state="complete")
                    s.markdown(step_detail(step))

                result = core.run_agent(tools, prompt, history=history, model=model,
                                        on_step=show_step)
                label = (f"Agent użył narzędzi ({result.seconds:.1f} s)" if result.steps
                         else f"Odpowiedź bez narzędzi ({result.seconds:.1f} s)")
                thinking.update(label=label, state="complete")
            reply.update(content=result.answer, steps=result.steps, seconds=result.seconds,
                         estimated=result.estimated)

        elif mode == "RAG":
            with st.spinner("Szukam w bazie i odpowiadam…"):
                answer, sources = core.rag_answer(tools.collection, prompt, k=k, model=model)
            reply.update(content=answer, sources=sources)

        else:
            with st.spinner("Odpowiadam bez bazy…"):
                answer = core.chat([
                    {"role": "system", "content": "Odpowiadaj po polsku, krótko. "
                     "Jeśli nie znasz szczegółów, nie zgaduj."},
                    {"role": "user", "content": prompt},
                ], model=model).get("content", "")
            reply.update(content=answer)

        # Odpowiedź rysujemy od razu, bez st.rerun(): rerun działa przez wyjątek
        # RerunException, na którym debugger Visual Studio zatrzymywał się przy
        # każdej wiadomości. Przy następnym uruchomieniu skryptu odpowiedź
        # narysuje się już z historii.
        render_body(reply)

    messages += [user_msg, reply]
