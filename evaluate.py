"""Testy asystenta kalorii (odpowiednik sekcji 10–11 notebooka CampusGuide).

Uruchom:  .venv\\Scripts\\python.exe evaluate.py            (pełny zestaw)
          .venv\\Scripts\\python.exe evaluate.py --no-agent (bez pytań do LLM, szybko)

Wyniki trafiają do pliku wyniki_testow.md — przydadzą się do obserwacji.
"""

import sys
from datetime import datetime

import pandas as pd

import core

# 1. Retriever — pytania sformułowane parafrazą, bez nazwy produktu z CSV.
PARAPHRASES = [
    ("ten gęsty kremowy jogurt do śniadania", "P001"),
    ("islandzki serek z dużą ilością białka", "P003"),
    ("ser w kostce do pierogów i na kanapki", "P004"),
    ("ziarnisty serek w kubeczku", "P005"),
    ("ciemne pieczywo na zakwasie", "P009"),
    ("placek do wrapa", "P011"),
    ("chrupiące płatki z miodem do jogurtu", "P016"),
    ("chude mięso z drobiu na obiad", "P017"),
    ("tłusta ryba z kwasami omega-3", "P020"),
    ("ryba z puszki do sałatki", "P021"),
    ("zielone warzywo gotowane na parze", "P025"),
    ("owoc z którego robi się guacamole", "P026"),
    ("leśne owoce do owsianki", "P029"),
    ("coś do smarowania chleba z mleka", "P031"),
    ("pasta z orzeszków ziemnych", "P033"),
    ("słodycz z dużą zawartością kakao", "P035"),
    ("przekąska na siłownię z białkiem", "P036"),
    ("kawa z mlekiem z kawiarni", "P037"),
    ("pierogi z ziemniakami i serem", "P039"),
    ("włoskie danie z mozzarellą", "P040"),
]

# 2. Rozpoznawanie produktu w narzędziu (czy odróżnia "jest w bazie" od "nie ma").
IN_BASE = {
    "pierś z kurczaka": "P017", "płatki owsiane": "P012", "mleko": "P006", "banan": "P027",
    "jajko": "P008", "chleb": "P009", "twarożek": "P004", "jajecznica": "P008",
    "pizza": "P040", "ryż": "P013", "oliwa": "P032", "batonik białkowy": "P036",
    "piersi kurczaka": "P017", "płatków owsianych": "P012", "ser żółty": "P007",
    "chleb zytni": "P009", "piza": "P040", "maslo": "P031",
}
OUT_OF_BASE = ["kebab", "sushi", "hamburger", "piwo", "cola", "frytki", "schabowy",
               "rosół", "ser feta", "kiełbasa", "pączek", "lody", "wino",
               "orzechy włoskie", "gruszka"]

# 3. Agent — różne typy pytań, w tym spoza bazy.
AGENT_QUESTIONS = [
    "Ile kalorii ma 200 g piersi z kurczaka?",
    "Ile kalorii ma jajko?",
    "Zjadłam owsiankę: 50 g płatków, 250 ml mleka i banana. Ile to kalorii?",
    "Na śniadanie: 2 kromki chleba żytniego, masło, 2 plastry szynki i pomidor. Podsumuj makro.",
    "Który produkt z nabiału ma najwięcej białka?",
    "Ile kalorii ma serek wiejski?",
    "Ile kalorii ma kebab?",
    "Zjadłam pizzę (2 kawałki) i wypiłam colę. Ile kalorii?",
    "Ile kalorii ma długopis?",
]

# 4. Pytania uzupełniające w trwającej rozmowie — tu model kusiło, żeby
#    odpowiadać bez narzędzia, naśladując poprzednią odpowiedź z historii.
FOLLOWUP_HISTORY = [
    {"role": "user", "content": "Ile kalorii ma jajko?"},
    {"role": "assistant", "content": "Jajko kurze ma 80 kcal w jednej sztuce (56 g). [P008]"},
]
FOLLOWUP_QUESTIONS = ["a ile kcal ma serek wiejski?", "A banan?", "A kebab?", "Dzięki!"]


def eval_retriever(col) -> pd.DataFrame:
    rows = []
    for question, expected in PARAPHRASES:
        hits = core.retrieve(col, question, k=5)
        ids = [h["product_id"] for h in hits]
        rows.append({
            "pytanie": question,
            "oczekiwany": expected,
            "top3": ", ".join(ids[:3]),
            "hit@1": expected in ids[:1],
            "hit@3": expected in ids[:3],
            "hit@5": expected in ids[:5],
            "dystans_top1": hits[0]["distance"],
        })
    return pd.DataFrame(rows)


def eval_resolver(tools) -> pd.DataFrame:
    """Test samego rozpoznawania 'jest w bazie / nie ma' — bez szacunków modelu."""
    tools = core.NutritionTools(tools.collection, tools.df.reset_index(), allow_estimates=False)
    rows = []
    for query, expected in IN_BASE.items():
        r = tools._nutrition(query, 100)
        got = r.get("product_id", "BRAK")
        rows.append({"zapytanie": query, "oczekiwane": expected, "wynik": got, "ok": got == expected})
    for query in OUT_OF_BASE:
        r = tools._nutrition(query, 100)
        got = r.get("product_id", "BRAK")
        rows.append({"zapytanie": query, "oczekiwane": "BRAK", "wynik": got, "ok": got == "BRAK"})
    return pd.DataFrame(rows)


def main():
    run_agent = "--no-agent" not in sys.argv
    col = core.get_collection()
    df = core.load_products()
    tools = core.NutritionTools(col, df)
    out = [f"# Wyniki testów — {datetime.now():%Y-%m-%d %H:%M}",
           f"Model czatu: `{core.CHAT_MODEL}`, embeddingi: `{core.EMBED_MODEL}`, "
           f"produktów w bazie: {col.count()}\n"]

    ret = eval_retriever(col)
    summary = {k: ret[f"hit@{k}"].mean() for k in (1, 3, 5)}
    print("Retriever:", {f"Hit@{k}": round(v, 2) for k, v in summary.items()})
    out += ["## 1. Retriever (parafrazy)",
            " · ".join(f"**Hit@{k} = {v:.2f}**" for k, v in summary.items()), "",
            ret.to_markdown(index=False), ""]

    res = eval_resolver(tools)
    print("Rozpoznawanie produktów:", f"{res['ok'].mean():.2f}")
    out += ["## 2. Rozpoznawanie produktu w narzędziu",
            f"Poprawnych: **{res['ok'].sum()}/{len(res)}**", "",
            res.to_markdown(index=False), ""]

    if run_agent:
        out.append("## 3. Agent")
        for q in AGENT_QUESTIONS:
            r = core.run_agent(tools, q)
            calls = "; ".join(f"`{s['tool']}({s['arguments']})`" for s in r.steps) or "brak"
            est = ", ".join(r.estimated) or "—"
            print(f"\nPYTANIE: {q}\nNARZĘDZIA: {calls}\nSZACUNKI: {est}\nODPOWIEDŹ: {r.answer}")
            out += [f"### {q}", f"- Narzędzia: {calls}", f"- Szacunki modelu: {est}",
                    f"- Czas: {r.seconds:.1f} s", "", r.answer, ""]

        out += ["## 4. Pytania uzupełniające",
                "Historia: „Ile kalorii ma jajko?” → odpowiedź o jajku.", ""]
        for q in FOLLOWUP_QUESTIONS:
            r = core.run_agent(tools, q, history=FOLLOWUP_HISTORY)
            calls = "; ".join(f"`{s['tool']}({s['arguments']})`" for s in r.steps) or "**brak**"
            print(f"\nUZUPEŁNIAJĄCE: {q}\nNARZĘDZIA: {calls}\nODPOWIEDŹ: {r.answer}")
            out += [f"### {q}", f"- Narzędzia: {calls}", "", r.answer, ""]

    with open(core.BASE_DIR / "wyniki_testow.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\nZapisano wyniki_testow.md")


if __name__ == "__main__":
    main()
