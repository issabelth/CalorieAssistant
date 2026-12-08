"""Rdzeń asystenta kalorii: baza wektorowa (Chroma), RAG i agent z narzędziami.

Wszystko działa lokalnie przez Ollamę:
- embeddingi: bge-m3 (wielojęzyczny, dobrze radzi sobie z polskim),
- model czatu: qwen2.5:7b (obsługuje natywne wywoływanie narzędzi).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
import pandas as pd
import requests

OLLAMA_URL = "http://127.0.0.1:11434"
CHAT_MODEL = "qwen2.5:7b"
EMBED_MODEL = "bge-m3"

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "data" / "produkty.csv"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "produkty"

# Poniżej tej odległości kosinusowej przyjmujemy dopasowanie nawet bez
# zgodności słów. Wartość dobrana eksperymentalnie dla bge-m3 (zob. evaluate.py).
SEMANTIC_ACCEPT_DISTANCE = 0.42


def _normalize(text: str) -> str:
    """Małe litery, bez polskich znaków i interpunkcji: 'Żytni,' -> 'zytni'."""
    text = str(text).lower().replace("ł", "l")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", text)


class ProductNotFound(Exception):
    def __init__(self, query: str, closest: list[str]):
        super().__init__(query)
        self.query = query
        self.closest = closest


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def embed(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def chat(messages: list[dict], model: str = CHAT_MODEL, tools: list | None = None,
         temperature: float = 0.0, schema: dict | None = None) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 600},
    }
    if tools:
        payload["tools"] = tools
    if schema:
        payload["format"] = schema  # odpowiedź w JSON zgodnym ze schematem
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
    response.raise_for_status()
    return response.json()["message"]


def installed_models() -> list[str]:
    response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    response.raise_for_status()
    return sorted(m["name"] for m in response.json()["models"])


# ---------------------------------------------------------------------------
# Dane i baza wektorowa
# ---------------------------------------------------------------------------

def load_products(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(csv_path, dtype={"product_id": str})


def make_document(row: pd.Series) -> str:
    """Tekst, który trafia do embeddingu. Wartości liczbowe też są w tekście,
    żeby model w RAG widział je w kontekście."""
    return (
        f"{row['name']} (kategoria: {row['category']}). {row['description']} "
        f"Słowa kluczowe: {row['keywords']}. "
        f"Na 100 g: {row['kcal_100g']} kcal, białko {row['protein_100g']} g, "
        f"tłuszcz {row['fat_100g']} g, węglowodany {row['carbs_100g']} g. "
        f"Typowa porcja: {row['portion_desc']} = {row['portion_g']} g."
    )


def _csv_fingerprint(csv_path: Path) -> str:
    return hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16] + ":" + EMBED_MODEL


def get_collection(csv_path: Path = CSV_PATH, chroma_dir: Path = CHROMA_DIR):
    """Zwraca kolekcję Chroma. Przelicza embeddingi tylko wtedy, gdy zmienił się
    plik CSV albo model embeddingów, więc kolejne uruchomienia są szybkie."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    fingerprint = _csv_fingerprint(csv_path)

    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
        if (collection.metadata or {}).get("fingerprint") == fingerprint:
            return collection
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # kolekcja jeszcze nie istnieje

    df = load_products(csv_path)
    documents = [make_document(row) for _, row in df.iterrows()]
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "fingerprint": fingerprint},
        embedding_function=None,
    )
    collection.add(
        ids=df["product_id"].tolist(),
        documents=documents,
        embeddings=embed(documents),
        metadatas=df[["name", "category"]].to_dict("records"),
    )
    return collection


def retrieve(collection, query: str, k: int = 4) -> list[dict]:
    result = collection.query(
        query_embeddings=embed([query]),
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "product_id": result["ids"][0][i],
            "name": result["metadatas"][0][i]["name"],
            "category": result["metadatas"][0][i]["category"],
            "distance": round(result["distances"][0][i], 4),
            "content": result["documents"][0][i],
        }
        for i in range(len(result["ids"][0]))
    ]


def format_context(rows: list[dict]) -> str:
    return "\n\n".join(f"[{r['product_id']}] {r['content']}" for r in rows)


# ---------------------------------------------------------------------------
# RAG (bez agenta) — do porównań i testów
# ---------------------------------------------------------------------------

RAG_SYSTEM = (
    "Jesteś asystentem kalorii. Odpowiadaj po polsku, krótko. "
    "Korzystaj wyłącznie z przekazanego kontekstu z bazy produktów. "
    "Nie zgaduj wartości odżywczych. Jeśli kontekst nie wystarcza, powiedz: "
    "'Nie mam tego produktu w bazie'. Na końcu podaj identyfikatory źródeł "
    "w nawiasach kwadratowych."
)


def rag_answer(collection, question: str, k: int = 4, model: str = CHAT_MODEL):
    rows = retrieve(collection, question, k=k)
    answer = chat(
        [
            {"role": "system", "content": RAG_SYSTEM},
            {"role": "user", "content": f"KONTEKST:\n{format_context(rows)}\n\nPYTANIE: {question}"},
        ],
        model=model,
    ).get("content", "")
    return answer, rows


# ---------------------------------------------------------------------------
# Narzędzia agenta
# ---------------------------------------------------------------------------

ESTIMATE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_food": {"type": "boolean"},
        "name": {"type": "string"},
        "kcal_100g": {"type": "number"},
        "protein_100g": {"type": "number"},
        "fat_100g": {"type": "number"},
        "carbs_100g": {"type": "number"},
        "portion_g": {"type": "number"},
        "portion_desc": {"type": "string"},
    },
    "required": ["is_food", "name", "kcal_100g", "protein_100g", "fat_100g",
                 "carbs_100g", "portion_g", "portion_desc"],
}


class NutritionTools:
    """Narzędzia, które model może wywołać.

    Kolejność źródeł: najpierw baza (CSV + wyszukiwanie wektorowe), a dopiero
    gdy produktu w niej nie ma — szacunek z ogólnej wiedzy modelu (jeśli
    `allow_estimates`). Szacunek jest zawsze oznaczony w wyniku. Arytmetykę
    (gramy, porcje, sumy) i tak liczy Python."""

    def __init__(self, collection, df: pd.DataFrame, search_k: int = 4,
                 allow_estimates: bool = True, model: str = CHAT_MODEL):
        self.collection = collection
        self.df = df.set_index("product_id")
        self.search_k = search_k
        self.allow_estimates = allow_estimates
        self.model = model
        self._estimates: dict[str, dict | None] = {}  # pamięć szacunków w sesji

    def _estimate(self, product: str) -> dict | None:
        """Pyta model o typowe wartości na 100 g i typową porcję. Odpowiedź jest
        wymuszona schematem JSON, a wartości sprawdzane pod kątem sensu.
        Zwraca None, gdy to nie jedzenie albo wynik jest nieprawdopodobny."""
        key = _normalize(product).strip()
        if key in self._estimates:
            return self._estimates[key]
        reply = chat([
            {"role": "system", "content": "Jesteś dietetykiem. Podajesz typowe, uśrednione "
             "wartości odżywcze produktów na podstawie ogólnej wiedzy."},
            {"role": "user", "content": f"Produkt: {product}. Podaj typowe wartości na 100 g "
             "oraz typową porcję w gramach z krótkim opisem po polsku (np. '1 sztuka'). "
             "Pole name: pełna polska nazwa produktu. Jeśli to nie jest jedzenie ani "
             "napój, ustaw is_food=false."},
        ], model=self.model, schema=ESTIMATE_SCHEMA)
        try:
            data = json.loads(reply.get("content", ""))
            plausible = (data["is_food"]
                         and 0 <= data["kcal_100g"] <= 900
                         and all(0 <= data[k] <= 100 for k in ("protein_100g", "fat_100g", "carbs_100g"))
                         and 1 <= data["portion_g"] <= 2000)
        except (json.JSONDecodeError, KeyError, TypeError):
            plausible = False
        self._estimates[key] = data if plausible else None
        return self._estimates[key]

    # -- pomocnicze ---------------------------------------------------------

    def _lexical_match(self, query: str, pid: str) -> bool:
        """Czy każde istotne słowo zapytania (3+ litery) pasuje do jakiegoś słowa
        z nazwy lub słów kluczowych produktu? Słowo pasuje, gdy ma ten sam
        4-literowy początek (odmiana: "piersi", "płatków") albo jest bardzo
        podobne (literówki: "piza"). Polskie znaki są pomijane ("zytni")."""
        row = self.df.loc[pid]
        vocab = _normalize(f"{row['name']} {row['keywords']}").split()
        words = [w for w in _normalize(query).split() if len(w) >= 3]

        def matches(word: str) -> bool:
            return any(v.startswith(word[:4]) or
                       difflib.SequenceMatcher(None, word, v).ratio() >= 0.8
                       for v in vocab)

        return bool(words) and all(matches(w) for w in words)

    def _resolve(self, product: str) -> tuple[str, pd.Series, float | None]:
        """Zamienia ID albo nazwę produktu na wiersz z CSV.

        Sama odległość wektorowa nie wystarcza: dla bge-m3 krótkie nazwy spoza
        bazy ("cola", "kebab") bywają równie "blisko" jak produkty z bazy.
        Dlatego produkt przyjmujemy, gdy słowa zapytania pasują do nazwy lub
        słów kluczowych kandydata, albo gdy odległość jest bardzo mała."""
        key = str(product).strip()
        if key.upper() in self.df.index:
            return key.upper(), self.df.loc[key.upper()], None
        candidates = retrieve(self.collection, key, k=3)
        for cand in candidates:
            if self._lexical_match(key, cand["product_id"]):
                return cand["product_id"], self.df.loc[cand["product_id"]], cand["distance"]
        if candidates[0]["distance"] <= SEMANTIC_ACCEPT_DISTANCE:
            best = candidates[0]
            return best["product_id"], self.df.loc[best["product_id"]], best["distance"]
        raise ProductNotFound(key, [c["name"] for c in candidates])

    def _nutrition(self, product: str, grams: float | None = None,
                   portions: float | None = None) -> dict:
        estimated = False
        try:
            pid, row, distance = self._resolve(product)  # 1) baza (RAG)
        except ProductNotFound as exc:
            # Najbliższych kandydatów celowo nie przekazujemy modelowi: dla produktu
            # spoza bazy są przypadkowe (kebab -> serek wiejski) i model podawał je
            # jako "zamienniki".
            row = self._estimate(exc.query) if self.allow_estimates else None  # 2) wiedza modelu
            if row is None:
                return {"not_found": exc.query, "status": "brak produktu w bazie"}
            pid, distance, estimated = None, None, True
        note = None
        if grams not in (None, "", 0):
            grams = float(grams)
        elif portions not in (None, "", 0):
            grams = float(portions) * float(row["portion_g"])
            note = f"Przyjęto {portions} × {row['portion_desc']} ({row['portion_g']} g)."
        else:
            grams = float(row["portion_g"])
            note = f"Nie podano ilości, przyjęto typową porcję: {row['portion_desc']} ({row['portion_g']} g)."
        factor = grams / 100
        result = {
            "product_id": pid,
            "source": "szacunek modelu — brak w bazie" if estimated else "baza produktów",
            "name": row["name"],
            "grams": round(grams, 1),
            "kcal": round(row["kcal_100g"] * factor),
            "protein_g": round(row["protein_100g"] * factor, 1),
            "fat_g": round(row["fat_100g"] * factor, 1),
            "carbs_g": round(row["carbs_100g"] * factor, 1),
        }
        if estimated:
            del result["product_id"]
            result["estimated"] = True
        if note:
            result["note"] = note
        if distance is not None:
            result["matched_query"] = str(product)
        return result

    # -- narzędzia ----------------------------------------------------------

    def search_products(self, query: str, k: int | None = None) -> str:
        k = max(1, min(int(k or self.search_k), 8))
        return format_context(retrieve(self.collection, str(query), k=k))

    def calculate_nutrition(self, product: str, grams: float | None = None,
                            portions: float | None = None) -> str:
        return json.dumps(self._nutrition(product, grams, portions), ensure_ascii=False)

    def sum_meal(self, items: list | str) -> str:
        if isinstance(items, str):
            items = json.loads(items)
        results = [self._nutrition(i.get("product", ""), i.get("grams"), i.get("portions"))
                   for i in items]
        parts = [p for p in results if "not_found" not in p]
        missing = [p for p in results if "not_found" in p]
        total = {
            "kcal": sum(p["kcal"] for p in parts),
            "protein_g": round(sum(p["protein_g"] for p in parts), 1),
            "fat_g": round(sum(p["fat_g"] for p in parts), 1),
            "carbs_g": round(sum(p["carbs_g"] for p in parts), 1),
        }
        out = {"items": parts}
        if estimated := [p["name"] for p in parts if p.get("estimated")]:
            out["estimated_items"] = estimated
        if missing:
            names = [m["not_found"] for m in missing]
            out["missing"] = names
            out["total_incomplete"] = total
            out["status"] = (f"Suma jest NIEPEŁNA: liczy tylko produkty z bazy. "
                             f"Brak danych dla: {', '.join(names)}.")
        else:
            out["total"] = total
        return json.dumps(out, ensure_ascii=False)

    def top_products(self, nutrient: str, category: str | None = None,
                     n: int | None = 5, lowest: bool = False) -> str:
        """Filtrowanie i sortowanie po CSV — na pytania typu 'który ma najwięcej',
        na które wyszukiwanie semantyczne nie odpowie."""
        column, label, unit = {
            "kcal": ("kcal_100g", "energia", "kcal"),
            "protein": ("protein_100g", "białko", "g"),
            "fat": ("fat_100g", "tłuszcz", "g"),
            "carbs": ("carbs_100g", "węglowodany", "g"),
        }.get(str(nutrient).lower(), (None, None, None))
        if column is None:
            return "Nieznany składnik. Dozwolone: kcal, protein, fat, carbs."
        df = self.df.reset_index()
        if category:
            df = df[df["category"].map(_normalize) == _normalize(category).strip()]
            if df.empty:
                cats = ", ".join(sorted(self.df["category"].unique()))
                return f"Brak kategorii '{category}'. Dostępne kategorie: {cats}."
        df = df.sort_values(column, ascending=bool(lowest)).head(max(1, min(int(n or 5), 10)))
        return "\n".join(f"[{r.product_id}] {r.name} ({r.category}): {label} "
                         f"{getattr(r, column)} {unit} na 100 g" for r in df.itertuples())

    def execute(self, name: str, arguments: dict) -> str:
        if name == "search_products":
            return self.search_products(arguments.get("query", ""), arguments.get("k"))
        if name == "calculate_nutrition":
            return self.calculate_nutrition(arguments["product"], arguments.get("grams"),
                                            arguments.get("portions"))
        if name == "top_products":
            return self.top_products(arguments.get("nutrient", ""), arguments.get("category"),
                                     arguments.get("n"), arguments.get("lowest", False))
        if name == "sum_meal":
            return self.sum_meal(arguments["items"])
        return f"Nieznane narzędzie: {name}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Wyszukuje produkty w bazie wartości odżywczych. "
                           "Użyj, gdy pytanie dotyczy informacji o produktach "
                           "(np. który ma najwięcej białka, czym zastąpić produkt).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Fraza do wyszukania"},
                    "k": {"type": "integer", "description": "Liczba wyników (1–8)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_nutrition",
            "description": "Liczy kalorie i makroskładniki dla JEDNEGO produktu "
                           "w podanej gramaturze. Bez gramatury liczy typową porcję.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string", "description": "Nazwa produktu lub jego ID, np. P001"},
                    "grams": {"type": "number", "description": "Waga w gramach lub ml, jeśli użytkownik ją podał"},
                    "portions": {"type": "number", "description": "Liczba sztuk/kromek/kawałków/plastrów, jeśli użytkownik podał liczbę zamiast wagi"},
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sum_meal",
            "description": "Sumuje kalorie i makroskładniki całego posiłku "
                           "złożonego z KILKU produktów.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "Lista składników posiłku",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product": {"type": "string", "description": "Nazwa lub ID produktu"},
                                "grams": {"type": "number", "description": "Waga w gramach lub ml, jeśli podana"},
                                "portions": {"type": "number", "description": "Liczba sztuk/kromek/kawałków, jeśli podana zamiast wagi"},
                            },
                            "required": ["product"],
                        },
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_products",
            "description": "Ranking produktów z bazy według składnika (np. który ma najwięcej "
                           "białka, najmniej kalorii), opcjonalnie w jednej kategorii.",
            "parameters": {
                "type": "object",
                "properties": {
                    "nutrient": {"type": "string", "enum": ["kcal", "protein", "fat", "carbs"]},
                    "category": {"type": "string", "description": "Opcjonalnie: nabiał, pieczywo, zboża, mięso, ryby, warzywa, owoce, tłuszcze, przekąski, napoje, dania"},
                    "n": {"type": "integer", "description": "Ile produktów zwrócić (domyślnie 5)"},
                    "lowest": {"type": "boolean", "description": "true = od najmniejszej wartości"},
                },
                "required": ["nutrient"],
            },
        },
    },
]

AGENT_SYSTEM = (
    "Jesteś asystentem kalorii. Odpowiadasz po polsku, krótko i konkretnie, "
    "bez form zależnych od płci użytkownika. "
    "Masz narzędzia: calculate_nutrition (jeden produkt), sum_meal (kilka produktów "
    "w jednym posiłku), top_products (rankingi: najwięcej/najmniej białka, kalorii itd.) "
    "i search_products (inne pytania o produkty w bazie). "
    "Nazwy produktów przekazuj do narzędzi tak, jak napisał je użytkownik. "
    "Gdy użytkownik podaje liczbę sztuk, kromek, kawałków lub plastrów, użyj 'portions'; "
    "gdy podaje gramy lub ml, użyj 'grams'; gdy nie podaje ilości, pomiń oba pola. "
    "Nigdy nie wymyślaj gramatury. "
    "Wszystkie liczby bierz WYŁĄCZNIE z wyników narzędzi. Nie podawaj żadnych "
    "wartości ani szacunków z własnej wiedzy. "
    "KAŻDE pytanie o kalorie lub składniki wymaga nowego wywołania narzędzia, "
    "także krótkie pytanie uzupełniające w trwającej rozmowie (np. 'a banan?'). "
    "Wcześniejsze odpowiedzi z rozmowy nie są źródłem danych. "
    "Narzędzia same sprawdzają najpierw bazę, a gdy produktu w niej nie ma, zwracają "
    "szacunek z wiedzy modelu z polem 'estimated': true. Przy takim produkcie napisz "
    "wprost, że nie ma go w bazie i podajesz SZACUNEK z ogólnej wiedzy, i nie podawaj "
    "dla niego ID. Gdy wynik ma 'estimated_items', zaznacz, które pozycje posiłku są "
    "szacunkiem. Przy szacunku zaproponuj dopisanie produktu w zakładce 'Baza produktów'. "
    "Jeśli narzędzie zwróci 'not_found', powiedz, że tego produktu nie ma w bazie "
    "i nie podasz jego kalorii. Jeśli zwróci 'missing', podaj sumę z 'total_incomplete' "
    "i wyraźnie zaznacz, że jest niepełna, bo brakuje danych dla wymienionych produktów. "
    "Gdy w wyniku jest 'note' o przyjętej porcji, wspomnij o tym. "
    "Na końcu podaj ID produktów z bazy w nawiasach kwadratowych."
)


NUDGE = (
    "Nie wywołano narzędzia, więc ta odpowiedź nie może zostać użyta. "
    "Odpowiedz na pytanie: \"{question}\", wywołując odpowiednie narzędzie "
    "(calculate_nutrition, sum_meal, top_products lub search_products). "
    "Jeśli pytanie odnosi się do wcześniejszej rozmowy, ustal z niej, o jaki "
    "produkt chodzi. Jeśli pytanie nie dotyczy jedzenia, odpowiedz krótko bez liczb."
)
NO_TOOL_FALLBACK = (
    "Nie sprawdziłem tego w bazie, więc nie podam liczb. Zapytaj o konkretny "
    "produkt lub posiłek, np. „Ile kalorii ma serek wiejski?”."
)


CONDENSE_SYSTEM = (
    "Przepisz OSTATNIE pytanie użytkownika tak, żeby było zrozumiałe bez wcześniejszej "
    "rozmowy: uzupełnij brakujący produkt, ilość lub temat na podstawie rozmowy. "
    "Jeśli pytanie jest już samodzielne albo nie dotyczy jedzenia, zwróć je bez zmian. "
    "Zwróć TYLKO przepisane pytanie, bez odpowiedzi i bez liczb, których nie było w rozmowie.\n"
    "Przykłady (po rozmowie o jajku):\n"
    "'A banan?' -> 'Ile kalorii ma banan?'\n"
    "'a 200 g?' -> 'Ile kalorii ma 200 g jajka?'\n"
    "'Dzięki!' -> 'Dzięki!'\n"
    "'Cześć' -> 'Cześć'"
)


def condense_question(history: list[dict], question: str, model: str = CHAT_MODEL) -> str:
    """Technika 'condense question' z RAG: pytanie uzupełniające -> samodzielne."""
    convo = "\n".join(f"{'Użytkownik' if m['role'] == 'user' else 'Asystent'}: {m['content']}"
                      for m in history[-6:])
    reply = chat([
        {"role": "system", "content": CONDENSE_SYSTEM},
        {"role": "user", "content": f"ROZMOWA:\n{convo}\n\nOSTATNIE PYTANIE: {question}"},
    ], model=model).get("content", "").strip().strip('"„”')
    return reply if 0 < len(reply) < 300 else question


@dataclass
class AgentResult:
    answer: str
    steps: list[dict] = field(default_factory=list)  # {"tool", "arguments", "result"}
    seconds: float = 0.0

    @property
    def estimated(self) -> list[str]:
        """Produkty, dla których narzędzia użyły szacunku modelu zamiast bazy.
        Liczone z wyników narzędzi, a nie z tekstu odpowiedzi — więc aplikacja
        może to oznaczyć niezależnie od tego, czy model o tym wspomniał."""
        names: list[str] = []
        for step in self.steps:
            try:
                data = json.loads(step["result"])
            except (json.JSONDecodeError, TypeError):
                continue
            items = data.get("items", [data]) if isinstance(data, dict) else []
            names += [i["name"] for i in items if isinstance(i, dict) and i.get("estimated")]
        return list(dict.fromkeys(names))


def run_agent(tools: NutritionTools, question: str, history: list[dict] | None = None,
              model: str = CHAT_MODEL, max_steps: int = 5,
              on_step: Callable[[dict], None] | None = None) -> AgentResult:
    """Pętla agenta: model decyduje o narzędziach, Python je wykonuje,
    wynik wraca do modelu — tak jak w CampusGuide."""
    start = time.perf_counter()
    tools.model = model  # szacunki spoza bazy liczy ten sam model co czat
    steps: list[dict] = []

    # Pytanie uzupełniające ("A banan?") przepisujemy na samodzielne i dajemy
    # agentowi BEZ historii. Z historią model naśladował poprzednie odpowiedzi
    # zamiast wołać narzędzia (zmyślał liczby i ID), nawet po ponagleniu.
    if history:
        standalone = condense_question(history, question, model=model)
        if standalone != question:
            step = {"tool": "rewrite_question", "arguments": {"question": question},
                    "result": standalone}
            steps.append(step)
            if on_step:
                on_step(step)
        question = standalone

    messages = [{"role": "system", "content": AGENT_SYSTEM},
                {"role": "user", "content": question}]
    nudged = False

    for _ in range(max_steps):
        message = chat(messages, model=model, tools=TOOLS)
        calls = message.get("tool_calls") or []
        if not calls:
            answer = message.get("content", "")
            # Zabezpieczenie: Ollama nie umie wymusić wywołania narzędzia, a przy
            # pytaniach uzupełniających ("a serek wiejski?") model naśladował
            # poprzednie odpowiedzi z historii i zmyślał liczby oraz ID.
            # Jeśli w tej turze nie było żadnego narzędzia, odrzucamy odpowiedź
            # i raz prosimy wprost o użycie narzędzia.
            used_tools = [s for s in steps if s["tool"] != "rewrite_question"]
            if not used_tools and not nudged:
                nudged = True
                messages.append({"role": "user", "content": NUDGE.format(question=question)})
                continue
            if not used_tools and re.search(r"\d", answer):
                answer = NO_TOOL_FALLBACK
            return AgentResult(answer, steps, time.perf_counter() - start)
        messages.append(message)

        for call in calls:
            fn = call.get("function", {})
            name, args = fn.get("name", ""), fn.get("arguments", {}) or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            try:
                result = tools.execute(name, args)
            except Exception as exc:  # błąd narzędzia wraca do modelu jako tekst
                result = f"Błąd narzędzia: {type(exc).__name__}: {exc}"
            step = {"tool": name, "arguments": args, "result": result}
            steps.append(step)
            if on_step:
                on_step(step)
            messages.append({"role": "tool", "tool_name": name, "content": result})

    return AgentResult("Osiągnięto limit kroków agenta. Spróbuj zadać prostsze pytanie.",
                       steps, time.perf_counter() - start)
