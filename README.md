# Asystent kalorii — RAG + agent z narzędziami

Etap II laboratorium PSA (modyfikacja CampusGuide). Lokalny asystent, który liczy
kalorie i makroskładniki na podstawie własnej bazy często jedzonych produktów.
Działa w całości na komputerze: Ollama + ChromaDB + Streamlit.

## Uruchomienie

Wymagania: [Ollama](https://ollama.com) z modelami `qwen2.5:7b` i `bge-m3`.

```powershell
ollama pull qwen2.5:7b
ollama pull bge-m3
```

Pierwsza instalacja (Python 3.13 — na 3.15 brakuje jeszcze gotowych paczek
`onnxruntime`, a Windows Smart App Control blokuje nowe pliki DLL numpy):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Visual Studio:** otwórz `CalorieAssistant.sln` i naciśnij F5. Plikiem startowym
jest `run_app.py`, a interpreterem środowisko `.venv`, więc działają punkty
przerwania w `core.py` i `app_pages/`.

Start aplikacji bez Visual Studio: dwuklik `start.bat` albo

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Za pierwszym razem baza wektorowa buduje się ok. 20 s, potem jest czytana z dysku
(`chroma_db/`) i przeliczana tylko po zmianie CSV.

**Na telefonie:** po starcie Streamlit wypisuje „Network URL” (np. `http://192.168.x.x:8501`).
Otwórz go w przeglądarce telefonu w tej samej sieci Wi-Fi. Windows może zapytać
o dostęp przez zaporę — zezwól tylko dla sieci prywatnej.

## Testy

```powershell
.venv\Scripts\python.exe evaluate.py            # pełny zestaw, ok. 1 min
.venv\Scripts\python.exe evaluate.py --no-agent # tylko retriever, kilka sekund
```

Wyniki zapisują się w `wyniki_testow.md`: Hit@1/3/5 dla 20 parafraz, test
rozpoznawania produktów (w bazie / spoza bazy) i odpowiedzi agenta.

## Struktura

| Plik | Rola |
|---|---|
| `data/produkty.csv` | Baza wiedzy: 40 produktów, wartości na 100 g, typowa porcja |
| `core.py` | Embeddingi, Chroma, retriever, RAG, narzędzia i pętla agenta |
| `streamlit_app.py` | Wejście aplikacji: sprawdzenie Ollamy, wybór modelu, nawigacja |
| `run_app.py` | Start przez F5 w Visual Studio (`streamlit run` jako zwykły skrypt) |
| `CalorieAssistant.sln`, `.pyproj` | Solucja i projekt Pythona dla Visual Studio |
| `app_pages/czat.py` | Czat z trzema trybami: Agent / RAG / Bez RAG |
| `app_pages/produkty.py` | Edycja bazy produktów w tabeli |
| `evaluate.py` | Testy (odpowiednik sekcji 10–11 notebooka) |

## Co zmieniono względem CampusGuide

**Dane.** Zamiast informacji o kampusie — produkty spożywcze z liczbowymi wartościami
odżywczymi (kcal, białko, tłuszcz, węglowodany na 100 g) i typową porcją
(„1 średni”, „kromka”). Kolumna `keywords` zawiera potoczne nazwy i skojarzenia,
co pomaga w wyszukiwaniu po parafrazie.

**Embeddingi.** `bge-m3` przez Ollamę zamiast `multilingual-e5-small` — wszystko idzie
przez jeden serwer, bez PyTorcha. bge-m3 nie potrzebuje prefiksów `query:`/`passage:`.
Baza Chroma jest trwała (`PersistentClient`) i przelicza się tylko po zmianie CSV
(odcisk pliku w metadanych kolekcji).

**Narzędzia agenta** (zamiast `calculate_cost`):

| Narzędzie | Do czego |
|---|---|
| `calculate_nutrition(product, grams \| portions)` | Kalorie i makro jednego produktu |
| `sum_meal(items)` | Suma dla całego posiłku z kilku produktów |
| `top_products(nutrient, category)` | Rankingi: „który nabiał ma najwięcej białka” |
| `search_products(query, k)` | Ogólne pytania o bazę (wyszukiwanie semantyczne) |

Kluczowa decyzja: **liczby zawsze liczy Python**, a model przekazuje tylko
nazwę produktu i ilość. Model nie przepisuje więc wartości z kontekstu, co
w zwykłym RAG bywa źródłem błędów.

**Kolejność źródeł w trybie Agent** (np. „a ile kcal ma serek wiejski?”):

1. *Doprecyzowanie pytania* — jeśli to pytanie uzupełniające w rozmowie, model
   przepisuje je na samodzielne („A banan?” → „Ile kalorii ma banan?”).
2. *Baza (RAG)* — narzędzie szuka produktu w Chroma (embeddingi bge-m3) i sprawdza
   dopasowanie słowne; trafienie daje wartości z CSV i ID produktu.
3. *Wiedza modelu* — gdy produktu nie ma w bazie, narzędzie prosi model o typowe
   wartości na 100 g (odpowiedź wymuszona schematem JSON, sprawdzana pod kątem sensu).
   Wynik ma znacznik `estimated`, a aplikacja pokazuje pod odpowiedzią ostrzeżenie
   „Szacunek z wiedzy modelu, brak w bazie”. Przełącznik „Szacuj produkty spoza bazy”
   w panelu bocznym wyłącza ten krok (wtedy agent odpowiada, że produktu nie ma).

**Rozpoznawanie produktu (hybrydowe).** Sama odległość wektorowa nie odróżniała
produktów spoza bazy: dla bge-m3 „cola” (brak w bazie) miała dystans 0.53, a „chleb”
(jest w bazie) 0.53. Dlatego produkt jest przyjmowany, gdy słowa zapytania pasują
do nazwy/słów kluczowych kandydata (4-literowe początki słów, bez polskich znaków,
tolerancja literówek), albo gdy dystans < 0.42. W przeciwnym razie narzędzie
zwraca `not_found`, a agent mówi, że produktu nie ma w bazie.

## Obserwacje z testowania (materiał do prezentacji)

- **Retriever na parafrazach:** Hit@1 = 0.90, Hit@3 = Hit@5 = 1.00. Dwa pudła
  na pierwszym miejscu: „chude mięso z drobiu” → szynka drobiowa zamiast piersi
  (obie pasują), „leśne owoce do owsianki” → płatki owsiane (słowo „owsianka” przeważyło).
  Zwiększenie k z 1 do 3 naprawia oba przypadki; dalsze zwiększanie nic nie daje,
  a dokłada modelowi niepotrzebnego kontekstu.
- **Krótkie zapytania są trudne:** jednowyrazowe nazwy („mleko”, „jajko”) mają dystanse
  0.45–0.55, bo dokumenty są długie. Produkty spoza bazy wypadają w tym samym
  przedziale — stąd potrzeba dopasowania słownego.
- **Model zgadywał gramaturę:** przy „2 kromkach” podawał np. 50 g. Po dodaniu
  parametru `portions` (liczba sztuk × typowa porcja z CSV) wyniki są powtarzalne.
- **Rankingi wymagają filtrowania, nie RAG:** na „który nabiał ma najwięcej białka”
  wyszukiwanie semantyczne zwracało latte. Pomogło dopiero narzędzie `top_products`
  sortujące CSV.
- **Halucynacje przy braku danych:** przy „kebabie” model, mimo informacji o braku
  w bazie, dopisywał „ok. 250 kcal” z własnej wiedzy albo proponował przypadkowe
  „zamienniki” (serek wiejski). Pomogło: brak listy najbliższych kandydatów w wyniku
  `not_found` + wyraźny zakaz szacunków w prompcie + temperatura 0.
- **Model źle czyta wyniki narzędzi, jeśli są niejednoznaczne:** gdy wynik rankingu
  nie miał jednostki, model napisał „25 kcal” zamiast „25 g białka”; gdy suma posiłku
  z colą (brak w bazie) była w polu `total`, model uznał, że „cola nie ma kalorii”.
  Pomogło dopisanie jednostek oraz zmiana pola na `total_incomplete` ze statusem
  „suma jest niepełna”. Wniosek: format wyniku narzędzia to też część promptu.
- **Pytania uzupełniające omijały narzędzia:** na „a ile kcal ma serek wiejski?”
  po rozmowie o jajku model odpowiadał bez narzędzia, naśladując poprzednią
  odpowiedź z historii — zmyślał liczby i ID („35 kcal [P012]”, a P012 to płatki
  owsiane). Reguła w prompcie nie pomogła (0/3), a Ollama nie umie wymusić wywołania
  narzędzia. Ponaglenie w kodzie pętli agenta pomogło tylko częściowo — po dodaniu
  szacunków modelu znów przestało działać. Skuteczne okazało się przepisanie pytania
  na samodzielne (technika *condense question*) i podanie go agentowi bez historii:
  15/15 pytań uzupełniających z narzędziem. Wniosek: historia rozmowy potrafi
  „nauczyć” mały model złego wzorca; twarde reguły lepiej egzekwować w kodzie niż
  w prompcie.
- **Szacunek z wiedzy modelu musi oznaczać kod, nie model:** model nie zawsze pisał,
  że wartość kebaba to szacunek. Dlatego aplikacja sama wykrywa znacznik `estimated`
  w wynikach narzędzi i dodaje pod odpowiedzią ostrzeżenie.
- **Model psuje nazwy** („Pierszeń z kurczaka”, „piza”, „chleb zytni”) — tolerancja
  literówek i usuwanie polskich znaków w dopasowaniu słownym to rozwiązuje.

## Pomysły na rozwój

- Dziennik posiłków: zapisywanie zjedzonych posiłków (np. SQLite) i narzędzie
  „ile zjadłam dzisiaj”.
- Dzienny cel kalorii i narzędzie „ile mi zostało”.
- Import produktów z etykiet (zdjęcie → model wizyjny, np. `gemma3:4b`).
- Porównanie modeli (`qwen2.5:7b` vs `gemma4:e4b` vs `bielik`) na `evaluate.py`.
