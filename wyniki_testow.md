# Wyniki testów — 2026-12-08 19:08
Model czatu: `qwen2.5:7b`, embeddingi: `bge-m3`, produktów w bazie: 40

## 1. Retriever (parafrazy)
**Hit@1 = 0.90** · **Hit@3 = 1.00** · **Hit@5 = 1.00**

| pytanie                               | oczekiwany   | top3             | hit@1   | hit@3   | hit@5   |   dystans_top1 |
|:--------------------------------------|:-------------|:-----------------|:--------|:--------|:--------|---------------:|
| ten gęsty kremowy jogurt do śniadania | P001         | P001, P002, P016 | True    | True    | True    |         0.3365 |
| islandzki serek z dużą ilością białka | P003         | P003, P005, P004 | True    | True    | True    |         0.2882 |
| ser w kostce do pierogów i na kanapki | P004         | P004, P007, P005 | True    | True    | True    |         0.3567 |
| ziarnisty serek w kubeczku            | P005         | P005, P003, P004 | True    | True    | True    |         0.3668 |
| ciemne pieczywo na zakwasie           | P009         | P009, P010, P026 | True    | True    | True    |         0.4515 |
| placek do wrapa                       | P011         | P011, P018, P026 | True    | True    | True    |         0.4962 |
| chrupiące płatki z miodem do jogurtu  | P016         | P016, P002, P001 | True    | True    | True    |         0.371  |
| chude mięso z drobiu na obiad         | P017         | P018, P017, P039 | False   | True    | True    |         0.4613 |
| tłusta ryba z kwasami omega-3         | P020         | P020, P026, P032 | True    | True    | True    |         0.3822 |
| ryba z puszki do sałatki              | P021         | P021, P020, P032 | True    | True    | True    |         0.365  |
| zielone warzywo gotowane na parze     | P025         | P025, P024, P023 | True    | True    | True    |         0.4257 |
| owoc z którego robi się guacamole     | P026         | P026, P028, P030 | True    | True    | True    |         0.417  |
| leśne owoce do owsianki               | P029         | P012, P029, P026 | False   | True    | True    |         0.4678 |
| coś do smarowania chleba z mleka      | P031         | P031, P006, P037 | True    | True    | True    |         0.489  |
| pasta z orzeszków ziemnych            | P033         | P033, P016, P024 | True    | True    | True    |         0.4281 |
| słodycz z dużą zawartością kakao      | P035         | P035, P016, P037 | True    | True    | True    |         0.3464 |
| przekąska na siłownię z białkiem      | P036         | P036, P012, P013 | True    | True    | True    |         0.3792 |
| kawa z mlekiem z kawiarni             | P037         | P037, P006, P005 | True    | True    | True    |         0.3112 |
| pierogi z ziemniakami i serem         | P039         | P039, P017, P024 | True    | True    | True    |         0.417  |
| włoskie danie z mozzarellą            | P040         | P040, P014, P016 | True    | True    | True    |         0.5256 |

## 2. Rozpoznawanie produktu w narzędziu
Poprawnych: **33/33**

| zapytanie         | oczekiwane   | wynik   | ok   |
|:------------------|:-------------|:--------|:-----|
| pierś z kurczaka  | P017         | P017    | True |
| płatki owsiane    | P012         | P012    | True |
| mleko             | P006         | P006    | True |
| banan             | P027         | P027    | True |
| jajko             | P008         | P008    | True |
| chleb             | P009         | P009    | True |
| twarożek          | P004         | P004    | True |
| jajecznica        | P008         | P008    | True |
| pizza             | P040         | P040    | True |
| ryż               | P013         | P013    | True |
| oliwa             | P032         | P032    | True |
| batonik białkowy  | P036         | P036    | True |
| piersi kurczaka   | P017         | P017    | True |
| płatków owsianych | P012         | P012    | True |
| ser żółty         | P007         | P007    | True |
| chleb zytni       | P009         | P009    | True |
| piza              | P040         | P040    | True |
| maslo             | P031         | P031    | True |
| kebab             | BRAK         | BRAK    | True |
| sushi             | BRAK         | BRAK    | True |
| hamburger         | BRAK         | BRAK    | True |
| piwo              | BRAK         | BRAK    | True |
| cola              | BRAK         | BRAK    | True |
| frytki            | BRAK         | BRAK    | True |
| schabowy          | BRAK         | BRAK    | True |
| rosół             | BRAK         | BRAK    | True |
| ser feta          | BRAK         | BRAK    | True |
| kiełbasa          | BRAK         | BRAK    | True |
| pączek            | BRAK         | BRAK    | True |
| lody              | BRAK         | BRAK    | True |
| wino              | BRAK         | BRAK    | True |
| orzechy włoskie   | BRAK         | BRAK    | True |
| gruszka           | BRAK         | BRAK    | True |

## 3. Agent
### Ile kalorii ma 200 g piersi z kurczaka?
- Narzędzia: `calculate_nutrition({'product': 'piersi z kurczaka', 'grams': 200})`
- Szacunki modelu: —
- Czas: 1.4 s

200 gram piersi z kurczaka zawiera około 196 kalorii. ID produktu to P017.

### Ile kalorii ma jajko?
- Narzędzia: `calculate_nutrition({'product': 'jajko', 'portions': 1})`
- Szacunki modelu: —
- Czas: 1.4 s

Jajko kurze ma 80 kcal w jednej sztuce (56 gramów). ID produktu to P008.

### Zjadłam owsiankę: 50 g płatków, 250 ml mleka i banana. Ile to kalorii?
- Narzędzia: `sum_meal({'items': [{'grams': 50, 'product': 'płatki owsiane'}, {'grams': 250, 'product': 'mleko'}, {'product': 'banan'}]})`
- Szacunki modelu: —
- Czas: 3.2 s

Twoje posiłki zawierały około 417 kalorii. Zawartość makroskładników to:
- Białko: 16.3 g
- Tłuszcze: 8.9 g
- Węglowodany: 69.3 g

ID produktów z bazy: [P012, P006, P027].

### Na śniadanie: 2 kromki chleba żytniego, masło, 2 plastry szynki i pomidor. Podsumuj makro.
- Narzędzia: `sum_meal({'items': [{'portions': 2, 'product': 'chleb zytny'}, {'product': 'masło'}, {'portions': 2, 'product': 'szynka'}, {'portions': 2, 'product': 'pomidor'}]})`
- Szacunki modelu: —
- Czas: 7.1 s

Posiłek zawiera następujące składniki:

- Chleb żytni: 70 g, 154 kcal, 4.2 g białka, 1.0 g tłuszczy, 30.1 g węglowodanów
- Masło: 10 g, 74 kcal, 0.1 g białka, 8.2 g tłuszczy, 0.1 g węglowodanów
- Szynka: 30 g, 32 kcal, 5.4 g białka, 0.9 g tłuszczy, 0.4 g węglowodanów
- Pomidor: 240 g, 43 kcal, 2.2 g białka, 0.5 g tłuszczy, 9.4 g węglowodanów

Suma makroskładników:
- Kalorie: 303 kcal
- Białka: 11.9 g
- Tłuszcze: 10.6 g
- Węglowodany: 40.0 g

ID produktów: [P009, P031, P018, P022]

### Który produkt z nabiału ma najwięcej białka?
- Narzędzia: `top_products({'category': 'nabiał', 'nutrient': 'protein', 'n': 1})`
- Szacunki modelu: —
- Czas: 1.8 s

Produkt z nabiału, który ma najwięcej białka, to ser żółty gouda. W 100 gramach tego seru znajduje się 25.0 gram białka. ID produktu to P007.

### Ile kalorii ma serek wiejski?
- Narzędzia: `calculate_nutrition({'product': 'serek wiejski', 'grams': None, 'portions': None})`
- Szacunki modelu: —
- Czas: 1.6 s

Serek wiejski zawiera około 194 kalorii w 200 gramach. ID produktu to P005. [P005]

### Ile kalorii ma kebab?
- Narzędzia: `calculate_nutrition({'product': 'kebab', 'portions': 1})`
- Szacunki modelu: Kebab z mięsem
- Czas: 4.1 s

Kebab z mięsem zawiera około 375 kalorii w porcji 150 gramowej. ID produktu: [nie ma go w bazie]. Dodaj go do bazy w zakładce 'Baza produktów'.

### Zjadłam pizzę (2 kawałki) i wypiłam colę. Ile kalorii?
- Narzędzia: `sum_meal({'items': [{'portions': 2, 'product': 'pizza'}, {'product': 'cola'}]})`
- Szacunki modelu: Cola
- Czas: 4.0 s

Twoje posiłki zawierały około 655 kalorii. Pizza margherita (2 × 1 kawałek z 8, 110 g) dodała 550 kalorii, a cola (1 butelka 250 g) około 105 kalorii. ID produktu pizzy to P040. Cola nie ma w bazie, więc szacunek jest podany z ogólnej wiedzy.

### Ile kalorii ma długopis?
- Narzędzia: `search_products({'query': 'długopis'})`
- Szacunki modelu: —
- Czas: 3.2 s

Z podanych produktów nie ma długopisu w bazie. Najbliższe odpowiedniki to: szynka drobiowa (P018), mięso mielone wieprzowe (P019), ser żółty gouda (P007) i tortilla pszenna (P011). Nie ma informacji na temat kalorii długopisu.

## 4. Pytania uzupełniające
Historia: „Ile kalorii ma jajko?” → odpowiedź o jajku.

### a ile kcal ma serek wiejski?
- Narzędzia: `rewrite_question({'question': 'a ile kcal ma serek wiejski?'})`; `calculate_nutrition({'product': 'serek wiejski', 'grams': None, 'portions': None})`

Serek wiejski zawiera około 194 kalorii w 200 gramach. [P005]

### A banan?
- Narzędzia: `rewrite_question({'question': 'A banan?'})`; `calculate_nutrition({'product': 'banan'})`

Banany mają około 107 kcal w 120 gramowej porcji, czyli średnim bananem bez skórki. ID produktu to P027.

### A kebab?
- Narzędzia: `rewrite_question({'question': 'A kebab?'})`; `calculate_nutrition({'product': 'kebab'})`

Kebab z mięsem ma około 375 kalorii w typowej porcji 150g.

### Dzięki!
- Narzędzia: **brak**

Nie ma tu pytania dotyczącego jedzenia, więc odpowiedz jest prosta:

Dziękuję! Jeśli masz jakieś pytania dotyczące wartości odżywczych produktów, sumowania posiłków lub znajdowania produktów, chętnie pomogę.
