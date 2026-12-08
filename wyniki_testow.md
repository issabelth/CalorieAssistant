# Wyniki testów — 2026-12-08 19:00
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
- Czas: 1.6 s

200 gram piersi z kurczaka zawiera 196 kcal. [P017]

### Ile kalorii ma jajko?
- Narzędzia: `calculate_nutrition({'product': 'jajko', 'portions': 1})`
- Czas: 1.5 s

Jajko kurze ma 80 kcal w jednej sztuce (56 g). [P008]

### Zjadłam owsiankę: 50 g płatków, 250 ml mleka i banana. Ile to kalorii?
- Narzędzia: `sum_meal({'items': [{'grams': 50, 'product': 'płatki owsiane'}, {'grams': 250, 'product': 'mleko'}, {'product': 'banana'}]})`
- Czas: 2.1 s

Twoje posiłki zawierały 417 kalorii.

### Na śniadanie: 2 kromki chleba żytniego, masło, 2 plastry szynki i pomidor. Podsumuj makro.
- Narzędzia: `sum_meal({'items': [{'portions': 2, 'product': 'chleb zytni'}, {'product': 'masło'}, {'portions': 2, 'product': 'szynka'}, {'portions': 1, 'product': 'pomidor'}]})`
- Czas: 4.4 s

Twoje śniadanie zawiera następujące makroskładniki:
- Kalorie: 282 kcal
- Białka: 10.8 g
- Tłuszcze: 10.3 g
- Węglowodany: 35.3 g

ID produktów: [P009, P031, P018, P022]

### Który produkt z nabiału ma najwięcej białka?
- Narzędzia: `top_products({'category': 'nabiał', 'nutrient': 'protein', 'n': 1})`
- Czas: 2.3 s

Produkt z nabiału, który ma najwięcej białka, to ser żółty gouda. W 100 gramach tego seru znajduje się 25 gramów białka. [P007]

### Ile kalorii ma kebab?
- Narzędzia: `calculate_nutrition({'product': 'kebab'})`
- Czas: 1.5 s

Produkt kebab nie ma w bazie, więc nie mogę podać jego kalorii. Możesz dodać ten produkt w zakładce "Baza produktów".

### Zjadłam pizzę (2 kawałki) i wypiłam colę. Ile kalorii?
- Narzędzia: `sum_meal({'items': [{'portions': 2, 'product': 'pizza'}, {'product': 'cola'}]})`
- Czas: 3.0 s

Suma jest NIEPEŁNA: liczy tylko produkty z bazy. Brak danych dla: cola.

Kalorie z pizzy: 550 kcal.

Wpisz więcej informacji o colie lub dodaj ją do bazy produktów, aby uzyskać dokładną liczbę kalorii. [P040]

## 4. Pytania uzupełniające
Historia: „Ile kalorii ma jajko?” → odpowiedź o jajku.

### a ile kcal ma serek wiejski?
- Narzędzia: `calculate_nutrition({'portions': 1, 'product': 'serek wiejski'})`

Serek wiejski ma 194 kcal w 200 gramach (lub w jednym opakowaniu). [P005]

### A banan?
- Narzędzia: `calculate_nutrition({'product': 'banan', 'portions': 1})`

Banany mają 107 kcal w jednym średnim bez skórki (120 g). [P027]

### A kebab?
- Narzędzia: `search_products({'query': 'kebab'})`

Kebab nie jest w liście wyników. Możesz dodać kebab do bazy produktów, lub podaj jego skład i ilość, aby obliczyć kalorie.
