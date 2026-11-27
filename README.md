# CREDO Zoo

Aplikacja webowa w stylu Galaxy Zoo do ręcznej klasyfikacji detekcji CREDO, czyli wycinków z matryc CMOS smartfonów. Każde zdjęcie oznacza się jako ślad cząstki (dot / track / worm) albo artefakt.

Do czego służy:

- sprawdzanie, jak model radzi sobie z nowymi danymi (np. jaki jest rzeczywisty odsetek artefaktów w danych z nowej aplikacji),
- budowanie ręcznie oznaczonych zbiorów do ewaluacji i douczania sieci,
- przeglądanie i diagnozowanie problematycznych podzbiorów (bardzo słabe ślady, jasne tło, elementy interfejsu aplikacji na zdjęciu).

Obecna wersja to prototyp: jeden proces Pythona, dane czytane z dysku, decyzje zapisywane do pliku CSV. Działa na jednym komputerze albo w sieci lokalnej. Docelowo aplikacja ma działać na serwerze FUW z dostępem do danych CREDO; uwagi do tej przebudowy są w sekcji [Dalszy rozwój](#dalszy-rozwój).

## Wymagania i instalacja

Python 3.8+ (testowane na 3.10) oraz numpy i Pillow:

```
pip install -r requirements.txt
```

Interfejs to czysty HTML/CSS/JS bez zewnętrznych bibliotek i CDN-ów, więc aplikacja nie potrzebuje dostępu do internetu.

## Uruchomienie

Z katalogu repozytorium:

```
python app.py --dir ŚCIEŻKA/DO/OBRAZÓW
```

Przeglądarka otworzy się pod adresem http://127.0.0.1:8765, a serwer zatrzymuje się klawiszami `Ctrl+C`. Opcję `--dir` można podać kilka razy; każdy katalog staje się osobnym źródłem.

Bez opcji aplikacja szuka danych w `../data_unpacked/` i predykcji modelu w `../results/`, czyli obok swojego folderu. Tak wyglądało środowisko, w którym powstała. Inne położenie podaje się opcjami:

```
python app.py --data-root /dane/credo --results-dir /dane/predykcje
```

Przy pierwszym uruchomieniu aplikacja liczy statystyki jasności wszystkich obrazów (dla ~50 tys. zdjęć trwa to kilkanaście sekund) i zapisuje je w `data/cache/`. Kolejne starty korzystają z cache i przeliczają tylko nowe lub zmienione pliki.

| Opcja | Działanie |
|---|---|
| `--dir KATALOG` | katalog z obrazami jako osobne źródło (można powtarzać) |
| `--data-root KATALOG` | katalog z paczkami rozpoznawanymi automatycznie (domyślnie `../data_unpacked`) |
| `--only-dirs` | pomiń paczki z `--data-root`, pokaż tylko katalogi z `--dir` |
| `--results-dir KATALOG` | katalog z plikami `pred_*.csv` do trybu audytu (domyślnie `../results`) |
| `--annotations PLIK` | plik CSV z decyzjami (domyślnie `data/annotations.csv`) |
| `--cache-dir`, `--export-dir` | położenie cache statystyk i wyników eksportu |
| `--host`, `--port` | adres i port (domyślnie `127.0.0.1:8765`) |
| `--no-browser` | nie otwieraj przeglądarki po starcie |
| `--workers N` | liczba procesów do liczenia statystyk przy pierwszym starcie |
| `--verbose` | loguj każde żądanie HTTP |
| `--purge-annotator NAZWA` | usuń wszystkie decyzje danej osoby (z kopią `.bak-*`) i zakończ |

## Źródła danych

Źródło to zbiór plików graficznych (png, jpg, bmp, gif, tif, webp) skanowanych rekurencyjnie. Folder, w którym leży plik, służy jako filtr „Folder”. Pliki, których nie da się odczytać, są pomijane i zliczane osobno.

Oprócz katalogów z `--dir` aplikacja rozpoznaje w `--data-root` paczki, z którymi pracowaliśmy do tej pory:

| Katalog | Źródło | Uwagi |
|---|---|---|
| `team_19076_2026-03_2026-05_classes/` | `team_19076` | paczka z aplikacji credo_edu; foldery `class_*` to grupy z aplikacji |
| `classes_final_global/` | `global` | dane 2018–2026; rok i `final_class` z `final_assignments.csv` (`source_image;final_class;source_year;…`) |
| `Przygotowane_zbiory/hit-images/<klasa>/` | – | zbiór oznaczony; nie służy do oceniania, z niego pochodzą przykłady w oknie pomocy |

Obsługa nowego typu paczki (np. z innym plikiem metadanych) to nowy przypadek w `Catalog.build()` w `zoo_core.py`.

### Reżimy jasności i ramka UI

Jasność to luminancja liczona jak `PIL convert("L")`. Kanał alfa jest nakładany na czarne tło. Na tej podstawie każde zdjęcie dostaje reżim, po którym można filtrować:

| Reżim | Warunek |
|---|---|
| bardzo słabe | maksymalna jasność < 40 |
| jasne tło | średnia jasność > 50 |
| typowe | pozostałe |
| z ramką UI | co najmniej 20 pikseli w kolorze RGB(255,200,200), czyli ramki z interfejsu credo_edu |

Progi są stałymi na początku `zoo_core.py` (`FAINT_MAX`, `BRIGHT_MEAN`, `FRAME_RGB`, `FRAME_MIN_PX`).

### Predykcje modelu (tryb audytu)

Aplikacja wczytuje wszystkie pliki `pred_*.csv` z `--results-dir`, które mają kolumny:

- `relpath`: ścieżka obrazu względem `--data-root`,
- `pred_center_crop`: przewidziana klasa (`artefacts`, `dots`, `tracks`, `worms`),
- opcjonalnie `conf_center_crop`, `p_signal_center_crop`, `p_<klasa>_center_crop`, `pred_noframe`, `conf_noframe`.

Brak takich plików nie przeszkadza: tryb audytu jest wtedy po prostu niedostępny.

## Ocenianie

Wybierasz źródło i filtr (folder, reżim jasności, rok), wpisujesz swoją nazwę w polu „Klasyfikujący” i oceniasz kolejne zdjęcia myszą albo klawiaturą.

| Klawisz | Działanie |
|---|---|
| `1` `2` `3` `4` | Dot · Track · Worm · Artefakt (tryb 4-klasowy) |
| `5` / `Spacja` | niepewny / pomiń |
| `B` | przełącz tryb 4-klasowy ↔ binarny |
| `A` / `←`, `S` / `→` | tryb binarny: artefakt / prawdziwy ślad |
| `Q` `W` `E` `R` | podgląd: oryginał · auto-kontrast · skala log · negatyw (`V`: następny) |
| `H` | ukryj ramkę UI |
| `6` `7` `8` `9` | tagi: ramka UI · jasne tło · bardzo słaby · wielokrotny ślad |
| `Z` / `Ctrl+Z` | cofnij ostatnią decyzję |
| `P` | pokaż predykcję modelu (gdy włączony audyt) |
| `?` | pomoc z przykładami klas |

Tryby podglądu zmieniają tylko wyświetlanie, pliki źródłowe zostają nietknięte:

- auto-kontrast rozciąga zakres min–max do 0–255, pomijając piksele ramki i zachowując barwę,
- skala log (`log1p(x−min)/log1p(max−min)`) najmocniej wyciąga bardzo słabe ślady,
- negatyw to odwrócony auto-kontrast,
- ukrywanie ramki zastępuje jej piksele średnią z sąsiedztwa.

Predykcje modelu domyślnie nie są wysyłane do przeglądarki, żeby nie sugerować odpowiedzi. Po włączeniu audytu można je podejrzeć dla bieżącego zdjęcia, a decyzja dostaje wtedy znacznik `ai_revealed=1`.

Kolejność zdjęć jest losowa (deterministyczna dla danego seeda) albo alfabetyczna. Filtr wybiera podzbiór z tej samej kolejności, a zdjęcia już ocenione przez daną osobę są pomijane, więc po przerwie każdy wraca do pierwszego nieocenionego.

### Praca w zespole

- Nazwa w polu „Klasyfikujący” identyfikuje osobę. Postęp, cofanie i historia są liczone osobno dla każdej nazwy.
- Puste pole „Seed” oznacza, że seedem jest nazwa osoby: każdy dostaje inną kolejność i oceniacie głównie różne zdjęcia. Wspólny seed (np. `zespol`) daje wszystkim te same zdjęcia, co jest potrzebne do mierzenia zgodności i eksportu z konsensusem.
- Żeby kilka osób oceniało jednocześnie, uruchom serwer z `--host 0.0.0.0` i podaj innym adres `http://<IP komputera>:8765`. Wszystkie decyzje trafiają wtedy do jednego pliku. Serwer nie ma logowania, więc w tej wersji nadaje się tylko do zaufanej sieci.

### Statystyki

Panel boczny pokazuje liczbę ocen, rozkład klas i odsetek artefaktów z 95% przedziałem Wilsona, osobno dla siebie i dla całego zespołu, dla bieżącego filtra albo całego źródła. Odpowiedzi „niepewny” się nie liczą. Przy włączonym audycie pojawia się też porównanie z modelem na tych samych zdjęciach.

Odsetek opisuje całe źródło tylko przy kolejności losowej bez filtra. Dla orientacji: przy odsetku rzędu 10% około 140 losowych zdjęć daje przedział ± 5 punktów procentowych.

## Zapis decyzji

Każda decyzja jest od razu dopisywana do pliku CSV (domyślnie `data/annotations.csv`, UTF-8 z BOM, otwiera się w Excelu) i zapisywana na dysk, zanim pojawi się następne zdjęcie. Jeden wiersz to jedna decyzja jednej osoby o jednym zdjęciu:

- `annotation_id`, `timestamp`, `annotator`, `session`,
- `source`, `image_id`, `path`, `folder`, `year`: które zdjęcie; `path` jest względna do katalogu nadrzędnego aplikacji, a dla danych spoza niego absolutna,
- `label` (`dots|tracks|worms|artefacts|signal|uncertain`), `binary_label` (`signal|artefact|uncertain`), `task_mode`, `tags`,
- `view`, `hide_frame`, `ai_revealed`, `order`, `seed`: jak oglądano zdjęcie,
- `width`, `height`, `img_mode`, `gray_min`, `gray_median`, `gray_max`, `gray_mean`, `frame_px`, `regime`.

Jedna osoba ma co najwyżej jedną etykietę na zdjęcie: poprawka zastępuje poprzedni wiersz, a cofnięcie go usuwa. Plik jest wtedy przepisywany przez plik tymczasowy. Nie należy trzymać go otwartego w Excelu w trakcie oceniania, bo Excel blokuje zapis.

## Eksport zbioru

Przycisk „Eksportuj zbiór…” w aplikacji albo skrypt:

```
python export_dataset.py                          # 4 klasy, każdy głos
python export_dataset.py --layout binary          # artefact/ + signal/
python export_dataset.py --min-agree 2 --source team_19076
python export_dataset.py --unanimous --annotator ania --annotator bartek
python export_dataset.py --dry-run                # tylko podsumowanie
```

Wynik trafia do `exports/<data>_<układ>_K<k>[_źródło]/`: foldery klas (`artefacts/ dots/ tracks/ worms/` albo `artefact/ signal/`) z kopiami plików, `metadata.csv` z głosami i statystykami oraz `export_summary.json`.

Dla każdego zdjęcia liczy się ostatni głos każdej osoby. Wygrywa najczęstsza etykieta, jeśli ma co najmniej K głosów i nie remisuje z inną. „Niepewny” się nie liczy, a w układzie 4-klasowym nie liczy się też „sygnał” z trybu binarnego, bo nie ma podtypu.

## Testy

```
python test_app.py
```

Testy tworzą dane syntetyczne w katalogu tymczasowym i uruchamiają prawdziwy serwer na wolnym porcie. Sprawdzają źródła, filtry, kolejność, podgląd, zapis i cofanie, statystyki, eksport i wszystkie endpointy HTTP. Nie zmieniają pliku z decyzjami. Klasa `TestRealData` dodatkowo sprawdza paczki `team_19076` i `classes_final_global`, jeśli są dostępne w `../data_unpacked`; w przeciwnym razie jest pomijana.

W działającej aplikacji można też uruchomić autotest interfejsu: `http://127.0.0.1:8765/?selftest=1`. Symuluje on klawiaturę jako użytkownik `__ui_selftest__`, a na koniec cofa wszystkie swoje decyzje.

Parametry w adresie pozwalają podlinkować konkretny widok, np. `?source=team_19076&regime=frame&view=stretch&task=binary`.

## API

Interfejs komunikuje się z serwerem wyłącznie przez poniższe endpointy JSON (poza `/api/image`, który zwraca PNG).

| Metoda i ścieżka | Działanie |
|---|---|
| `GET /api/config` | źródła, foldery, lata, reżimy, etykiety, tagi |
| `GET /api/next` | kolejne nieocenione zdjęcia (`source`, `folder`, `regime`, `year`, `order`, `seed`, `annotator`, `count`, `exclude`) |
| `GET /api/info?id=` | metadane zdjęcia (bez predykcji) |
| `GET /api/image?id=&view=&hide_frame=` | podgląd PNG (`view`: `orig`, `stretch`, `log`, `neg`) |
| `GET /api/prediction?id=` | predykcja modelu (tryb audytu) |
| `GET /api/stats` | statystyki dla osoby i zespołu, opcjonalnie z porównaniem z modelem |
| `GET /api/recent?annotator=` | ostatnie decyzje danej osoby |
| `GET /api/examples` | przykłady klas ze zbioru oznaczonego |
| `GET /api/health` | stan serwera |
| `POST /api/annotate` | zapis decyzji |
| `POST /api/undo` | cofnięcie ostatniej decyzji osoby |
| `POST /api/export` | eksport zbioru |

## Pliki

| Plik | Zawartość |
|---|---|
| `app.py` | serwer HTTP, endpointy (`ZooApp`) i opcje uruchomienia |
| `zoo_core.py` | źródła danych (`Catalog`), statystyki jasności, podgląd, zapis decyzji (`AnnotationStore`), statystyki, eksport |
| `export_dataset.py` | eksport z linii poleceń |
| `static/` | interfejs: `index.html`, `style.css`, `app.js`, `selftest.js`, `favicon.svg` |
| `test_app.py` | testy |
| `data/` | decyzje i cache statystyk (tworzone automatycznie, poza repozytorium) |
| `exports/` | wyniki eksportu (poza repozytorium) |

## Dalszy rozwój

Kod jest podzielony tak, żeby przy przenoszeniu na serwer dało się wymieniać części niezależnie. Interfejs korzysta tylko z API opisanego wyżej, więc może zostać bez zmian, dopóki API zachowa ten sam format.

Rzeczy do zmiany przy wdrożeniu na serwerze FUW:

- **Dane.** `Catalog` skanuje katalogi przy starcie i trzyma indeks w pamięci. Przy danych z bazy lub API CREDO lepiej zastąpić go adapterem, który pobiera listę zdjęć i metadane z bazy, a statystyki jasności liczy raz, przy imporcie.
- **Zapis decyzji.** `AnnotationStore` zapisuje do jednego pliku CSV pod blokadą w obrębie jednego procesu. Przy wielu procesach lub wielu użytkownikach potrzebna jest baza danych (SQLite na początek, PostgreSQL docelowo) z tymi samymi polami i unikalnym kluczem (osoba, zdjęcie).
- **Użytkownicy.** Teraz nazwa klasyfikującego to wolny tekst. Na serwerze powinna pochodzić z logowania (np. konta uczelniane), a wtedy żądania zapisujące trzeba dodatkowo zabezpieczyć (tokeny CSRF). Obecnie serwer sprawdza tylko nagłówek `Origin`.
- **Serwer.** `http.server` z biblioteki standardowej wystarcza lokalnie. Na serwerze lepiej przenieść endpointy z `ZooApp` do frameworka (np. Flask lub FastAPI) i postawić go za reverse proxy z HTTPS.
- **Ścieżki w interfejsie.** Frontend odwołuje się do `/api/...` i `/static/...` od korzenia domeny. Jeśli aplikacja ma działać pod podścieżką (np. `/zoo/`), trzeba zmienić te adresy na względne albo przepisywać je w proxy.
- **Predykcje modelu.** Teraz są wczytywane z plików CSV wygenerowanych offline. Na serwerze lepiej trzymać je w bazie razem z wersją modelu, żeby dało się porównywać kolejne modele z ocenami ludzi.
