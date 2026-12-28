# Poufne wykrywanie przecięć (PSI) na potrzeby AML w sieciach blockchain

Kod i wyniki do pracy magisterskiej „Poufne wykrywanie przecięć w dochodzeniach blockchain
w celu zapewnienia zgodności z AML” (Marcin Chowaniec, Uniwersytet Bielsko-Bialski).

Prototyp sprawdza, czy kilka instytucji może wskazać adresy obecne na co najmniej *t* listach
obserwacyjnych bez ujawniania pozostałych i czy taki wynik pomaga wykrywać pranie pieniędzy.
To kod badawczy, a nie produkcyjny: połączenia nie są szyfrowane, a uczestnicy z założenia
przestrzegają protokołu (model półuczciwy).

## Zawartość

- **ECDH-PSI** dla dwóch stron w grupie ristretto255, także w wariancie ujawniającym tylko liczbę trafień,
- **symetryczne nadprogowe PSI** ze wskazaniem posiadaczy, oparte na schemacie Shamira,
- **architektura liderowa** jako punkt odniesienia (w stylu Shevchuka i in., 2026),
- **badanie detekcji**: wspólne identyfikatory („kotwice”) jako cechy lasu losowego.

Każda strona działa w osobnym procesie i łączy się przez TCP, a bajty są liczone na gniazdach.

## Szybki start

Potrzebny jest Python 3.12 lub nowszy i systemowa biblioteka `libsodium` ≥ 1.0.18
(Debian/Ubuntu: pakiet `libsodium23`).

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest tests          # testy, bez pobierania danych
cd src && python3 psi_threshold.py   # przykładowy przebieg protokołu
```

Wersje w `requirements.txt` to te, na których powstały wyniki. Detekcja zależy od wersji
`scikit-learn`: starsze niż 1.9 dają inne liczby.

## Odtwarzanie wyników pracy

Skrypty uruchamia się z katalogu `src/`. Wszystkie naraz uruchamia `sh uruchom_wszystko.sh`,
który zapisuje wyniki do nowego katalogu `wyniki_DATA_GODZINA`.

`experiment.py`, `elliptic_scenario.py` i `atak_wspolny_k.py` uruchamiane osobno nie nadpisują zapisanych
pomiarów, więc przed powtórzeniem trzeba wskazać inne katalogi, np. `export POC_WYNIKI=/tmp/wyniki POC_WYNIKI_ATAK=/tmp/atak`.

| W pracy | Polecenie | Plik w `wyniki/` | Dane |
|---|---|---|---|
| tab. 5 | `elliptic_scenario.py ../data/raw N T` | `elliptic_scenario.csv` | Elliptic |
| tab. 6, rys. 3 i 4 | `experiment.py`, potem `plots.py` | `psi_grid.csv`, `psi_grid_summary.csv` | brak |
| tab. 7 | `siec.py` (sześć maszyn) | `siec_ec2.csv`, `siec_ec2_podsumowanie.csv` | brak |
| tab. 8 | `atak_wspolny_k.py ../data/raw N T` | `../wyniki_atak_k/atak_wspolny_k.csv` | Elliptic |
| tab. 10 (Elliptic) | `elliptic_podzial.py` | `elliptic_podzial_podsumowanie.csv` | Elliptic z cechami |
| tab. 10 (syntetyczne), tab. 11, rys. 6 | `detection.py` | `detection_summary.csv` | brak |
| tab. 12 | `detection.py --checks` | `detection_checks_summary.csv` | brak |
| tab. 13 | `detection_warianty.py 30` | `detection_warianty_podsumowanie.csv` | brak |
| tab. 14 | `elliptic_kotwice.py`, `ellipticpp_kotwice.py` | `elliptic_kotwice_podsumowanie.csv`, `ellipticpp_kotwice_podsumowanie.csv` | Elliptic z cechami, Elliptic++ |
| p. 5.5.1, przy tej samej precyzji | `detection.py --matched` | `detection_matched_precision_summary.csv` | brak |
| p. 5.5.3, istotność zmian | `kotwice_niepewnosc.py` | `kotwice_niepewnosc.csv` | jak wyżej |
| tab. 15 | `amlworld_kotwice.py` | `amlworld_kotwice_podsumowanie.csv` | AMLworld |
| p. 5.5.4, kontrole | `amlworld_kotwice.py --kontrole` | `amlworld_kontrole.csv` | AMLworld |
| tab. 16 | `ekspozycja_tipping_off.py` | `ekspozycja_tipping_off.csv` | Elliptic |

W tab. 5 i 8 użyto par (*N*, *T*): (5, 2), (5, 3) i (8, 2). Czasy zależą od sprzętu. Pozostałe liczby powinny
się powtórzyć, bo ziarna losowości są jawne.

## Dane

Zbiorów nie ma w repozytorium. Trzeba je pobrać i umieścić w `data/raw/`:

| Zbiór | Pliki | Źródło |
|---|---|---|
| Elliptic | `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_features.csv` | Kaggle, `ellipticco/elliptic-data-set` |
| Elliptic++ | `ellipticpp/wallets_features.csv`, `ellipticpp/wallets_classes.csv`, `ellipticpp/AddrAddr_edgelist.csv` | github.com/git-disl/EllipticPlusPlus |
| AMLworld HI-Small | `amlworld/HI-Small_Trans.csv` | Kaggle, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` (CDLA-Sharing-1.0) |

Pozostałe dane są syntetyczne i powstają z generatorów w `experiment.py` i `detection.py`.

## Ważne uproszczenia

- **Wspólny klucz sesyjny K** zastępuje rozproszoną funkcję OPRF. Kto zna K i widzi udziały, odtwarza
  element z jednego udziału. Dlatego agregator (w pracy FIU) nie jest stroną i nie zna K.
- **Kotwice bez posiadaczy.** W zaprojektowanej architekturze instytucje dostają same identyfikatory, a wykaz
  posiadaczy zostaje u agregatora. Protokół w prototypie kończy się na wyniku u agregatora.
- **Umowny przydział do instytucji** w zbiorach Elliptic i Elliptic++. Tylko AMLworld ma przydział do banków.

Uczestnik, który łamie protokół, albo ktoś, kto podsłuchuje sieć, może wykorzystać poniższe braki.
W zastosowaniu produkcyjnym trzeba by je usunąć:

- **Numer strony nie jest uwierzytelniony** (`psi_threshold.py` i `psi_leader.py`). Nieuczciwa strona może
  podać cudzy numer i dopisać fałszywego posiadacza.
- **Klucz szyfrujący udział zależy tylko od adresu** (`psi_leader.py`). Kto podsłucha połączenie i zgadnie
  adres, odszyfruje udział.
- **O trybie „tylko liczba trafień” decyduje strona pytająca** (`psi_ecdh.py`). Druga strona nie może go wymusić.
- **Połączenia nie są szyfrowane.** Brakuje TLS i wzajemnego uwierzytelnienia maszyn.

## Środowisko pomiarów

Pomiary czasu: Intel Core i7-1365U (10 rdzeni, 12 wątków), 32 GB RAM, Ubuntu 26.04, Python 3.14.4, zasilanie
sieciowe. `wyniki_dodatkowe_jeden_rdzen/` zawiera tę samą siatkę na jednym rdzeniu fizycznym, a
`wyniki/ecdh_x25519_2026-11-29.csv` pomiar ECDH-PSI na funkcji X25519, z którym praca porównuje
grupę ristretto255 (tego wariantu nie ma w kodzie).

### Pomiar na osobnych maszynach

Na jednej maszynie: `python3 siec.py koordynator WYNIKI.csv WARUNKI ADRES`, na pięciu pozostałych:
`python3 siec.py strona HOST PLIK_KLUCZA IDX`. Plik klucza trafia tylko na maszyny stron. Użyto sześciu maszyn
Amazon EC2 c6i.large w regionie Sztokholm. Opóźnienia i limit przepustowości były sztuczne (`tc netem`),
a szczegóły podaje `wyniki/siec_ec2_srodowisko.json`.

![Układ maszyn w pomiarze na EC2](docs/ec2_uklad.png)
![Przebieg jednego pomiaru protokołu symetrycznego](docs/ec2_przebieg.png)
![Czas wykonania w zależności od warunków sieci](docs/ec2_wyniki.png)

## Struktura

```
src/       psi_ecdh.py, psi_threshold.py, psi_leader.py   trzy protokoły
           common.py, net.py                             arytmetyka i komunikacja
           evaluation.py, results.py                     miary, porównania i zapis wyników
           pozostałe pliki                               skrypty badań z tabeli powyżej
tests/     testy pytest
wyniki/    surowe wyniki i zestawienia
docs/      ilustracje pomiaru na osobnych maszynach
```

## Licencja

Kod: MIT (`LICENSE`). Zbiory danych mają własne licencje.
