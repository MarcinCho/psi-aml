#!/bin/sh
# Odtwarza wyniki pracy: protokoły, pomiary, scenariusz Elliptic, detekcja, wykresy.
# Uruchomienie: sh uruchom_wszystko.sh   (katalog wyników: POC_WYNIKI, domyślnie nowy wyniki_DATA_GODZINA)
set -e
KOD=$(cd "$(dirname "$0")" && pwd)
# nowy katalog, bo pomiarów zapisanych w wyniki/ skrypty nie nadpisują
: "${POC_WYNIKI:=$KOD/wyniki_$(date +%F_%H%M%S)}"
: "${POC_WYNIKI_ATAK:=$POC_WYNIKI}"
mkdir -p "$POC_WYNIKI" "$POC_WYNIKI_ATAK"
POC_WYNIKI=$(cd "$POC_WYNIKI" && pwd)
POC_WYNIKI_ATAK=$(cd "$POC_WYNIKI_ATAK" && pwd)
export POC_WYNIKI POC_WYNIKI_ATAK
cd "$KOD/src"
python3 psi_ecdh.py
python3 psi_threshold.py
python3 psi_leader.py
python3 experiment.py
for cfg in "5 2" "5 3" "8 2"; do python3 elliptic_scenario.py ../data/raw $cfg; done
for cfg in "5 2" "5 3" "8 2"; do python3 atak_wspolny_k.py ../data/raw $cfg; done
python3 ekspozycja_tipping_off.py ../data/raw
python3 detection.py
python3 detection.py --checks
python3 detection.py --matched
python3 detection_warianty.py 30
# pełny plik cech Elliptic (658 MB) i Elliptic++ są opcjonalne, zob. README
if [ -f ../data/raw/elliptic_txs_features.csv ]; then
    python3 elliptic_podzial.py
    python3 elliptic_kotwice.py
fi
if [ -f ../data/raw/ellipticpp/wallets_features.csv ]; then
    python3 ellipticpp_kotwice.py
    [ ! -f ../data/raw/elliptic_txs_features.csv ] || python3 kotwice_niepewnosc.py
fi
if [ -f ../data/raw/amlworld/HI-Small_Trans.csv ]; then
    python3 amlworld_kotwice.py
    python3 amlworld_kotwice.py --kontrole
fi
# siec.py wymaga sześciu osobnych maszyn, dlatego nie jest tu uruchamiany (zob. README)
python3 plots.py
echo "[uruchom_wszystko] GOTOWE, wyniki: $POC_WYNIKI"
