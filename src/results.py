"""results.py — położenie danych i wyników oraz zapis plików CSV."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"


def results_dir(variable="POC_WYNIKI", default="wyniki"):
    """Katalog wyników: ze zmiennej środowiskowej albo domyślny w repozytorium."""
    folder = Path(os.environ.get(variable) or ROOT / default)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_csv(path, rows):
    """Zapisuje listę słowników, nagłówkiem są klucze pierwszego wiersza."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, rows, key_columns, fields=None):
    """Dopisuje pomiary, ale nie pozwala zapisać tego samego punktu drugi raz."""
    def key(row):
        return tuple(str(row[column]) for column in key_columns)

    exists = os.path.exists(path)
    if exists:
        with open(path, newline="") as f:
            saved = {key(row) for row in csv.DictReader(f)}
        repeated = [key(row) for row in rows if key(row) in saved]
        if repeated:
            raise SystemExit(f"{path}: ten pomiar już zapisano ({', '.join(key_columns)} = "
                             f"{repeated[0]}). Wskaż inny katalog wyników, zob. README.")
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fields or list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
