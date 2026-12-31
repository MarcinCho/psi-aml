"""
shared_key_attack.py — co ujawnia wspólny klucz K w protokole symetrycznym?

W prototypie strony dzielą klucz K, a agregator go nie zna. Skrypt zakłada, że ktoś zna
K i jednocześnie widzi udziały, na przykład strona w zmowie z agregatorem.
  0. Kontrola: agregator bez K poznaje tylko elementy nadprogowe.
  A. Atak słownikowy: posiadacz K liczy etykiety wszystkich publicznych identyfikatorów
     i dopasowuje je do kubełków. Poznaje elementy podprogowe i ich posiadaczy.
  B. Atak z jednego udziału: współczynniki wielomianu poza wyrazem wolnym zależą tylko
     od K i etykiety, więc wystarczy je odjąć od udziału. Nie trzeba znać identyfikatorów.

Uruchomienie: python3 shared_key_attack.py [katalog_danych] [liczba_instytucji] [próg_t]
"""
import secrets
import sys
import time

from common import LABEL_BYTES, PRIME_321, derive_coeffs, hmac_bytes, shamir_eval
from elliptic_scenario import build_watchlists, load
from psi_threshold import REC, _party_records, aggregate, decode_secret, ground_truth
from results import DATA_DIR, append_csv, results_dir


def published_view(watchlists, key, t):
    """To, co widzi agregator: {etykieta: {numer udziału: udział}}."""
    buckets = {}
    for party, watchlist in enumerate(watchlists):
        records = _party_records(watchlist, party, key, t)
        for start in range(0, len(records), REC):
            record = records[start:start + REC]
            label, value = record[:LABEL_BYTES], record[LABEL_BYTES:]
            index = int.from_bytes(value[:2], "big")
            buckets.setdefault(label, {})[index] = int.from_bytes(value[2:], "big")
    return buckets


def holders_of(shares):
    return sorted(index - 1 for index in shares)


def attack_dictionary(buckets, key, universe, revealed):
    """Atak A. Zwraca {element: posiadacze} poza elementami, które wolno było poznać."""
    found = {}
    for element in universe:
        label = hmac_bytes(key, b"BUCKET|" + element.encode(), LABEL_BYTES)
        if element not in revealed and label in buckets:
            found[element] = holders_of(buckets[label])
    return found


def attack_single_share(buckets, key, t):
    """Atak B na kubełki, w których jest mniej niż t udziałów."""
    found = {}
    for label, shares in buckets.items():
        if len(shares) >= t:
            continue
        index, share = next(iter(shares.items()))
        without_secret = derive_coeffs(key, label, 0, t, PRIME_321)
        mask = shamir_eval(without_secret, index, PRIME_321)
        element = decode_secret((share - mask) % PRIME_321)
        if element is not None:
            found[element] = holders_of(shares)
    return found


def run(watchlists, universe, t):
    key = secrets.token_bytes(32)
    all_holders = ground_truth(watchlists, 1)
    subthreshold = {x: holders for x, holders in all_holders.items() if len(holders) < t}
    buckets = published_view(watchlists, key, t)
    revealed = aggregate(buckets, t)

    row = {"n": len(watchlists), "t": t, "universe": len(universe),
           "n_elements": len(all_holders), "n_subthreshold": len(subthreshold),
           "control_match_gt": revealed == ground_truth(watchlists, t),
           "control_leaked_sub": sum(x in subthreshold for x in revealed)}
    for name, attack in (("dict", lambda: attack_dictionary(buckets, key, universe, revealed)),
                         ("single", lambda: attack_single_share(buckets, key, t))):
        start = time.perf_counter()
        found = attack()
        elapsed = time.perf_counter() - start
        correct = sum(subthreshold.get(x) == holders for x, holders in found.items())
        row |= {f"{name}_recovered_sub": correct, f"{name}_wrong": len(found) - correct,
                f"{name}_time_s": round(elapsed, 3)}
    return row


def main(data_dir, n_silos, t):
    classes, edges = load(data_dir)
    row = run(build_watchlists(classes, edges, n_silos), [str(tx) for tx in classes], t)
    folder = results_dir("POC_WYNIKI_ATAK", "wyniki_atak_k")
    append_csv(folder / "shared_key_attack.csv", [row], ("n", "t"))
    print(*row.values())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR,
         int(sys.argv[2]) if len(sys.argv) > 2 else 5,
         int(sys.argv[3]) if len(sys.argv) > 3 else 2)
