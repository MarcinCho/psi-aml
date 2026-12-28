"""
psi_leader.py — reimplementacja architektury leader-anchored (watchlist-anchored)
w stylu [Shevchuk, Adamyk, Benson 2026], przez TCP, jako baseline porównawczy.

Konstrukcja (wiernie funkcjonalnie; ciało Mersenne'a Z_{2^127-1}, HMAC-SHA-256):
  Faza 1: lider P_0 i strony dzielą klucz sesyjny K_ses.
  Faza 2/3 (lider): dla każdego x z listy referencyjnej S_0:
     - sekret s = h127(x) (dwuskrótowe odwzorowanie do ciała),
     - wielomian f_x stopnia t-1, f_x(0) = s (współczynniki losowe per element),
     - dla strony j: udział f_x(j) szyfrowany strumieniem PRF zależnym od x
       (klucz wywodzony z elementu — odszyfruje tylko posiadacz x),
     - rekord dla j: tag = HMAC_{K_ses}(x)[16 B] | enc_share[16 B] | mac[16 B].
  Faza 4 (strona j): dla własnych y liczy tag(y); przy dopasowaniu odszyfrowuje
     udział i odsyła (tag, j, share, mac). Sam ZWROT udziału zdradza liderowi
     posiadanie adresu (jawne ograniczenie architektury — brak ukrycia członkostwa).
  Faza 5 (lider): grupuje zwroty po tagu; przy >= t zwrotach (własnego punktu
     f_x(0) lider nie wlicza)
     -> interpolacja Lagrange'a -> weryfikacja s == h127(x) -> przecięcie + posiadacze.

Uwaga: tag = HMAC_{K_ses}(x), a K_ses znają wszystkie strony, więc strona może
sprawdzić obecność DOWOLNEGO adresu na liście lidera (S_0 nie jest ukryte przed
stronami przy enumerowalnym uniwersum). W oryginale [Shevchuk 2026, faza 3]
dopasowanie też wykonuje strona na jawnym, niekluczowanym skrócie h adresu,
więc własność ta nie jest artefaktem reimplementacji.

Zakres wykrywania ograniczony do S_0 (kompromis architektury). Komunikacja
O(n * |S_0|): 48 B/rekord w dół, 50 B/zwrot w górę.
"""
import secrets
import time
from multiprocessing import Process

from common import (MERSENNE_127, SHARE_BYTES_127, h127, hmac_bytes,
                    shamir_eval, lagrange_zero)
from net import TIMEOUT_S, CountingConn, serve_one, connect

TAG = 16
MAC = 16
DOWN_REC = TAG + SHARE_BYTES_127 + MAC          # 48 B — jak w [Shevchuk 2026]
UP_REC = TAG + 2 + SHARE_BYTES_127 + MAC        # 50 B


def _enc_key(x: str) -> bytes:
    return hmac_bytes(b"LEADER-ENC-KEY", x.encode(), 32)


def _pad(x: str, j: int) -> int:
    return int.from_bytes(hmac_bytes(_enc_key(x), j.to_bytes(2, "big"), 16), "big")


def _party_proc(db, party_idx, kses, host, port):
    """Strona j: odbiera rekordy lidera, skanuje własną bazę, odsyła dopasowania."""
    conn = connect(host, port)
    conn.send_msg(party_idx.to_bytes(2, "big"))  # identyfikacja strony
    blob = conn.recv_msg()
    table = {}
    for off in range(0, len(blob), DOWN_REC):
        rec = blob[off:off + DOWN_REC]
        body, mac = rec[:-MAC], rec[-MAC:]
        if hmac_bytes(kses, body, MAC) != mac:
            continue  # odrzuć uszkodzony/podrobiony rekord lidera
        table[rec[:TAG]] = rec[TAG:TAG + SHARE_BYTES_127]
    j = party_idx + 1
    out = []
    for y in db:
        tag = hmac_bytes(kses, y.encode(), TAG)
        enc = table.get(tag)
        if enc is None:
            continue
        share = (int.from_bytes(enc, "big") ^ _pad(y, j)) % MERSENNE_127
        body = tag + j.to_bytes(2, "big") + share.to_bytes(SHARE_BYTES_127, "big")
        out.append(body + hmac_bytes(kses, body, MAC))
    conn.send_msg(b"".join(out))
    conn.close()


def run_leader(s0, dbs, t, host="127.0.0.1", port=0, start=None, kses=None):
    """Lider z listą referencyjną s0; dbs = bazy pozostałych n stron (procesy)."""
    kses = kses or secrets.token_bytes(32)  # start, kses: strony zdalne (siec.py)
    n = len(dbs)
    srv = serve_one(host, port)
    srv.settimeout(TIMEOUT_S)  # strona mogła paść przed połączeniem
    port = srv.getsockname()[1]
    procs = [Process(target=_party_proc, args=(dbs[i], i, kses, host, port), daemon=True)
             for i in range(n)] if start is None else []
    t0 = time.perf_counter()

    # Faza 2/3: generacja udziałów (największy koszt lidera wg [Shevchuk 2026])
    polys, tag2x = {}, {}
    downlinks = [[] for _ in range(n)]
    for x in s0:
        coeffs = [h127(x)] + [secrets.randbelow(MERSENNE_127) for _ in range(t - 1)]
        polys[x] = coeffs
        tag = hmac_bytes(kses, x.encode(), TAG)
        tag2x[tag] = x
        for i in range(n):
            j = i + 1
            share = shamir_eval(coeffs, j, MERSENNE_127)
            enc = (share ^ _pad(x, j)) % (1 << 128)
            rec = tag + enc.to_bytes(SHARE_BYTES_127, "big")
            downlinks[i].append(rec + hmac_bytes(kses, rec, MAC))
    t1 = time.perf_counter()

    for p in procs:
        p.start()
    if start:
        start()
    conns = []
    for _ in range(n):
        sock, _ = srv.accept()
        conn = CountingConn(sock)
        idx = int.from_bytes(conn.recv_msg(), "big")  # strona przedstawia się
        conn.send_msg(b"".join(downlinks[idx]))
        conns.append(conn)

    returns = {}
    bytes_recv = bytes_sent = 0
    for conn in conns:
        blob = conn.recv_msg()
        for off in range(0, len(blob), UP_REC):
            rec = blob[off:off + UP_REC]
            body, mac = rec[:-MAC], rec[-MAC:]
            if hmac_bytes(kses, body, MAC) != mac:
                continue  # odrzuć uszkodzony/podrobiony zwrot
            tag = body[:TAG]
            j = int.from_bytes(body[TAG:TAG + 2], "big")
            share = int.from_bytes(body[TAG + 2:], "big")
            returns.setdefault(tag, {})[j] = share
        bytes_recv += conn.bytes_recv
        bytes_sent += conn.bytes_sent
        conn.close()
    t2 = time.perf_counter()

    result = {}
    for tag, shares in returns.items():
        if len(shares) >= t:
            pts = sorted(shares.items())[:t]
            s = lagrange_zero(pts, MERSENNE_127)
            x = tag2x.get(tag)
            if x is not None and s == h127(x):
                result[x] = sorted(j - 1 for j in shares)
    t3 = time.perf_counter()

    for p in procs:
        p.join()
    srv.close()
    stats = {"time_sharegen_s": t1 - t0, "time_exchange_s": t2 - t1,
             "time_reconstruct_s": t3 - t2, "time_total_s": t3 - t0,
             "bytes_sent": bytes_sent, "bytes_recv": bytes_recv,
             "n_recovered": len(result)}
    return result, stats


def ground_truth(s0, dbs, t):
    """Wynik oczekiwany, policzony wprost z list, do sprawdzania protokołu."""
    bases = [set(db) for db in dbs]
    holders = {x: [i for i, base in enumerate(bases) if x in base] for x in s0}
    return {x: parties for x, parties in holders.items() if len(parties) >= t}


def example():
    leader_list = ["adres_1", "adres_2", "adres_3"]
    dbs = [["adres_1", "adres_2"], ["adres_1", "adres_4"], ["adres_1", "adres_2", "adres_4"]]
    result, stats = run_leader(leader_list, dbs, t=2)
    assert result == ground_truth(leader_list, dbs, 2)
    print(f"t=2: {result}, wysłano {stats['bytes_sent']} B, odebrano {stats['bytes_recv']} B")


if __name__ == "__main__":
    example()
