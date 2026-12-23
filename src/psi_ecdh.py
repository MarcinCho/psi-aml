"""
psi_ecdh.py — dwustronne ECDH-PSI w grupie ristretto255 (RFC 9496), przez TCP.

Konstrukcja (model semi-honest, założenie DDH / one-more-DH w ROM):
  1. A: dla x w S_A wyznacza punkt H(x) = ristretto255_from_hash(SHA-512(x))
     i maskuje go swoim skalarem: m_A = a * H(x). Wysyła listę (w kolejności A).
  2. B: odsyła [b * m for m in m_A] W TEJ SAMEJ KOLEJNOŚCI oraz własną listę
     [b * H(y)] PRZETASOWANĄ (ukrywa pozycje swoich elementów).
  3. A: liczy a * (·) na liście B i wyznacza przecięcie testem równości
     wartości podwójnie zamaskowanych ab * H(·).

Uwagi implementacyjne:
  - ristretto255 jest grupą rzędu pierwszego zbudowaną nad Curve25519
    (kodowanie 32 B, bez kofaktora). Odwzorowanie z 64-bajtowego skrótu jest
    funkcją skrótu do grupy, więc zamaskowane wartości są nieodróżnialne od
    losowych elementów grupy (DDH). Skrót podany wprost jako współrzędna u
    funkcji X25519 zdradzałby 1 bit (krzywa albo jej skręcenie).
  - Operacje grupowe wykonuje libsodium (>= 1.0.18) przez ctypes:
    crypto_core_ristretto255_from_hash, crypto_scalarmult_ristretto255,
    crypto_core_ristretto255_scalar_random. Wynik równy elementowi
    neutralnemu jest odrzucany (libsodium zwraca -1).
  - Rozmiar elementu: 32 B (dla porównania w grupie MODP-2048: 256 B).

Wariant PSI-CA (kardynalność): B dodatkowo tasuje listę m_AB, przez co A poznaje
tylko LICZBĘ trafień, bez ich tożsamości (flaga cardinality_only).
"""
import ctypes
import ctypes.util
import hashlib
import random
import threading
import time

from net import CountingConn, serve_one, connect

REC = 32  # bajtów na element

_SODIUM = ctypes.CDLL(ctypes.util.find_library("sodium") or "libsodium.so.23")
if _SODIUM.sodium_init() < 0:
    raise RuntimeError("libsodium: sodium_init nie powiodło się")


def _new_scalar() -> bytes:
    """Losowy skalar grupy ristretto255 (32 B, mod l)."""
    buf = ctypes.create_string_buffer(32)
    _SODIUM.crypto_core_ristretto255_scalar_random(buf)
    return buf.raw


def _mask(scalar: bytes, point: bytes) -> bytes:
    if len(scalar) != REC or len(point) != REC:
        raise ValueError("skalar i punkt muszą mieć po 32 B")
    out = ctypes.create_string_buffer(32)
    if _SODIUM.crypto_scalarmult_ristretto255(out, scalar, point) != 0:
        raise ValueError("ristretto255: niepoprawny punkt lub wynik neutralny")
    return out.raw


def _hash_point(x: str) -> bytes:
    """Skrót do grupy: SHA-512 (64 B) -> punkt ristretto255 (RFC 9496, p. 4.3.4)."""
    h = hashlib.sha512(b"PSI-H2C|" + x.encode()).digest()
    out = ctypes.create_string_buffer(32)
    _SODIUM.crypto_core_ristretto255_from_hash(out, h)
    return out.raw


def _pack(items) -> bytes:
    return b"".join(items)


def _unpack(buf: bytes):
    # libsodium czyta zawsze 32 bajty: krótszy rekord od strony przeciwnej
    # oznaczałby odczyt poza bufor, więc odrzucamy niepełne wiadomości.
    if len(buf) % REC:
        raise ValueError("długość wiadomości nie jest wielokrotnością 32 B")
    return [buf[i:i + REC] for i in range(0, len(buf), REC)]


def run_receiver(set_a, host, port, cardinality_only=False):
    """Strona A (inicjator): łączy się z B i poznaje przecięcie albo tylko jego liczność."""
    a = _new_scalar()
    t0 = time.perf_counter()
    masked = [_mask(a, _hash_point(x)) for x in set_a]
    conn = connect(host, port)
    conn.send_msg(b"CARD" if cardinality_only else b"FULL")
    conn.send_msg(_pack(masked))
    m_ab = _unpack(conn.recv_msg())     # H(x)^{ab}, kolejność A (w PSI-CA potasowana)
    m_b = _unpack(conn.recv_msg())      # H(y)^{b}, potasowane
    m_ba = {_mask(a, v) for v in m_b}   # H(y)^{ab}
    if cardinality_only:
        result = sum(1 for v in m_ab if v in m_ba)
    else:
        result = {set_a[i] for i, v in enumerate(m_ab) if v in m_ba}
    t1 = time.perf_counter()
    stats = {"time_s": t1 - t0,
             "bytes_sent": conn.bytes_sent, "bytes_recv": conn.bytes_recv}
    conn.close()
    return result, stats


def run_sender(set_b, srv_sock, seed=None):
    """Strona B (serwer): przyjmuje jedno połączenie i obsługuje protokół."""
    rnd = random.Random(seed)
    b = _new_scalar()
    sock, _ = srv_sock.accept()
    conn = CountingConn(sock)
    mode = conn.recv_msg()
    m_a = _unpack(conn.recv_msg())
    m_ab = [_mask(b, v) for v in m_a]
    if mode == b"CARD":
        rnd.shuffle(m_ab)               # PSI-CA: ukryj, które elementy trafiły
    masked_b = [_mask(b, _hash_point(y)) for y in set_b]
    rnd.shuffle(masked_b)               # ukryj pozycje elementów B
    conn.send_msg(_pack(m_ab))
    conn.send_msg(_pack(masked_b))
    stats = {"bytes_sent": conn.bytes_sent, "bytes_recv": conn.bytes_recv}
    conn.close()
    return stats


def example():
    list_a, list_b = ["adres_1", "adres_2", "adres_3"], ["adres_2", "adres_3", "adres_4"]
    for cardinality_only in (False, True):
        server = serve_one("127.0.0.1", 0)
        sender = threading.Thread(target=run_sender, args=(list_b, server))
        sender.start()
        result, _ = run_receiver(list_a, "127.0.0.1", server.getsockname()[1], cardinality_only)
        sender.join()
        server.close()
        print("liczba trafień:" if cardinality_only else "przecięcie:", result)


if __name__ == "__main__":
    example()
