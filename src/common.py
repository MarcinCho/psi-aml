"""
common.py — wspólne prymitywy: arytmetyka w ciałach, Shamir, Lagrange, kodowanie.

Ciała:
  - PRIME_321 = 2^321 - 9   (protokół symetryczny; mieści zakodowany adres ~272 bit)
  - MERSENNE_127 = 2^127 - 1 (protokół leader-anchored, jak w Shevchuk i in. 2026)
Pierwszość obu liczb zweryfikowano testem Millera-Rabina (40 rund).
"""
import hashlib
import hmac

PRIME_321 = 2 ** 321 - 9
MERSENNE_127 = 2 ** 127 - 1

SHARE_BYTES_321 = 41   # ceil(321/8)
SHARE_BYTES_127 = 16   # ceil(127/8) — element 16 B jak w [Shevchuk 2026]
LABEL_BYTES = 16
HMAC_BYTES = 32


def encode_str(s: str) -> int:
    """Koduje identyfikator (str) jako liczbę całkowitą (big-endian bytes)."""
    return int.from_bytes(s.encode("utf-8"), "big")


def decode_str(v: int) -> str:
    if v == 0:
        return ""
    return v.to_bytes((v.bit_length() + 7) // 8, "big").decode("utf-8", errors="replace")


def hmac_bytes(key: bytes, msg: bytes, n: int = HMAC_BYTES) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()[:n]


def hmac_int(key: bytes, msg: bytes, mod: int) -> int:
    """Deterministyczny element ciała z HMAC-SHA256 (rozszerzenie licznikiem)."""
    out = b""
    ctr = 0
    need = (mod.bit_length() + 7) // 8 + 8  # nadmiar bitów minimalizuje odchylenie
    while len(out) < need:
        out += hmac.new(key, msg + ctr.to_bytes(4, "big"), hashlib.sha256).digest()
        ctr += 1  # każdy blok ma własny licznik
    return int.from_bytes(out[:need], "big") % mod


def h127(x: str) -> int:
    """Dwuskrótowe odwzorowanie do Z_{2^127-1} wg [Shevchuk 2026]:
    (SHA-256(m) XOR SHA-512(m)|_256) & (2^127 - 1)."""
    a = hashlib.sha256(x.encode()).digest()
    b = hashlib.sha512(x.encode()).digest()[:32]
    v = int.from_bytes(bytes(p ^ q for p, q in zip(a, b)), "big") & MERSENNE_127
    return v % MERSENNE_127  # 2^127-1 wyłączone (v == p ~ prawdop. 2^-127)


def shamir_eval(coeffs, x, p):
    """Ewaluacja wielomianu schematem Hornera; coeffs[0] = sekret f(0)."""
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def lagrange_zero(points, p):
    """Interpolacja Lagrange'a w punkcie 0. points: lista (x_i, y_i), x_i różne."""
    secret = 0
    for i, (xi, yi) in enumerate(points):
        num, den = 1, 1
        for j, (xj, _) in enumerate(points):
            if i == j:
                continue
            num = (num * (-xj)) % p
            den = (den * (xi - xj)) % p
        secret = (secret + yi * num * pow(den, -1, p)) % p
    return secret


def derive_coeffs(key: bytes, label: bytes, secret: int, t: int, p: int):
    """Współczynniki wielomianu Shamira stopnia t-1 wyprowadzane deterministycznie
    z (key, label) — wszyscy posiadacze elementu generują TEN SAM wielomian."""
    coeffs = [secret]
    for k in range(1, t):
        coeffs.append(hmac_int(key, b"COEFF" + label + k.to_bytes(2, "big"), p))
    return coeffs
