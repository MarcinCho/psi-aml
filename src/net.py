"""
net.py — komunikacja TCP z pomiarem faktycznie przesłanych bajtów.

Ramkowanie: 4-bajtowy prefiks długości (big-endian) + payload. Liczniki bajtów
obejmują payload ORAZ prefiksy ramek — mierzymy to, co realnie trafia do gniazda.
Każda strona protokołu działa w osobnym procesie i łączy się przez localhost.

Zmienna PSI_TLS (katalog z make_certs.sh) włącza TLS 1.3 z certyfikatami obu stron. Bajty
liczy się wtedy przed szyfrowaniem, więc nie obejmują narzutu TLS.
"""
import os
import socket
import ssl
import struct
import time

TIMEOUT_S = 300  # tyle najdłużej czeka się na drugą stronę


class CountingConn:
    """Opakowanie połączenia TCP zliczające bajty wysłane/odebrane."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.bytes_sent = 0
        self.bytes_recv = 0

    def send_msg(self, payload: bytes):
        frame = struct.pack(">I", len(payload)) + payload
        self.sock.sendall(frame)
        self.bytes_sent += len(frame)

    def recv_msg(self) -> bytes:
        hdr = self._recv_exact(4)
        (ln,) = struct.unpack(">I", hdr)
        data = self._recv_exact(ln)
        self.bytes_recv += 4 + ln
        return data

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(min(n - len(buf), 1 << 20))
            if not chunk:
                raise ConnectionError("połączenie zamknięte przedwcześnie")
            buf += chunk
        return buf

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def _secure(sock, server_side):
    """Nakłada TLS, jeżeli jest włączony. Obie strony muszą mieć certyfikat z tego samego CA."""
    folder = os.environ.get("PSI_TLS")
    if not folder:
        return sock
    purpose = ssl.Purpose.CLIENT_AUTH if server_side else ssl.Purpose.SERVER_AUTH
    context = ssl.create_default_context(purpose, cafile=os.path.join(folder, "ca.pem"))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(os.path.join(folder, "node.pem"), os.path.join(folder, "node.key"))
    return context.wrap_socket(sock, server_side=server_side,
                               server_hostname=None if server_side else "psi")


def serve_one(host: str, port: int, backlog: int = 16) -> socket.socket:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(backlog)
    return srv


def accept(srv: socket.socket) -> CountingConn:
    sock = srv.accept()[0]
    sock.settimeout(TIMEOUT_S)  # obejmuje też zestawianie TLS
    return CountingConn(_secure(sock, server_side=True))


def connect(host: str, port: int, retries: int = 50, delay: float = 0.05) -> CountingConn:
    last = None
    for _ in range(retries):
        try:
            s = socket.create_connection((host, port), timeout=10)
            s.settimeout(TIMEOUT_S)  # 10 s dotyczy tylko zestawienia połączenia, nie obliczeń
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return CountingConn(_secure(s, server_side=False))
        except OSError as e:
            last = e
            time.sleep(delay)
    raise ConnectionError(f"nie można połączyć z {host}:{port}: {last}")
