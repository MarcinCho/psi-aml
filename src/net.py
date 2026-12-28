"""
net.py — komunikacja TCP z pomiarem faktycznie przesłanych bajtów.

Ramkowanie: 4-bajtowy prefiks długości (big-endian) + payload. Liczniki bajtów
obejmują payload ORAZ prefiksy ramek — mierzymy to, co realnie trafia do gniazda.
Każda strona protokołu działa w osobnym procesie i łączy się przez localhost.
"""
import socket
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


def serve_one(host: str, port: int, backlog: int = 16) -> socket.socket:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(backlog)
    return srv


def connect(host: str, port: int, retries: int = 50, delay: float = 0.05) -> CountingConn:
    last = None
    for _ in range(retries):
        try:
            s = socket.create_connection((host, port), timeout=10)
            s.settimeout(TIMEOUT_S)  # 10 s dotyczy tylko zestawienia połączenia, nie obliczeń
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return CountingConn(s)
        except OSError as e:
            last = e
            time.sleep(delay)
    raise ConnectionError(f"nie można połączyć z {host}:{port}: {last}")
