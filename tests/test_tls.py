"""Testy szyfrowanych połączeń (PSI_TLS). Certyfikaty tworzy make_certs.sh, potrzebny jest openssl."""
import os
import socket
import ssl
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import net
import psi_ecdh

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("certs")
    subprocess.run(["sh", ROOT / "make_certs.sh", folder], check=True)
    return folder


def test_ecdh_over_tls(certs, monkeypatch):
    monkeypatch.setenv("PSI_TLS", str(certs))
    server = net.serve_one("127.0.0.1", 0)
    sender = threading.Thread(target=psi_ecdh.run_sender, args=(["b", "c"], server))
    sender.start()
    result, _ = psi_ecdh.run_receiver(["a", "b"], "127.0.0.1", server.getsockname()[1])
    sender.join()
    server.close()
    assert result == {"b"}


@pytest.mark.parametrize("module", ["psi_threshold.py", "psi_leader.py"])
def test_multiparty_over_tls(certs, module):
    """Osobny interpreter, bo procesy stron dziedziczą środowisko z chwili startu."""
    subprocess.run([sys.executable, module], cwd=ROOT / "src", check=True, timeout=60,
                   env={**os.environ, "PSI_TLS": str(certs)})


def test_client_without_certificate_is_rejected(certs, monkeypatch):
    monkeypatch.setenv("PSI_TLS", str(certs))
    server = net.serve_one("127.0.0.1", 0)

    def intruder():
        context = ssl.create_default_context(cafile=certs / "ca.pem")
        with socket.create_connection(server.getsockname()) as sock:
            try:
                context.wrap_socket(sock, server_hostname="psi").recv(1)
            except OSError:
                pass

    thread = threading.Thread(target=intruder)
    thread.start()
    with pytest.raises(ssl.SSLError, match="PEER_DID_NOT_RETURN_A_CERTIFICATE"):
        net.accept(server)
    thread.join()
    server.close()


def test_silent_connection_times_out(certs, monkeypatch):
    """Połączenie, które nic nie wysyła, nie może zatrzymać agregatora na stałe."""
    monkeypatch.setattr(net, "TIMEOUT_S", 0.2)
    for tls_folder in ("", str(certs)):
        monkeypatch.setenv("PSI_TLS", tls_folder)
        server = net.serve_one("127.0.0.1", 0)
        server.settimeout(5)
        with socket.create_connection(server.getsockname()), pytest.raises(TimeoutError):
            net.accept(server).recv_msg()
        server.close()
