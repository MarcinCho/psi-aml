"""
network_benchmark.py — pomiar protokołów PSI na osobnych maszynach.

Koordynator pełni rolę agregatora, lidera albo strony B w ECDH-PSI, a pięć stron działa na
innych komputerach. Osobne połączenie sterujące podaje stronom parametry i sygnał startu.
Listy powstają z ziarna przed startem zegara. Klucz K protokołu symetrycznego strony
wyprowadzają z pliku, którego koordynator nie ma.

Bez zmiennej PSI_TLS (zob. net.py) połączenia nie są szyfrowane, więc skrypt nadaje się wtedy
tylko do danych syntetycznych.

Uruchomienie: python3 network_benchmark.py strona HOST PLIK_KLUCZA NUMER_STRONY
              python3 network_benchmark.py koordynator WYNIKI.csv OPIS_WARUNKÓW ADRES
Zmienna SIEC_PROBA=1 (po stronie koordynatora) włącza krótki przebieg próbny.
"""
import hashlib
import hmac
import json
import os
import secrets
import socket
import sys
from functools import cache
from pathlib import Path

import experiment
import psi_ecdh
import psi_leader
import psi_threshold
from net import accept, connect, serve_one
from results import write_csv

CONTROL_PORT, PSI_PORT = 7000, 7001
N, T = 5, 3
PLAN = [(5000, 10), (20000, 10), (100000, 5)]      # (długość listy, powtórzenia)
ECDH_SIZES = (5000, 20000)
TRIAL_PLAN, TRIAL_ECDH_SIZES = [(500, 2)], (500,)


# ---------- strona ----------

@cache
def party_list(two_party, m, seed, party):
    if two_party:
        return experiment.make_ecdh_lists(m, seed)[0]
    return experiment.make_watchlists(N, m, T, seed)[0][party]


def run_party(host, key_file, party):
    master_key = Path(key_file).read_bytes()
    control = connect(host, CONTROL_PORT, retries=600, delay=0.5)
    control.sock.settimeout(None)
    control.send_msg(str(party).encode())
    while (job := json.loads(control.recv_msg()))["proto"] != "koniec":
        own_list = party_list(job["proto"] == "ecdh", job["m"], job["seed"], party)
        control.send_msg(b"gotowa")
        control.recv_msg()      # sygnał startu
        report = {}
        if job["proto"] == "symetryczny":
            session = f"{job['m']}|{job['seed']}|{job['warunki']}".encode()
            key = hmac.new(master_key, session, hashlib.sha256).digest()
            psi_threshold._party_proc(own_list, party, key, T, host, PSI_PORT)
        elif job["proto"] == "liderowy":
            psi_leader._party_proc(own_list, party, bytes.fromhex(job["kses"]), host, PSI_PORT)
        else:
            result, stats = psi_ecdh.run_receiver(own_list, host, PSI_PORT)
            report = {**stats, "inter": sorted(result)}
        control.send_msg(json.dumps(report).encode())


# ---------- koordynator ----------

class Coordinator:
    def __init__(self, conditions, address):
        self.conditions, self.address = conditions, address
        self.rows = []
        self.parties = [None] * N
        server = serve_one(address, CONTROL_PORT)
        for _ in range(N):
            conn = accept(server)
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.parties[int(conn.recv_msg())] = conn
        server.close()

    def prepare(self, parties, **job):
        """Wysyła zadanie i czeka, aż strony przygotują listy."""
        for party in parties:
            party.send_msg(json.dumps(job).encode())
        for party in parties:
            assert party.recv_msg() == b"gotowa"

    def start(self, parties=None):
        for party in parties or self.parties:
            party.send_msg(b"start")

    def reports(self, parties):
        return [json.loads(party.recv_msg()) for party in parties]

    def finish(self):
        for party in self.parties:
            party.send_msg(b'{"proto": "koniec"}')

    def save(self, protocol, n, m, rep, stats, quality):
        precision, recall, leaked = quality
        self.rows.append({
            "warunki": self.conditions, "protokol": protocol, "n": n, "t": T, "m": m,
            "powtorzenie": rep, "czas_s": round(stats["time_total_s"], 5),
            "bajty_wyslane": stats["bytes_sent"], "bajty_odebrane": stats["bytes_recv"],
            "precyzja": precision, "pelnosc": recall, "ujawnione_podprogowe": leaked})

    def measure_symmetric(self, m, rep, seed, expected, sub):
        self.prepare(self.parties, proto="symetryczny", m=m, seed=seed, warunki=self.conditions)
        # agregator zna tylko liczbę stron, nie dostaje ani list, ani klucza
        result, stats = psi_threshold.run_aggregator([None] * N, None, T, self.address, PSI_PORT,
                                                     self.start)
        self.reports(self.parties)
        self.save("symetryczny", N, m, rep, stats, experiment.prf_metrics(result, expected, sub))

    def measure_leader(self, m, rep, seed, expected, sub):
        leader_list = experiment.make_leader_list(expected, sub, m, seed)
        session_key = secrets.token_bytes(32)
        self.prepare(self.parties, proto="liderowy", m=m, seed=seed, kses=session_key.hex())
        result, stats = psi_leader.run_leader(leader_list, [None] * N, T, self.address, PSI_PORT,
                                              self.start, session_key)
        self.reports(self.parties)
        self.save("liderowy", N, m, rep, stats, experiment.prf_metrics(result, expected, sub))

    def measure_ecdh(self, m, rep, seed):
        _, own_list, common = experiment.make_ecdh_lists(m, seed)
        party = self.parties[:1]
        self.prepare(party, proto="ecdh", m=m, seed=seed)
        server = serve_one(self.address, PSI_PORT)
        self.start(party)
        psi_ecdh.run_sender(own_list, server)
        server.close()
        stats = self.reports(party)[0]
        stats["time_total_s"] = stats["time_s"]
        correct = float(set(stats["inter"]) == set(common))
        self.save("ecdh", 2, m, rep, stats, (correct, correct, ""))


def run_coordinator(path, conditions, address, plan, ecdh_sizes):
    coordinator = Coordinator(conditions, address)
    for m, repeats in plan:
        for rep in range(repeats):
            seed = experiment.grid_seed("siec", N, m, T, rep)
            _, expected, sub = experiment.make_watchlists(N, m, T, seed)
            coordinator.measure_symmetric(m, rep, seed, expected, sub)
            coordinator.measure_leader(m, rep, seed, expected, sub)
            if m in ecdh_sizes:
                coordinator.measure_ecdh(m, rep, seed)
        print(conditions, m, "gotowe", flush=True)
    coordinator.finish()
    write_csv(path, coordinator.rows)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in ("strona", "koordynator"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "strona":
        run_party(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif os.environ.get("SIEC_PROBA"):
        run_coordinator(*sys.argv[2:], TRIAL_PLAN, TRIAL_ECDH_SIZES)
    else:
        run_coordinator(*sys.argv[2:], PLAN, ECDH_SIZES)
