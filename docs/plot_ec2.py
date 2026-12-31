"""Ilustracje pomiaru na EC2: układ maszyn, przebieg jednego pomiaru, wyniki.

python3 docs/plot_ec2.py   -> docs/ec2_*.png i docs/ec2_*.pdf
Schematy odpowiadają src/network_benchmark.py, wykres powstaje z wyniki/network_ec2_summary.csv.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

for f in fm.findSystemFonts():
    if "texgyretermes" in f.lower():
        fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["TeX Gyre Termes", "DejaVu Serif"], "font.size": 13, "mathtext.fontset": "stix"})
TU = os.path.dirname(os.path.abspath(__file__))
NIEB, POM, SZARY, CZER = "#1D4A8E", "#D97706", "#6B7280", "#B91C1C"


def zapisz(f, nazwa):
    for ext in ("png", "pdf"):
        f.savefig(os.path.join(TU, f"{nazwa}.{ext}"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(f)


def plansza(w, h):
    f, a = plt.subplots(figsize=(w, h))
    a.set(xlim=(0, w), ylim=(0, h))
    a.axis("off")
    return f, a


def ramka(a, x, y, w, h, tekst="", kolor=NIEB, tlo="white", fs=13, ls="-", **kw):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                               ec=kolor, fc=tlo, lw=1.5, ls=ls, zorder=2))
    a.text(x + w / 2, y + h / 2, tekst, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.35, **kw)


def strzalka(a, p, q, kolor=NIEB, ls="-", styl="-|>", lw=1.6):
    a.annotate("", q, p, arrowprops=dict(arrowstyle=styl, color=kolor, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                         mutation_scale=14), zorder=1)


def uklad():
    f, a = plansza(11, 6.6)
    ramka(a, 0.1, 0.1, 10.8, 6.4, kolor=SZARY, tlo="none", ls="--")
    a.text(0.35, 6.15, "Amazon EC2, region Sztokholm: 6 maszyn c6i.large, po dwie w trzech strefach",
           color=SZARY, va="center", fontsize=17)
    ys = [5.25, 4.15, 3.05, 1.95, 0.85]
    for i, y in enumerate(ys):
        ramka(a, 0.35, y - 0.46, 2.6, 0.92, f"Strona {i + 1}\nlista {i + 1}, klucz K", tlo="#EAF0FA", fs=17)
        ramka(a, 3.05, y - 0.27, 1.0, 0.54, "netem", kolor=CZER, tlo="#FDECEC", fs=16)
        strzalka(a, (4.05, y), (6.6, 3.05 + (y - 3.05) * 0.42), styl="<|-|>")
    ramka(a, 6.6, 1.85, 3.0, 2.4, "Koordynator\n(agregator lub lider)\nbez klucza K,\nmierzy czas", kolor=POM,
          tlo="#FEF3E2", fs=17)
    ramka(a, 9.7, 2.78, 1.0, 0.54, "netem", kolor=CZER, tlo="#FDECEC", fs=16)
    a.text(5.75, 5.2, "TCP, port 7001: dane protokołu\nTCP, port 7000: sterowanie", ha="left", va="center",
           color=NIEB, fontsize=17)
    a.text(5.45, 0.9, "netem: opóźnia wysyłanie na każdej\nmaszynie o 0, 15 lub 50 ms,\nw ostatnim wariancie limit 20 Mb/s",
           ha="left", va="center", color=CZER, fontsize=17)
    zapisz(f, "ec2_layout")


def przebieg():
    f, a = plansza(11, 8.2)
    xs, xk = 3.1, 7.9
    ramka(a, xs - 1.5, 7.5, 3.0, 0.6, "Strona (każda z pięciu)", tlo="#EAF0FA")
    ramka(a, xk - 1.5, 7.5, 3.0, 0.6, "Agregator", kolor=POM, tlo="#FEF3E2")
    for x in (xs, xk):
        a.plot([x, x], [0.15, 7.5], color=SZARY, lw=1, ls=":", zorder=0)
    a.axhspan(1.3, 5.02, xmin=0.02, xmax=0.98, color="#F3F4F6", zorder=-1)

    def kom(y, od, do, tekst, kolor=NIEB, ls="-"):
        strzalka(a, (od, y), (do, y), kolor, ls)
        a.text((xs + xk) / 2, y + 0.09, tekst, ha="center", va="bottom", fontsize=12.5, color=kolor)

    kom(6.95, xk, xs, "zlecenie: rozmiar listy, ziarno", SZARY, "--")
    ramka(a, xs - 1.5, 6.1, 3.0, 0.55, "tworzy swoją listę")
    kom(5.55, xs, xk, "gotowa", SZARY, "--")
    kom(4.62, xk, xs, "start", SZARY, "--")
    ramka(a, xs - 1.5, 3.65, 3.0, 0.65, "oblicza etykiety i udziały")
    kom(3.15, xs, xk, "etykiety i udziały (port 7001)")
    ramka(a, xk - 1.5, 2.2, 3.0, 0.65, "odbiera dane po kolei,\nodtwarza wspólne adresy", kolor=POM, fs=12)
    kom(1.6, xk, xs, "potwierdzenie (port 7001)")
    ramka(a, xk - 1.5, 0.3, 3.0, 0.65, "porównuje wynik\nze stanem faktycznym", kolor=POM, fs=12)
    a.annotate("", (10.0, 1.3), (10.0, 5.02), arrowprops=dict(arrowstyle="<|-|>", color=CZER, lw=1.8), zorder=3)
    a.text(10.15, 3.16, "mierzony czas", rotation=90, va="center", ha="left", color=CZER)
    zapisz(f, "ec2_sequence")


def wyniki():
    with open(os.path.join(TU, "..", "wyniki", "network_ec2_summary.csv"), encoding="utf-8") as fh:
        d = {(r["protokol"], int(r["m"]), r["warunki"]): r for r in csv.DictReader(fh)}
    war = [("bez_opoznienia", "1 ms"), ("rtt30", "30 ms"), ("rtt100", "100 ms"), ("rtt30_20mbit", "30 ms,\n20 Mb/s")]
    f, osie = plt.subplots(1, 3, figsize=(12, 4.2))
    for a, m in zip(osie, (5000, 20000, 100000)):
        gora = 0
        for k, (p, lab, kol) in enumerate([("symetryczny", "symetryczny", NIEB), ("liderowy", "liderowy", POM)]):
            for i, (w, _) in enumerate(war):
                r = d[p, m, w]
                v, s = float(r["czas_sr"]), float(r["czas_sd"])
                x = i + (k - 0.5) * 0.4
                a.bar(x, v, 0.38, yerr=s, capsize=2, color=kol, label=lab if i == 0 else None)
                a.annotate(f"{v:.1f}".replace(".", ","), (x, v + s), xytext=(0, 3), textcoords="offset points",
                           ha="center", fontsize=10.5)
                gora = max(gora, v + s)
        a.set_ylim(0, gora * 1.12)
        a.set_xticks(range(4), [w[1] for w in war])
        a.set_title(f"{m:,} adresów na listę".replace(",", " "), fontsize=13)
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.3)
        a.set_axisbelow(True)
    osie[0].set_ylabel("czas [s]")
    osie[0].legend(frameon=False, loc="upper left", fontsize=12)
    f.supxlabel("czas odpowiedzi sieci (RTT) i przepustowość", fontsize=13, y=0.04)
    f.tight_layout(rect=(0, 0.03, 1, 1))
    zapisz(f, "ec2_results")


if __name__ == "__main__":
    uklad()
    przebieg()
    wyniki()
