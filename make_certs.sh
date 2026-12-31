#!/bin/sh
# Tworzy certyfikaty TLS dla stron protokołu: ca.pem, node.pem i node.key.
# Uruchomienie: sh make_certs.sh KATALOG   (potem export PSI_TLS=KATALOG)
# shortcut: wszystkie maszyny mają ten sam certyfikat, więc potwierdza on przynależność
# do grupy, a nie numer strony. Wdrożenie wymaga osobnego certyfikatu dla każdej strony.
set -e
umask 077
mkdir -p "${1:?podaj katalog}"
cd "$1"
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 365 -subj "/CN=PSI CA" \
    -addext "keyUsage=critical,keyCertSign" -keyout ca.key -out ca.pem 2>/dev/null
openssl req -x509 -CA ca.pem -CAkey ca.key -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 365 \
    -subj "/CN=psi" -addext "subjectAltName=DNS:psi" -addext "basicConstraints=critical,CA:FALSE" \
    -addext "extendedKeyUsage=serverAuth,clientAuth" -keyout node.key -out node.pem 2>/dev/null
rm ca.key    # nikt nie wystawi już kolejnego certyfikatu
