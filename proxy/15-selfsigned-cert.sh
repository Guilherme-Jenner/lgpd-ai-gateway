#!/bin/sh
set -eu

SSL_DIR="/etc/nginx/ssl"
CERT_SRC="/etc/nginx/certs"
mkdir -p "$SSL_DIR"

if [ -f "$CERT_SRC/fullchain.pem" ] && [ -f "$CERT_SRC/privkey.pem" ]; then
    cp "$CERT_SRC/fullchain.pem" "$SSL_DIR/cert.pem"
    cp "$CERT_SRC/privkey.pem" "$SSL_DIR/key.pem"
    echo "[proxy] Using mounted TLS certificate from $CERT_SRC"
else
    if [ ! -f "$SSL_DIR/cert.pem" ] || [ ! -f "$SSL_DIR/key.pem" ]; then
        SAN_LIST="${TLS_SAN:-DNS:localhost,IP:127.0.0.1}"
        openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
            -keyout "$SSL_DIR/key.pem" \
            -out "$SSL_DIR/cert.pem" \
            -subj "/CN=localhost" \
            -addext "subjectAltName=${SAN_LIST}" >/dev/null 2>&1
        echo "[proxy] Generated self-signed TLS certificate for ${SAN_LIST}"
    fi
fi

chmod 600 "$SSL_DIR/key.pem"
