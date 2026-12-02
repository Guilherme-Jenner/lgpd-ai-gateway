FROM nginx:1.27-alpine

RUN apk add --no-cache openssl

COPY 15-selfsigned-cert.sh /docker-entrypoint.d/15-selfsigned-cert.sh
COPY nginx.conf.template /etc/nginx/templates/default.conf.template

RUN sed -i 's/\r$//' /docker-entrypoint.d/15-selfsigned-cert.sh /etc/nginx/templates/default.conf.template \
    && chmod +x /docker-entrypoint.d/15-selfsigned-cert.sh
