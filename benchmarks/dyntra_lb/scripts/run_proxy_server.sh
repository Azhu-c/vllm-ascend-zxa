#!/bin/bash
python load_balance_proxy_server_example.py \
    --host "${HOST_IP:-127.0.0.1}" \
    --port "${PROXY_PORT:-8080}" \
    --prefiller-hosts "${HOST_IP:-127.0.0.1}" \
    --prefiller-ports "${PREFILL_PORT:-13700}" \
    --decoder-hosts "${HOST_IP:-127.0.0.1}" \
    --decoder-ports "${DECODER_PORT:-13701}" \
    --request-timeout "${PROXY_REQUEST_TIMEOUT:-1800}"
