#!/bin/bash
# Avvisa l'utente su Telegram a fine task (run server finito + analisi
# fatta) - serve perche' l'utente spesso non e' davanti alla chat.
# Uso: ./notify.sh "messaggio"
#
# Legge TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID da .env nella root del
# progetto (mai committato, vedi .gitignore - .env.example e' il
# template). Va lanciato in LOCALE (mai sul server condiviso: il token
# non deve mai finire li', un altro utente ci accede).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "notify.sh: manca $ENV_FILE (copia .env.example in .env e riempilo)" >&2
    exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

if [ -z "${TELEGRAM_BOT_TOKEN:-}" ] || [ -z "${TELEGRAM_CHAT_ID:-}" ]; then
    echo "notify.sh: TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID mancanti in .env" >&2
    exit 1
fi

MESSAGE="${1:-Task finita.}"

response=$(curl -s -o /dev/null -w "%{http_code}" \
    "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
    --data-urlencode "chat_id=${TELEGRAM_CHAT_ID}" \
    --data-urlencode "text=${MESSAGE}")

if [ "$response" != "200" ]; then
    echo "notify.sh: Telegram ha risposto HTTP $response (messaggio non inviato)" >&2
    exit 1
fi
