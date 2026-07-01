#!/usr/bin/env bash
# Launch the kgbot terminal chatbot.
#   ./chat.sh                 # db=mydb, configured shared NVFP4 model
#   ./chat.sh mydb        # pick a db (must be approved first)
#   KGBOT_LLM_BASE_URL=http://127.0.0.1:8001/v1 ./chat.sh
#   CHATBOT_ROLE=low ./chat.sh   # try a stricter tier (0=low,1=med,2=high)
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
# default to the real KG (friend's local Postgres). Override with KGBOT_KG_MODE=pseudo.
export KGBOT_KG_MODE="${KGBOT_KG_MODE:-remote}"
exec python3 -m kgbot.cli chat "${1:-mydb}"
