#!/usr/bin/env bash
# Launch the kgbot NEW-ARCHITECTURE chatbot (turn() + agent loop).
#   ./chat2.sh                          # db=mydb, configured model
#   ./chat2.sh mydb                 # pick a db (must be approved first)
#   KGBOT_KG_MODE=pseudo ./chat2.sh     # use local pseudo backend
#   CHATBOT_ROLE=low ./chat2.sh         # stricter tier (0=low,1=med,2=high)
#
# Difference from chat.sh: this runs the Week 1-5 rewrite — single-turn
# agent loop, per-shape prompts, scoped schema_doc, deterministic
# context selection. Side-by-side with the old `chat` until validated.
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
export KGBOT_KG_MODE="${KGBOT_KG_MODE:-remote}"
exec python3 -m kgbot.cli chat2 "${1:-mydb}"
