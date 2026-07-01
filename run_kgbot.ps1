# run_kgbot.ps1 — launch a retrieval kgbot over one of the materialized KGs.
#
#   .\run_kgbot.ps1 ibm_aml chat              # interactive chat REPL
#   .\run_kgbot.ps1 paysim  chat
#   .\run_kgbot.ps1 ibm_aml ask "how many accounts are fraud?"
#
# Prereq: Docker Postgres container 'payflow-pg' is up on 5435 (the KGs live in
# ibm_aml_kg.akg_ibm_aml and paysim_kg.akg_paysim).

param(
    [Parameter(Mandatory=$true)][ValidateSet("ibm_aml","paysim")] [string]$Db,
    [Parameter(Mandatory=$true)][ValidateSet("chat","ask","doctor")] [string]$Action,
    [string]$Question = ""
)

$repo = $PSScriptRoot
$env:PYTHONUTF8           = "1"
$env:PYTHONPATH           = "$repo\kgbot"
$env:KGBOT_KG_MODE        = "remote"
$env:KGBOT_REMOTE_URL     = "postgresql://postgres@127.0.0.1:5435/${Db}_kg"
# Configure your OpenAI-compatible LLM endpoint + key in the environment first
# (NEVER commit the key):
#   $env:PAYFLOW_LLM_API_KEY  = "<your-glm-or-openai-compatible-key>"
#   $env:PAYFLOW_LLM_BASE_URL = "https://api.z.ai/api/coding/paas/v4"   # optional
$env:KGBOT_LLM_BASE_URL   = if ($env:PAYFLOW_LLM_BASE_URL) { $env:PAYFLOW_LLM_BASE_URL } else { "https://api.z.ai/api/coding/paas/v4" }
$env:KGBOT_LLM_API_KEY    = $env:PAYFLOW_LLM_API_KEY
$env:KGBOT_MODEL          = "glm-5.2"
$env:KGBOT_CLASSIFIER_MODEL = "glm-5.2"
$env:KGBOT_CARD_SEARCH    = "lexical"   # no embedder needed

Push-Location $repo
switch ($Action) {
    "chat"   { uv run python -m kgbot.cli chat $Db }
    "ask"    { uv run python -m kgbot.cli troubleshoot $Db --ask $Question --tier 2 }
    "doctor" { uv run python -m kgbot.cli doctor }
}
Pop-Location
