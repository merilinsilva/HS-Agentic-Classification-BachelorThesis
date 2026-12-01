# this file configures all settings that are shared across the experiments.
# any values should be modified here.
# the first execution creates a virtual environment and installs the packages from 
# requirements.txt. Reinstalling only happens if the requirements change.

# main model for runner comparison (pipeline vs. agent vs. full context)
MAIN_MODEL="gpt"

# models that are compared in the agent
AGENT_MODELS=("gpt" "deepseek" "kimi" "qwen")

# input condition used for the model comparison and the ablations.
# decided on dev - 02_dev_decisions.sh, then fixed here before gold
BEST_CONDITION="B"

# agent settings, decided on dev
MAX_STEPS=10
# "" means no workflow recommendation, --workflow is with
MAIN_WORKFLOW=""
ABLATION_WORKFLOW="--workflow"

# repetitions done per LLM system on the gold set for mean and std
REPS=3

# size of the stratified random sample (by HS4, seed 42) of the silver test set (~6400 rows)
SILVER_N=500

# materials processed in parallel per run. Lowered if limit is reached a lot
WORKERS=3

# the required pyton env
PYTHON_BIN="python3.12"
VENV="hs_class_venv"


# SETUP

# stop at error
set -euo pipefail
# run from root
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Log the script outputs
mkdir -p logs
SCRIPT_NAME="$(basename "$0" .sh)"
LOG="logs/${SCRIPT_NAME}_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

echo "=== $SCRIPT_NAME started $(date -Iseconds) ==="

## set up venv
if [ ! -d "$VENV" ]; then
    echo "Creating virtual environment $VENV with $PYTHON_BIN"
    "$PYTHON_BIN" -m venv "$VENV"
fi
source "$VENV/bin/activate"

#requirements.txt hashed for change tracking
REQ_HASH="$(shasum -a 256 requirements.txt | cut -d' ' -f1)"
if [ "$(cat "$VENV/.requirements.sha256" 2>/dev/null || true)" != "$REQ_HASH" ]; then
    echo "Installing packages from requirements.txt"
    pip install --upgrade pip
    pip install -r requirements.txt
    echo "$REQ_HASH" > "$VENV/.requirements.sha256"
else
    echo "Packages up to date"
fi

# Here some checks to see what is running and the settings
echo "python: $(python --version 2>&1)"
echo "settings: MAIN_MODEL=$MAIN_MODEL BEST_CONDITION=$BEST_CONDITION MAX_STEPS=$MAX_STEPS REPS=$REPS MAIN_WORKFLOW='$MAIN_WORKFLOW'"