# This file runs a smoke test with dev set
# It runs every model and every runner on 10 materials
# The goal is to see if the chain works and that the logs look sensible.
# Results are not reported.

source "$(dirname "$0")/00-config.sh"
N=10

python3 -m runners.knn --split dev --condition A --method majority --n $N
python3 -m runners.knn --split dev --condition A --method knn --n $N

for COND in A B C; do
    python3 -m runners.pipeline --split dev --condition $COND --model "$MAIN_MODEL" --n $N
    python3 -m runners.agent --split dev --condition $COND --model "$MAIN_MODEL" --n $N
done

# every agent model is run once to see if it calls tools and submit_decision correctly
for M in "${AGENT_MODELS[@]}"; do
    python3 -m runners.agent --split dev --condition A --model "$M" --n 3 --max-steps $MAX_STEPS || echo "!!! $M failed"
done

python3 -m runners.fullcontext --split dev --condition A --model "$MAIN_MODEL" --n 2

echo "- smoke dev test done -"

