
source "$(dirname "$0")/00-config.sh"

echo "-- repetition 3 of $REPS --"
for COND in B C; do
    python3 -m runners.pipeline --split gold --condition $COND --model "$MAIN_MODEL" --workers $WORKERS
    python3 -m runners.agent --split gold --condition $COND --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --workers $WORKERS
done
# full context on best condition
python3 -m runners.fullcontext --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --workers $WORKERS


echo "-- gold runners rep 3 done --"