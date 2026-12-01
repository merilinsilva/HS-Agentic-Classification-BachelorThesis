## this script runs the agent ablations on gold: workflow recommendation, web search, classification tips,
## and tips + similar_materials (kNN precedents from the SAP history)

source "$(dirname "$0")/00-config.sh"

for REP in $(seq 1 $REPS); do
    echo "-- repetition $REP of $REPS --"
    python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --max-steps $MAX_STEPS $ABLATION_WORKFLOW --workers $WORKERS
    python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --web --workers $WORKERS
    python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --tips --workers $WORKERS
    python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --knn  --workers $WORKERS
done

echo "-- gold workflow ablation done --"