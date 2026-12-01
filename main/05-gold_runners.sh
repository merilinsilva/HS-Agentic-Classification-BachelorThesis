## This script executes the runners on the gold set with the main gpt model
# so: pipeline vs agent vs full context --> conditions A, B, C
# Goal: --> how much information is needed? --> does agentic control improve performance --> nomenclature in-context or better as tools

source "$(dirname "$0")/00-config.sh"

for REP in $(seq 1 $REPS); do
    echo "-- repetition $REP of $REPS --"
    for COND in A B C; do
        python3 -m runners.pipeline --split gold --condition $COND --model "$MAIN_MODEL" --workers $WORKERS
        python3 -m runners.agent --split gold --condition $COND --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --workers $WORKERS
    done
    # full context on best condition
    python3 -m runners.fullcontext --split gold --condition "$BEST_CONDITION" --model "$MAIN_MODEL" --workers $WORKERS
done

echo "-- gold runners done --"