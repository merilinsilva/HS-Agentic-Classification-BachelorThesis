## This script compares the base models on the agent and on the gold set --> gpt, deepseek, kimi
#### Settings will remain constant -> condition, prompts, tools
#### gpt from 05 is kept.
#### qwen is runs separately on a GPU.
source "$(dirname "$0")/00-config.sh"

for REP in $(seq 1 $REPS); do
    echo "-- repetition $REP of $REPS --"
    for M in "deepseek" "kimi"; do
        python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model "$M" --max-steps $MAX_STEPS $MAIN_WORKFLOW --workers $WORKERS
    done
done

echo "-- gold model-comparison done --"