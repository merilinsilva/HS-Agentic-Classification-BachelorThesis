# This script uses the silver test set to check if the system reproduces the codes
# that are currently in SAP. There the label is the plant consensus (Most Common Code), so accuracy
# is reproduction rate, not correctness

source "$(dirname "$0")/00-config.sh"

python3 -m runners.knn --split test --sample $SILVER_N --condition "$BEST_CONDITION" --method majority
python3 -m runners.knn --split test --sample $SILVER_N --condition "$BEST_CONDITION" --method knn

for COND in A B C; do
        python3 -m runners.pipeline --split test --sample $SILVER_N --condition $COND --model "$MAIN_MODEL" --workers $WORKERS
        python3 -m runners.agent --split test --sample $SILVER_N --condition $COND --model "$MAIN_MODEL" --max-steps $MAX_STEPS $MAIN_WORKFLOW --workers $WORKERS
done

echo "-- silver runs done --"