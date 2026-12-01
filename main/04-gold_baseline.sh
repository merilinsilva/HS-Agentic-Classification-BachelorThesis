# This script runs baselines on gold so the knn
# It checks if a LLM is even needed. The LLM settings should beat this

source "$(dirname "$0")/00-config.sh"

python3 -m runners.knn --split gold --condition A --method majority # most frequent code
for COND in A B C; do
    python3 -m runners.knn --split gold --condition $COND --method knn # Weidmann history, grouped
done
python3 -m runners.knn --split gold --condition "$BEST_CONDITION" --method nomenclature # HS text similarity only

echo "-- gold baselines done --"