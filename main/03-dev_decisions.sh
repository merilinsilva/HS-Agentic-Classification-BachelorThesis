# this script runs everything on dev to decide on:
# - best condition A, B, C
# - max steps
# - main workflow, with or without

source "$(dirname "$0")/00-config.sh"
# dev subset
N=60

for COND in A B C; do
    python3 -m runners.pipeline --split dev --condition $COND --model "$MAIN_MODEL" --n $N
    python3 -m runners.agent --split dev --condition $COND --model "$MAIN_MODEL" --n $N --max-steps $MAX_STEPS
    python3 -m runners.agent --split dev --condition $COND --model "$MAIN_MODEL" --n $N --max-steps $MAX_STEPS --workflow
done

# check if rewrite step helps in pipeline search -- recall@k with and without
python3 -m runners.pipeline --split dev --condition B --model "$MAIN_MODEL" --n $N --no-rewrite

python3 -m evaluation.evaluate --split dev --name dev_decisions --no-qualitative

echo "-- dev decision done, adapt settings and commit --"
