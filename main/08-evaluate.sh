## This script runs the evaluates the results run on gold.
# It creates one results folder per research question, each with only the systems that that question compares
# The system names are: mode|model|condition|[workflow]

source "$(dirname "$0")/00-config.sh"
C="$BEST_CONDITION"
WF_MAIN=""; WF_ABL="|workflow"
[ -n "$MAIN_WORKFLOW" ] && { WF_MAIN="|workflow"; WF_ABL=""; }

# everything at once -- all tables, the qualitative error sheet
python3 -m evaluation.evaluate --split gold --name gold_all

# RQ1: does more information help --> A vs B vs C, pipeline vs agent
python3 -m evaluation.evaluate --split gold --name rq1_information --no-qualitative --compare \
    "pipeline|$MAIN_MODEL|A" "pipeline|$MAIN_MODEL|B" "pipeline|$MAIN_MODEL|C" \
    "agent|$MAIN_MODEL|A$WF_MAIN" "agent|$MAIN_MODEL|B$WF_MAIN" "agent|$MAIN_MODEL|C$WF_MAIN"

# RQ2: runners: baseline vs. pipeline vs. agent vs. full context
python3 -m evaluation.evaluate --split gold --name rq2_runners --no-qualitative --compare \
    "baseline|majority|A" "baseline|knn|$C" "pipeline|$MAIN_MODEL|$C" \
    "agent|$MAIN_MODEL|$C$WF_MAIN" "fullcontext|$MAIN_MODEL|$C"

# RQ3: agent with different models
python3 -m evaluation.evaluate --split gold --name rq3_models --no-qualitative --compare \
    "agent|gpt|$C$WF_MAIN" "agent|deepseek|$C$WF_MAIN" "agent|kimi|$C$WF_MAIN" "agent|qwen|$C$WF_MAIN"

# Ablation to see if a recommended workflow should be added to the system prompt of the agent
python3 -m evaluation.evaluate --split gold --name abl_workflow --no-qualitative --compare \
    "agent|$MAIN_MODEL|$C$WF_MAIN" "agent|$MAIN_MODEL|$C$WF_ABL"

# Does the system reproduce SAP?
python3 -m evaluation.evaluate --split test --name reproduce_sap --no-qualitative

# Evaluate if web search is beneficial
python3 -m evaluation.evaluate --split gold --name abl_web --no-qualitative --compare \
    "agent|$MAIN_MODEL|$C$WF_MAIN" "agent|$MAIN_MODEL|$C$WF_MAIN|web"

# Check if specific classification tips help
python3 -m evaluation.evaluate --split gold --name abl_tips --no-qualitative --compare \
    "agent|$MAIN_MODEL|$C$WF_MAIN" "agent|$MAIN_MODEL|$C$WF_MAIN|tips"

# Check if the kNN precedents (similar_materials tool) help the main agent
# (paired comparison against the main configuration, like the other ablations)
python3 -m evaluation.evaluate --split gold --name abl_knn --no-qualitative --compare \
    "agent|$MAIN_MODEL|$C$WF_MAIN" "agent|$MAIN_MODEL|$C$WF_MAIN|knn"

echo "-- evaluation done results found in results/ --"