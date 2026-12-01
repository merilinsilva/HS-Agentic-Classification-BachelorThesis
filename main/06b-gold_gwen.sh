## This script runs qwen on gold, which needs a running llama.cpp server with Qwen
# and QWEN_LOCAL_URL in .env pointing to it.

source "$(dirname "$0")/00-config.sh"

# it should stop early if the Qwen server is not reachable
python3 - <<'PY'
import os, sys, requests
from dotenv import load_dotenv; load_dotenv(".env")
url = os.environ["QWEN_LOCAL_URL"].rstrip("/") + "/models"
try:
    requests.get(url, timeout=20).raise_for_status(); print("Qwen server reachable:", url)
except Exception as e:
    sys.exit(f"Qwen server NOT reachable at {url}: {e}")
PY

for REP in $(seq 1 $REPS); do
    echo "-- repetition $REP of $REPS --"
    python3 -m runners.agent --split gold --condition "$BEST_CONDITION" --model qwen --max-steps $MAX_STEPS $MAIN_WORKFLOW
done

echo "-- gold qwen done --"