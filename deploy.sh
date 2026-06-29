#!/bin/bash
# Update the live forecast page with latest results from predictions_log.csv
# Usage: ./deploy.sh
# Or after logging a result: python3 08_log_result.py "Home" "Away" 2 1 && ./deploy.sh

set -e
cd "$(dirname "$0")"

echo "Building page from predictions_log.csv..."
python3 build_page.py

echo "Deploying to Vercel..."
DEPLOY_OUTPUT=$(vercel deploy public/ --prod --yes 2>&1)
echo "$DEPLOY_OUTPUT" | tail -5

# Re-point alias to new deployment (alias can get stale between deploys)
LATEST_URL=$(echo "$DEPLOY_OUTPUT" | grep "Production:" | tail -1 | awk '{print $2}')
if [ -n "$LATEST_URL" ]; then
  vercel alias "$LATEST_URL" ko-forecast-wc2026.vercel.app 2>&1 | tail -1
fi

echo ""
echo "Live: https://ko-forecast-wc2026.vercel.app"
