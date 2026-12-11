#!/usr/bin/env bash
# Background runner for the routing API pass: generation, judging, scoring, calibration and evaluation.
# Resumable: every generation and label row is appended to its CSV as soon as it lands, so a rerun
# continues from the last row. Retries every 10 minutes for up to 8 hours if a step fails, re-reading
# .env each time. Usage: nohup scripts/run_routing_api.sh > /dev/null 2>&1 &     Log: logs/routing_api.log
cd "$(dirname "$0")/.."
LOG=logs/routing_api.log
for attempt in $(seq 1 48); do
  echo "=== attempt $attempt $(date -Is)" >> "$LOG"
  if python3 -m routing.cli run-all >> "$LOG" 2>&1; then
    echo "=== done $(date -Is)" >> "$LOG"
    exit 0
  fi
  echo "=== failed, retry in 600s" >> "$LOG"
  sleep 600
done
echo "=== gave up after 48 attempts" >> "$LOG"
exit 1
