#!/bin/bash
# Watchdog for a run on the AWS box. Prints one status line per minute and exits
# with an ALERT line on: crash/traceback, no new step for 3 min, GPU idle, or DONE.
# usage: bash watch.sh IP RUN_NAME   (IP from aws/launch.sh; boxes get a new IP on every start)
IP=${1:?usage: watch.sh IP RUN_NAME}; K=~/.ssh/bismuth-render.pem; RUN=${2:?usage: watch.sh IP RUN_NAME}
last=""; same=0
while true; do
  s=$(ssh -i $K -o ConnectTimeout=10 ubuntu@$IP "cd ~/ud; alive=\$(pgrep -f 'python attack.py' >/dev/null && echo up || echo down); \
    gpu=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits); \
    st=\$(grep -E '^step' $RUN.log | tail -1); \
    err=\$(grep -E 'Traceback|Error|agent nan|whisper nan' $RUN.log | grep -v Warning | tail -1); \
    done_=\$(grep -c '^DONE' $RUN.log); echo \"\$alive|\$gpu|\$st|\$err|\$done_\"" 2>&1)
  IFS='|' read -r alive gpu st err done_ <<< "$s"
  echo "$(date +%H:%M) proc=$alive gpu=${gpu}% $st"
  [ "$done_" = "1" ] && { echo "ALERT: $RUN finished"; exit 0; }
  [ -n "$err" ] && { echo "ALERT: error in log: $err"; exit 1; }
  [ "$alive" = "down" ] && { echo "ALERT: process died without DONE"; exit 1; }
  [ "$st" = "$last" ] && same=$((same+1)) || same=0
  [ $same -ge 3 ] && { echo "ALERT: no progress for 3 min"; exit 1; }
  [ "${gpu:-0}" -lt 5 ] 2>/dev/null && echo "  warn: GPU idle"
  last=$st; sleep 60
done
