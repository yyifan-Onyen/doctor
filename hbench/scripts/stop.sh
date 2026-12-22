#!/usr/bin/env bash
# Stop one hbench vLLM server started by serve.sh:  bash hbench/scripts/stop.sh NAME
# Only the pid recorded in <RAID>/tmp/hbench-logs/NAME.pid is touched, after checking that it belongs to this
# user and that its command line is the vLLM server for NAME; SIGTERM goes to that pid's own session/process
# group (serve.sh made it a session leader), which holds only the server and its engine workers.
set -euo pipefail
ROOT=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
name=${1:?usage: stop.sh NAME}
pidfile=$ROOT/tmp/hbench-logs/$name.pid
pid=$(cat "$pidfile")
[[ "$pid" =~ ^[0-9]+$ ]] || { echo "bad pid file" >&2; exit 2; }
if ! kill -0 "$pid" 2>/dev/null; then echo "pid $pid not running"; exit 0; fi
[[ "$(stat -c %U /proc/"$pid")" == "$(id -un)" ]] || { echo "pid $pid is not ours" >&2; exit 2; }
cmd=$(tr '\0' ' ' </proc/"$pid"/cmdline)
[[ "$cmd" == *vllm* && "$cmd" == *"--served-model-name $name "* ]] || { echo "pid $pid is not the $name server: $cmd" >&2; exit 2; }
[[ "$(ps -o sid= -p "$pid" | tr -d ' ')" == "$pid" ]] || { echo "pid $pid is not a session leader" >&2; exit 2; }
kill -TERM -- "-$pid"
echo "sent SIGTERM to process group $pid ($name)"
