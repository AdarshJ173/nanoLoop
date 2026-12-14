#!/usr/bin/env bash
# Fail-fast CUDA verification + auto-shutdown guard for a RunPod GPU pod.
#   bash experiments/gpu_boot.sh [MAX_HOURS=3.0] [IDLE_MINUTES=15]
# 1) Verifies CUDA in seconds; on any error the pod removes itself (broken host -> no billing).
# 2) Starts a watchdog that removes the pod after MAX_HOURS, or after IDLE_MINUTES with no nanoLoop job
#    running and an idle GPU. RunPod injects RUNPOD_POD_ID (and a pod-scoped RUNPOD_API_KEY) into pods.
set -u
MAX_HOURS=${1:-3.0}
IDLE_MIN=${2:-15}

kill_pod() {
  echo "[gpu_boot] removing pod $RUNPOD_POD_ID: $1" | tee -a /tmp/gpu_boot.log
  runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
}

python -c "import torch; assert torch.cuda.is_available(), 'NO CUDA'; x=torch.randn(64,64,device='cuda')@torch.randn(64,64,device='cuda'); print('CUDA OK:', torch.cuda.get_device_name(0))" || { runpodctl remove pod "$RUNPOD_POD_ID"; exit 1; }

cat > /tmp/watchdog.sh <<WD
#!/usr/bin/env bash
start=\$(date +%s); idle_since=\$(date +%s)
max_s=\$(python -c "print(int(float($MAX_HOURS)*3600))")
while true; do
  now=\$(date +%s)
  if [ \$((now-start)) -ge \$max_s ]; then
    echo "[watchdog] max runtime reached" >> /tmp/gpu_boot.log
    runpodctl remove pod "\$RUNPOD_POD_ID" || runpodctl stop pod "\$RUNPOD_POD_ID"; exit 0
  fi
  util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  if pgrep -f "run_speedrun|nanoloop" >/dev/null || [ "\${util:-0}" -gt 5 ]; then idle_since=\$now; fi
  if [ \$((now-idle_since)) -ge $((IDLE_MIN*60)) ]; then
    echo "[watchdog] idle for $IDLE_MIN min" >> /tmp/gpu_boot.log
    runpodctl remove pod "\$RUNPOD_POD_ID" || runpodctl stop pod "\$RUNPOD_POD_ID"; exit 0
  fi
  sleep 30
done
WD
chmod +x /tmp/watchdog.sh
nohup /tmp/watchdog.sh >/dev/null 2>&1 &
echo "[gpu_boot] watchdog started: max ${MAX_HOURS}h, idle ${IDLE_MIN}min (pid $!)" | tee -a /tmp/gpu_boot.log
