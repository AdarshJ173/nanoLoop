#!/usr/bin/env bash
# Fail-fast CUDA verification + auto-shutdown guard for a RunPod GPU pod.
#   bash experiments/gpu_boot.sh [MAX_HOURS=3.0] [IDLE_MINUTES=15]
# 1) Verifies CUDA in seconds; on any error the pod terminates itself (broken host -> no billing).
# 2) Starts a watchdog that terminates the pod after MAX_HOURS, or after IDLE_MINUTES with no nanoLoop job
#    running and an idle GPU. RunPod injects RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY into pods.
# The person driving the pod must still verify zero running pods from outside when done.
set -u
MAX_HOURS=${1:-3.0}
IDLE_MIN=${2:-15}

cat > /tmp/kill_pod.sh <<'KP'
#!/usr/bin/env bash
# Try every runpodctl syntax (v1 and v2), terminate first, stop as a last resort.
echo "[kill_pod] $(date -u +%FT%TZ) terminating $RUNPOD_POD_ID: $*" >> /tmp/gpu_boot.log
for c in "pod remove" "remove pod" "pod delete" "pod stop" "stop pod"; do
  runpodctl $c "$RUNPOD_POD_ID" >> /tmp/gpu_boot.log 2>&1 && exit 0
done
exit 1
KP
chmod +x /tmp/kill_pod.sh

command -v runpodctl >/dev/null || echo "[gpu_boot] WARNING: runpodctl not found; self-destruct unavailable" | tee -a /tmp/gpu_boot.log
nvidia-smi >/dev/null 2>&1 && timeout 60 python -c "import torch; assert torch.cuda.is_available(), 'NO CUDA'; \
x=torch.randn(256,256,device='cuda')@torch.randn(256,256,device='cuda'); torch.cuda.synchronize(); \
print('CUDA OK:', torch.cuda.get_device_name(0), torch.__version__)" || { /tmp/kill_pod.sh "CUDA check failed"; exit 1; }

cat > /tmp/watchdog.sh <<WD
#!/usr/bin/env bash
start=\$(date +%s); idle_since=\$(date +%s)
max_s=\$(python -c "print(int(float($MAX_HOURS)*3600))")
while true; do
  now=\$(date +%s)
  if [ \$((now-start)) -ge \$max_s ]; then /tmp/kill_pod.sh "max runtime ${MAX_HOURS}h"; exit 0; fi
  util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  if pgrep -f "run_speedrun|nanoloop" >/dev/null || [ "\${util:-0}" -gt 5 ]; then idle_since=\$now; fi
  if [ \$((now-idle_since)) -ge $((IDLE_MIN*60)) ]; then /tmp/kill_pod.sh "idle ${IDLE_MIN} min"; exit 0; fi
  sleep 30
done
WD
chmod +x /tmp/watchdog.sh
nohup setsid /tmp/watchdog.sh >/dev/null 2>&1 &
echo "[gpu_boot] watchdog started: max ${MAX_HOURS}h, idle ${IDLE_MIN}min" | tee -a /tmp/gpu_boot.log
