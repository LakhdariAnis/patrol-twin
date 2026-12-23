# Sourced by the measuring scripts: watches the GPU memory from now on. print_gpu_peak prints the peak.
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }

before=$(gpu_used)
echo "Before the start: $before MB of GPU memory in use, laptop load $(cut -d' ' -f1 /proc/loadavg) on $(nproc) cores"
echo "Other programs on the GPU:"
nvidia-smi pmon -c 1 -s m | awk '!/^#/ && $2 != "-" {print "  " $0; n++} END {if (!n) print "  none"}'

samples=$(mktemp)
(while gpu_used; do sleep 1; done) >"$samples" 2>/dev/null &
sampler=$!
trap 'kill $sampler 2>/dev/null || true; rm -f "$samples"' EXIT

print_gpu_peak() {
  local peak
  peak=$(sort -n "$samples" | tail -1)
  echo "Peak GPU memory: $peak MB in total, $((peak - before)) MB more than before the start"
}
