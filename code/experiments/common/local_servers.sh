# Shell helpers (source this file) for the local OpenAI-compatible model servers (hf_openai_server.py) used by the
# PatientSim and PatientsWithPersonality baselines.
#
#   start_server LOG PORT DEVICES MODEL SERVED_NAME MAX_BATCH MAX_BATCH_TOKENS
#   wait_ready PORT...        wait until every server answers /v1/models; abort if one exited
#   stop_servers              stop every server started by this shell
#
# SERVE_PY selects the Python interpreter of the servers (default: python). Servers listen on 127.0.0.1 only.

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVE_PY="${SERVE_PY:-python}"
SERVER_PIDS=()
SERVER_LOGS=()

start_server() {
  local logf=$1 port=$2 devices=$3 model=$4 name=$5 max_batch=$6 max_batch_tokens=$7
  echo "[serve] ${name} on GPU ${devices} port ${port} (log ${logf})"
  CUDA_VISIBLE_DEVICES="${devices}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${SERVE_PY}" -u \
    "${COMMON_DIR}/hf_openai_server.py" --model "${model}" --served-model-name "${name}" --port "${port}" \
    --max-batch "${max_batch}" --max-batch-tokens "${max_batch_tokens}" > "${logf}" 2>&1 &
  SERVER_PIDS+=("$!")
  SERVER_LOGS+=("${logf}")
}

wait_ready() {
  local port pid
  for port in "$@"; do
    until curl -sf "http://127.0.0.1:${port}/v1/models" > /dev/null; do
      for pid in "${SERVER_PIDS[@]}"; do
        kill -0 "${pid}" 2> /dev/null || { echo "[serve] a server exited; see ${SERVER_LOGS[*]}" >&2; stop_servers; exit 1; }
      done
      sleep 10
    done
    echo "[serve] ready on port ${port}"
  done
  # device_map=auto silently offloads layers to CPU when a GPU is too small; the runs assume no offload.
  if grep -aqiE 'offloaded to the cpu|meta device' "${SERVER_LOGS[@]}"; then
    echo "[serve] a model was offloaded to CPU; use more or larger GPUs" >&2
    stop_servers
    exit 1
  fi
}

stop_servers() {
  local pid
  for pid in "${SERVER_PIDS[@]}"; do kill "${pid}" 2> /dev/null || true; done
  for pid in "${SERVER_PIDS[@]}"; do wait "${pid}" 2> /dev/null || true; done
  SERVER_PIDS=()
  SERVER_LOGS=()
}

urls() {  # BASE_PORT COUNT [STEP] -> "http://127.0.0.1:PORT/v1 ..."
  local i step=${3:-1} out=()
  for ((i = 0; i < $2; i++)); do out+=("http://127.0.0.1:$(($1 + step * i))/v1"); done
  echo "${out[@]}"
}
