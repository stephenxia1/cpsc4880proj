#!/bin/bash
# Start vLLM and MCP servers inside a job and stop them when it exits.
# Source after scripts/common.sh and resolve_envs; set LOG_DIR first.
#
# GPU nodes are shared, so every server gets a free port, and the job exports where it is:
# MOT_<ALIAS>_URL for each model and MOT_MCP_PORT for the tool server.

SERVER_PIDS=()
stop_servers() {
  for pid in "${SERVER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap stop_servers EXIT

free_port() {
  "$MOT_PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

# wait_http URL TIMEOUT_S PID NAME
wait_http() {
  local url=$1 timeout=$2 pid=$3 name=$4 waited=0
  until curl -sf "$url" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name exited during startup; see $LOG_DIR" >&2
      return 1
    fi
    if (( waited >= timeout )); then
      echo "$name not ready after ${timeout}s; see $LOG_DIR" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  echo "$name ready after ${waited}s"
}

# start_vllm ALIAS GPUS   (GPUS: one index, or a comma list to split the model across them)
start_vllm() {
  local alias=$1 gpus=$2 port pid
  local repo="${MODEL_REPO[$alias]:?unknown model alias $alias}"
  local tp; tp=$(awk -F, '{print NF}' <<< "$gpus")
  [ -n "${VLLM_BIN:-}" ] || { echo "conda env $MOT_VLLM_ENV not found; run scripts/setup/create_envs.sh" >&2; return 1; }
  port=$(free_port)
  # --served-model-name keeps the API model name equal to the repo id that mot/endpoints.py
  # sends. 40960 tokens matches DR Tulu's eval setup. Prefix caching (on by default) matters:
  # every agent turn resends the whole conversation so far.
  CUDA_VISIBLE_DEVICES=$gpus "$VLLM_BIN/vllm" serve "$repo" \
    --served-model-name "$repo" --host 127.0.0.1 --port "$port" --dtype auto \
    --max-model-len "${MOT_MAX_MODEL_LEN:-40960}" \
    --gpu-memory-utilization "${MOT_GPU_MEM_UTIL:-0.90}" \
    --tensor-parallel-size "$tp" \
    > "$LOG_DIR/vllm_${alias}.log" 2>&1 &
  pid=$!
  SERVER_PIDS+=("$pid")
  export "MOT_${alias^^}_URL=http://127.0.0.1:$port/v1"
  wait_http "http://127.0.0.1:$port/health" "${MOT_VLLM_STARTUP_S:-1500}" "$pid" "vLLM $alias (GPU $gpus)"
}

# start_mcp [upstream]
#   default:  mot.mcp_server (thread pool, non-expiring shared cache, S2 guard)
#   upstream: DR Tulu's server unmodified, with its own cache dir so its expiring entries and
#             cached Semantic Scholar errors stay out of the shared cache
start_mcp() {
  local port pid
  port=$(free_port)
  if [ "${1:-}" = upstream ]; then
    MCP_CACHE_DIR="$MOT_CACHE_DIR/mcp_upstream" "$MOT_PY" -m dr_agent.mcp_backend.main --port "$port" \
      > "$LOG_DIR/mcp.log" 2>&1 &
  else
    "$MOT_PY" -m mot.mcp_server --port "$port" > "$LOG_DIR/mcp.log" 2>&1 &
  fi
  pid=$!
  SERVER_PIDS+=("$pid")
  export MOT_MCP_PORT=$port
  wait_http "http://127.0.0.1:$port/health" 180 "$pid" "MCP tool server"
}

# Fail fast if the node cannot reach the tool APIs or a key is missing.
preflight() {
  [ -n "${MOT_SKIP_PREFLIGHT:-}" ] && return 0
  # Our configs use only Semantic Scholar (free key) and crawl4ai (no key). Add
  # SERPER_API_KEY / JINA_API_KEY here (MOT_REQUIRED_KEYS) if you switch a config to them.
  # The judges' OPENAI_API_KEY is needed only by the scoring job.
  local missing=()
  for key in ${MOT_REQUIRED_KEYS:-S2_API_KEY}; do
    [ -n "${!key:-}" ] || missing+=("$key")
  done
  if (( ${#missing[@]} )); then
    echo "Missing in .env: ${missing[*]}" >&2
    return 1
  fi
  if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 https://api.semanticscholar.org)" = "000" ]; then
    echo "This node cannot reach https://api.semanticscholar.org; the tools need outbound internet" >&2
    return 1
  fi
}
