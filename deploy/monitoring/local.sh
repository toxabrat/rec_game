#!/bin/bash
# Optional macOS launcher. Compose manages the same services in containers.
set -euo pipefail
cd "$(dirname "$0")/../.."
config="$PWD/deploy/monitoring"
data="$PWD/var/monitoring"
export PATH="$data/bin:$PATH"
for binary in prometheus promtool blackbox_exporter grafana; do
  command -v "$binary" >/dev/null || { echo "Missing $binary: see README.md" >&2; exit 1; }
done
mkdir -p "$data/grafana/plugins" "$data/prometheus"
promtool check config "$config/prometheus/prometheus.yml"
blackbox_exporter --config.file="$config/blackbox.yml" --config.check
export GF_PATHS_DATA="$data/grafana" GF_PATHS_LOGS="$data/grafana/logs"
export GF_PATHS_PLUGINS="$data/grafana/plugins" GF_PATHS_PROVISIONING="$config/grafana/provisioning"
export GF_SERVER_HTTP_ADDR=127.0.0.1 GF_SERVER_HTTP_PORT=9071
export PLAYDECK_DASHBOARDS="$config/grafana/dashboards" PROMETHEUS_URL=http://127.0.0.1:9090
home="${GRAFANA_HOME:-$(brew --prefix grafana)/share/grafana}"

pids=()
stop() {
  trap - EXIT INT TERM
  kill "${pids[@]}" 2>/dev/null || true
  wait || true
}
trap stop EXIT
trap 'exit 130' INT TERM
blackbox_exporter --config.file="$config/blackbox.yml" --web.listen-address=127.0.0.1:9115 &
pids+=("$!")
prometheus --config.file="$config/prometheus/prometheus.yml" --storage.tsdb.path="$data/prometheus" \
  --web.listen-address=127.0.0.1:9090 &
pids+=("$!")
grafana server --homepath "$home" --config "$config/grafana/grafana.ini" &
pids+=("$!")
echo "Grafana: http://127.0.0.1:9071/"
wait "$!"
