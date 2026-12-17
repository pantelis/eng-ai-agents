#!/bin/bash
# Harbor's dashboard and server, on this machine only.
#   harbor.sh add JOB...   fetch finished rayrun jobs and show their Harbor runs in the dashboard
#   harbor.sh start        start the server, its live dashboard and the dashboard of the cluster runs
#   harbor.sh stop         stop all three
# RAYRUN is the path of the rayrun tool, needed only by add.
set -euo pipefail
export HARBOR_TELEMETRY=0
HOME_DIR=${HARBOR_HOME:-$HOME/.local/share/harbor}
UVX=$(command -v uvx)
mkdir -p "$HOME_DIR/jobs" "$HOME_DIR/fetched" "$HOME_DIR/server"

# Run "harbor ARGS" as a user service that ends with the session. Arguments: service name, then ARGS.
service() {
  local name=$1; shift
  systemctl --user is-active -q "$name" && return
  systemd-run --user --quiet --collect --unit "$name" --working-directory "$HOME_DIR" \
    --setenv HARBOR_TELEMETRY=0 --setenv "PATH=$PATH" \
    "$UVX" --python 3.12 harbor==0.28.0 "$@"
}

case ${1:-} in
  add)
    shift
    for job in "$@"; do
      rm -rf "${HOME_DIR:?}/fetched/$job"
      "${RAYRUN:?set RAYRUN to the rayrun tool}" fetch "$job" --to "$HOME_DIR/fetched/$job"
      # a Harbor run is a folder with both lock.json and result.json whose parent is not such a folder
      find "$HOME_DIR/fetched/$job/outputs" -name lock.json -printf '%h\n' | while read -r run; do
        if [ -f "$run/result.json" ] && [ ! -f "$(dirname "$run")/lock.json" ]; then
          ln -sfn "$run" "$HOME_DIR/jobs/${job#*--}--$(basename "$(dirname "$run")")"
        fi
      done
    done
    ls "$HOME_DIR/jobs" ;;
  start)
    service harbor-server serve --host 127.0.0.1 --port 8390 --data-dir "$HOME_DIR/server"
    service harbor-live view --server http://127.0.0.1:8390 --host 127.0.0.1 --port 8391
    service harbor-dashboard view "$HOME_DIR/jobs" --jobs --host 127.0.0.1 --port 8392
    echo "cluster runs   http://127.0.0.1:8392"
    echo "live dashboard http://127.0.0.1:8391"
    echo "server         http://127.0.0.1:8390/docs" ;;
  stop) systemctl --user stop harbor-dashboard harbor-live harbor-server ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
