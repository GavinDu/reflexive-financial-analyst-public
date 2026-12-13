#!/usr/bin/env bash
set -euo pipefail

untrusted_env=(
  PYTEST_ADDOPTS PYTEST_PLUGINS PYTEST_DISABLE_PLUGIN_AUTOLOAD
  PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONWARNINGS
  GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_CONFIG_COUNT
  GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM GIT_CONFIG_PARAMETERS
)
for name in "${untrusted_env[@]}"; do
  if [[ -n "${!name:-}" ]]; then
    echo "untrusted test/git environment override: ${name}" >&2
    exit 2
  fi
done

export RFA_OFFLINE=1
export RFA_E2E=1
export RFA_LIVE_DATA_DISABLED=1
export RFA_ALLOW_NETWORK=0

if ! command -v sudo >/dev/null 2>&1; then
  echo "sudo is required to enforce OS-level offline E2E isolation" >&2
  exit 2
fi
for tool in unshare setpriv; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "${tool} is required; refusing a Python-only offline claim" >&2
    exit 2
  fi
done

if [[ "${1:-}" == "--" ]]; then
  shift
  if [[ "$#" -eq 0 ]]; then
    echo "offline command passthrough requires a command after --" >&2
    exit 2
  fi
  command_argv=("$@")
else
  command_argv=(rfa-e2e "$@")
fi

# OS-level isolation: the command runs in a fresh network namespace whose
# only interface is a downed loopback, so every IPv4/IPv6 connection,
# including loopback, fails exactly as the former host-wide OUTPUT REJECT
# rules did. Unlike host-wide iptables rules, the namespace leaves the CI
# runner's own control-plane connection untouched, so long suites can report
# step progress, honour timeouts and upload evidence. Privileges are dropped
# back to the invoking user before the command starts.
uid="$(id -u)"
gid="$(id -g)"
echo "RFA_E2E_NETWORK_GUARD: entering isolated network namespace" >&2
exec sudo -n --preserve-env env "PATH=${PATH}" "HOME=${HOME}" \
  unshare --net -- \
  setpriv --reuid="${uid}" --regid="${gid}" --init-groups -- \
  bash -c '
    if python3 - <<"PY" 2>/dev/null
import socket
for family, address in ((socket.AF_INET, ("1.1.1.1", 443)), (socket.AF_INET6, ("2606:4700:4700::1111", 443))):
    try:
        socket.socket(family, socket.SOCK_STREAM).connect(address)
    except OSError:
        continue
    raise SystemExit(0)
raise SystemExit(1)
PY
    then
      echo "RFA_E2E_NETWORK_GUARD: egress still reachable inside namespace" >&2
      exit 2
    fi
    echo "RFA_E2E_NETWORK_GUARD: egress blocked; starting offline command" >&2
    exec "$@"
  ' rfa-offline "${command_argv[@]}"
