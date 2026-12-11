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
if ! command -v iptables >/dev/null 2>&1 || ! command -v ip6tables >/dev/null 2>&1; then
  echo "iptables and ip6tables are required; refusing a Python-only offline claim" >&2
  exit 2
fi

cleanup() {
  sudo -n iptables -w 5 -D OUTPUT -j REJECT 2>/dev/null || true
  sudo -n ip6tables -w 5 -D OUTPUT -j REJECT 2>/dev/null || true
}
trap cleanup EXIT

echo "RFA_E2E_NETWORK_GUARD: applying IPv4 egress block" >&2
if ! sudo -n iptables -w 5 -I OUTPUT 1 -j REJECT; then
  echo "RFA_E2E_NETWORK_GUARD: failed to acquire IPv4 xtables lock within 5 seconds" >&2
  exit 2
fi
echo "RFA_E2E_NETWORK_GUARD: IPv4 egress block active" >&2
echo "RFA_E2E_NETWORK_GUARD: applying IPv6 egress block" >&2
if ! sudo -n ip6tables -w 5 -I OUTPUT 1 -j REJECT; then
  echo "RFA_E2E_NETWORK_GUARD: failed to acquire IPv6 xtables lock within 5 seconds" >&2
  exit 2
fi
echo "RFA_E2E_NETWORK_GUARD: IPv6 egress block active" >&2
echo "RFA_E2E_NETWORK_GUARD: starting offline command" >&2

if [[ "${1:-}" == "--" ]]; then
  shift
  if [[ "$#" -eq 0 ]]; then
    echo "offline command passthrough requires a command after --" >&2
    exit 2
  fi
  "$@"
else
  rfa-e2e "$@"
fi
