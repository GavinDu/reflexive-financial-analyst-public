#!/usr/bin/env bash
set -euo pipefail

if ! command -v sudo >/dev/null 2>&1; then
  echo "sudo is required to enforce OS-level offline E2E isolation" >&2
  exit 2
fi
if ! command -v iptables >/dev/null 2>&1 || ! command -v ip6tables >/dev/null 2>&1; then
  echo "iptables and ip6tables are required; refusing a Python-only offline claim" >&2
  exit 2
fi

cleanup() {
  sudo iptables -w -D OUTPUT -j REJECT 2>/dev/null || true
  sudo ip6tables -w -D OUTPUT -j REJECT 2>/dev/null || true
}
trap cleanup EXIT

sudo iptables -w -I OUTPUT 1 -j REJECT
sudo ip6tables -w -I OUTPUT 1 -j REJECT
rfa-e2e "$@"
