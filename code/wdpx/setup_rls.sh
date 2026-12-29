#!/usr/bin/env bash
# Download and build RLS (Liu et al., INFORMS J. Computing 2026) with a configurable time limit.
# Run once per machine in code/wdpx/:   bash setup_rls.sh
# (PU1 and PU3 share the filesystem: run it on one machine, wait until it finishes, then on the
#  other; each produces its own binary RLS/Code/RLS_<arch>)
# Needs g++ (C++17) and Boost headers.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d RLS ]; then
  git clone https://github.com/INFORMSJoC/2025.1203.git RLS
  git -C RLS checkout --detach cd01daf
fi
cd RLS/Code
# the search time limit is hard-coded to 30 s; read it from RLS_TIME instead
if ! grep -q 'RLS_TIME' Graph.cpp; then
  sed -i 's/int run_time_seconds = 30;/int run_time_seconds = getenv("RLS_TIME") ? atoi(getenv("RLS_TIME")) : 30;/' Graph.cpp
  sed -i '1i #include <cstdlib>' Graph.cpp
fi
n=$(grep -c 'getenv("RLS_TIME")' Graph.cpp || true)
if [ "$n" -lt 1 ]; then
  echo "patch failed: 'int run_time_seconds = 30;' not found in Graph.cpp" >&2
  exit 1
fi
echo "time limit patched at $n place(s)"
make clean >/dev/null 2>&1 || true
make
mv RLS "RLS_$(uname -m)"
ls -l "RLS_$(uname -m)"
