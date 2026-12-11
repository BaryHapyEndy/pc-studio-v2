#!/usr/bin/env bash
# tests/check_p4e_parity.sh —— S5：把研究侧的 p4e 端到端 parity 纳入 ctest。
#
# 用法：check_p4e_parity.sh [--opset=row]
# 退出码：0 = ok；1 = parity 失败；77 = 环境缺 python3/numpy（ctest 记为 skip）。
#
# 只读运行研究侧脚本（生成物落在 experiments/results/），不修改研究侧源码。
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
if ! "$PY" - <<'EOF' >/dev/null 2>&1
import numpy  # noqa: F401
EOF
then
  echo "SKIP: python3/numpy 不可用"
  exit 77
fi

out="$("$PY" -m experiments.p4e_export "$@" 2>&1)"
rc=$?
echo "$out" | tail -40
if [ "$rc" -ne 0 ]; then
  echo "p4e parity: 脚本退出码 $rc"
  exit 1
fi
if echo "$out" | grep -q '"ok": true'; then
  echo "p4e parity ok ($*)"
  exit 0
fi
echo "p4e parity: 未找到 ok=true"
exit 1
