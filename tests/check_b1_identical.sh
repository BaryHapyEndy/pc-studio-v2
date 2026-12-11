#!/usr/bin/env bash
# S2 硬指标：pc_basic_batch（B=1）与 pc_basic 在 2000 步内的 stdout 必须逐字节相同。
# 用法：check_b1_identical.sh <pc_basic> <pc_basic_batch>
set -euo pipefail
old="$1"
new="$2"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
"$old" 2000 500 >"$tmp/a.txt"
"$new" 2000 500 >"$tmp/b.txt"
if cmp -s "$tmp/a.txt" "$tmp/b.txt"; then
  echo "pc_basic_batch B=1：与 pc_basic 逐字节相同（2000 步，含 arena 行） ok"
  exit 0
fi
echo "pc_basic_batch B=1：与 pc_basic 不一致 FAIL"
diff -u "$tmp/a.txt" "$tmp/b.txt" | head -20
exit 1
