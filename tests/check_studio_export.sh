#!/usr/bin/env bash
# tests/check_studio_export.sh —— 编辑器「导出 C++」对 pcml（pcml/include/pcml-single.h 单 TU 入口）的编译期契约。
# 没有 node 时返回 77（ctest 记为 skip）。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if ! command -v node >/dev/null 2>&1; then
  echo "SKIP: node 未安装（前端导出检查需要 node ≥20）"
  exit 77
fi
cd "$ROOT" || exit 1
exec node studio/export_check.mjs
