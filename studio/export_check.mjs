#!/usr/bin/env node
/* studio/export_check.mjs —— 验证「界面导出 C++」的产物能编译进 pcml（pcml/include/pcml-single.h 单 TU 入口）
 *
 * 这个模块负责：把 emitCpp 的产物写成一个临时 TU，用 C++ 编译器做 -fsyntax-only。
 * 和 PCML_API_VERSION 哨兵配合：pcml API 变了而 codegen 没跟上时，这里会直接编译失败。
 *
 * 用法：
 *   node studio/export_check.mjs              # 用 $CXX（默认 c++）
 *   CXX=clang++ node studio/export_check.mjs
 */

import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as PC from './src/engine/index.js';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');  // pc-studio/
const { text, errors } = PC.emitCpp(PC.presetBasic([16, 64]), 'check');
if (errors.length) {
  console.error('图有错误，无法导出：');
  for (const e of errors) console.error('  ' + e.msg);
  process.exit(1);
}

const dir = mkdtempSync(join(tmpdir(), 'pc-studio-export-'));
writeFileSync(join(dir, 'model.hpp'), text);
writeFileSync(join(dir, 'tu.cpp'), `#include "model.hpp"
int main() {
    gen_check::Model m;
    gen_check::build(m);
    gen_check::init(m, 42);
    gen_check::step(m, 0);
    return 0;
}
`);

const cxx = process.env.CXX || 'c++';
try {
  execFileSync(cxx, ['-std=c++17', '-fsyntax-only', '-I', ROOT, '-I', dir, join(dir, 'tu.cpp')],
               { stdio: 'inherit' });
} catch (e) {
  console.error(`导出代码编译失败（${cxx}），说明 codegen 与 pcml（pcml-single.h 单 TU 入口）不同步`);
  process.exit(1);
}
console.log(`studio 导出代码通过编译检查（${cxx}，pcml API ≥4）`);
