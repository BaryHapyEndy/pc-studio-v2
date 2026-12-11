# studio/ —— 图形编辑器的源码

这里只放**开发用**的东西。用户实际打开的是仓库根目录的 `pc-studio.html`（单文件，双击即开）。

```
studio/
├── index.html          开发入口（ES module，需要 http 打开）
├── styles/             CSS，按用途拆开，index.css 负责 @import
├── src/
│   ├── engine/         纯逻辑：图 → Op[] → arena → 运行 / 导出 C++
│   ├── ui/             界面：状态、渲染、交互、文件、运行
│   └── dev/            #demo / #selftest 这类调试入口
├── test/               引擎冒烟测试（node --test）
├── build.mjs           把 src/ + styles/ 打成单文件
├── import-drawing.mjs  把一张导出的图纸变成内置示例（写 src/engine/drawings.js）
├── emit_model.mjs      重新生成 gen/model.hpp（= 界面里的「导出 C++」）
└── dump_js.mjs         与 C++ 对数用的脚本
```

## 三条命令

```bash
# 1. 开发时用 http 打开（file:// 下浏览器会拒绝 ES module）
python3 -m http.server 8000 --directory studio
open http://127.0.0.1:8000/

# 2. 改了代码之后重新打成单文件（产出仓库根目录的 pc-studio.html）
node studio/build.mjs

# 3. 跑测试 / 与 C++ 对数
node --test "studio/test/*.test.mjs"
node studio/dump_js.mjs 2000 500      # 与 ./build/pc_basic 2000 500 对照

# 4. 换内置示例图纸（「文件 → 示例图纸」里那几张）
node studio/import-drawing.mjs ~/Downloads/drawing1.json   # 只留这一张
node studio/import-drawing.mjs another.json --append       # 往后追加
node studio/build.mjs                                      # 重新打包才生效
```

改完图想同步 C++ 侧：`node studio/emit_model.mjs` 会重写 `gen/model.hpp`，再 `./build.sh` 即可。

`import-drawing.mjs` 只做一件事：把图纸 JSON 原样写进 `src/engine/drawings.js`（纯数据模块）。
所以示例图纸不依赖外部文件，打包成单文件后照样能用；`drawings.js` 是生成物，不要手改。

## 与 pcml 引擎的版本契约（导出走 `pcml/include/pcml-single.h` 单 TU 入口）

`pc-studio/pcml/`（独立库，2026-12-11 提炼自本目录）已演进到 S4（batch、`reserve→alloc→run`
生命周期、kernel 变体/backend），而图形编辑器仍是**单样本、演示算子集**。两边由三条机制绑定，
避免静默漂移：GUI「导出 C++」固定 include `pcml/include/pcml-single.h`（单 TU 入口）；
`emitCpp` 也支持传 `{ include: 'pcml.h' }`，`studio/emit_model.mjs` 用它重生成 `gen/model.hpp`。

1. **API 哨兵**：`pcml/include/pcml.h` 顶部 `#define PCML_API_VERSION 4`；`emitCpp` 生成的代码带
   `static_assert(PCML_API_VERSION >= 4, ...)`。引擎 API 升级而 codegen 没跟上时，旧导出代码
   **编译失败**，不会悄悄跑出另一组数。
2. **S2 生命周期**：导出的 `build()` 末尾是 `pr.reserve(64, true); pr.alloc();`（不再是 `plan()`）；
   要接外部 buffer 就把这两行换成 `pr.bind(mem, bytes)`。
3. **编译检查**：`node studio/export_check.mjs` 把一份导出产物写进临时 TU 做
   `c++ -std=c++17 -fsyntax-only`；`ctest` 里的 `studio_export_check` 自动跑它（缺 node 时 skip）。

编辑器**不覆盖**（有意为之，不是待办）：

- batch 维（B>1）：界面一张图 = 一个样本；批量语义属于引擎/研究侧。
- S3 研究算子：`ROW_BROADCAST / CONCAT / SHIFT / P_UPDATE / DIV / RECIP / SIGMOID / D2_TANH`
  与 `TANH_FAST` 变体。它们服务 `pcnet/studio_export.py` 的导出，不在演示调色板里；
  真要画它们，需要先在 `program.js` 里定义语义，否则只是画了个不能跑的节点。
- kernel 变体 / backend 选择：界面固定 exact 语义。

**加一个新算子要动五处**：`library.js`（调色板与端口）、`program.js`（`_push` 形状检查 +
`execOp`）、`lower.js`（语义图 → op）、`codegen.js`（导出 C++）、`test/engine.test.mjs`（回归）。
若同时要进 C++ 引擎，落点见 `pc-studio/README.md` 的分层注记（types → kernels → runtime → program）。

## 打包器在做什么

`build.mjs` 不引任何依赖，只做两件事：

1. **CSS**：顺着 `@import` 递归读，合成一个 `<style>`；
2. **JS**：顺着 `import` 递归读，拓扑排序后去掉 `import` / `export` 关键字，合成一个 IIFE。

所以 `src/` 里必须遵守这几条（违反会直接报错）：

- 只用具名导入导出：`import { a, b } from './x.js'`、`export function a() {}`、`export const b = 1`
- 不用 `export default`、`export * from`、动态 `import()`
- 不出现名为 `module` / `exports` / `require` 的变量

这么做的原因：发行物必须是**一个能被 `file://` 直接打开的文件**。`type="module"` 在 `file://` 下过不了 CORS，
所以要有一个"开发用模块、发布用单文件"的双轨，而 `pc-studio.html` 永远是构建产物，不要手改。

## 改东西时先看哪里

| 想改 | 去哪 |
|---|---|
| 颜色、字号、间距 | `styles/tokens.css`（色板）然后对应的 `layout/nodes/panels.css` |
| 某个算子怎么展开成 Op | `src/engine/lower.js` |
| 组件库里有哪些组件、端口叫什么 | `src/engine/library.js` |
| 导出的 C++ 长什么样 | `src/engine/codegen.js` |
| 鼠标/键盘行为 | `src/ui/interaction.js` |
| 节点长什么样 | `src/ui/geometry.js`（尺寸与端口位置）+ `src/ui/render.js`（DOM） |
| 训练循环、曲线、监视格 | `src/ui/runner.js`、`src/ui/monitor.js` |
| 保存/加载/导出 | `src/ui/file-io.js` |
| 内置示例图纸 | `src/engine/drawings.js`（由 `import-drawing.mjs` 生成） |
