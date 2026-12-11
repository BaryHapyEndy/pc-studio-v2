# legacy/ —— v1 算子链归档（2026-12-10 起只读冻结）

本目录收纳 pc-studio **已不再维护**的 v1 算子层及其生成链，原位置清空。当前主线是 v2，已提炼为独立库：
`../pcml/`（`pcml.h` 门面；26 个算子、batch / 相位 / 区间着色内存规划 / backend 接口）。

整理过程与回归证据见 [`../../docs/pc-studio-整理记录-2026-12-10.md`](../../docs/pc-studio-整理记录-2026-12-10.md)。

## 内容

| 路径 | 归档前 | 说明 |
|---|---|---|
| `core/` | `core/` | v1 算子层：`operation.hpp`(24 OpCode) · `stateArena.hpp`(多缓冲区) · `executor.hpp`(26 个 exec_*) · `core.hpp` |
| `tools/schedgen.js` | `tools/schedgen.js` | v1 schedule 编译器（fusion / 区间着色 / arena 布局） |
| `tools/emit.js` | `tools/emit.js` | 把 schedule 落成 C++ 头（`node legacy/tools/emit.js`） |
| `gen/sched_comp1.hpp` | `gen/sched_comp1.hpp` | 生成产物（单块 arena，13 op / 轮），由上面两个脚本生成，勿手改 |
| `examples/schedule_demo.cpp` | `examples/schedule_demo.cpp` | 在 v1 算子层上跑生成的 schedule（arena / op 数 / 计时 / 体检） |
| `probe/` | `probe/` | 2026-11-01 调试界面时的 65 张截图（接线 / 引脚 / 缩放对照），无代码引用 |

## 冻结规则

- **不在本目录加功能、加算子、改数值语义**；新算子只进 `../pcml/src/`（声明在 `../pcml/include/pcml-*.h`）。
- 允许的改动只有两类：修构建/编译错误、修文档路径。
- 唯一仍被 `ctest` 使用的文件在 `../examples/v1_p_update_check.cpp`（`#include "legacy/core/core.hpp"`），
  它守卫 v2 的 `p_update` 与 v1 逐字节一致（ctest 第 121 行，S3b 裁决 §1.2-2 的证据），不要删。

## 还能怎么用

```bash
cd pc-studio
./build/schedule_demo          # target 名与产物路径保持不变，文档里的旧命令仍有效
node legacy/tools/emit.js      # 重新生成 legacy/gen/sched_comp1.hpp，并打印各配置规模
```

## 回退

本工作区没有 git；搬回按整理记录 §3 的映射表逆向 `mv`，并把 `#include "legacy/core/..."` 改回
`#include "core/..."` 即可。整理记录里有逐项映射与回归数字。
