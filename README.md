# pc-studio

[![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)](#)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](#)


> **维护状态（2026-12-09 起）**：本目录是 `proj_2026_12_2/pc-studio` 内的维护副本，
> 从 `pc-studio_test_2026_10_31` 复制而来；原目录不再维护。底层框架改造计划见
> `../docs/pc-studio-底层框架-交接说明.md`。

> **归档（2026-12-10）**：v1 算子链（算子层 `core/`、生成器 `schedgen.js`/`emit.js`、
> `gen/sched_comp1.hpp`、`schedule_demo`）与 `probe/` 调试截图已移入 `legacy/`，只读冻结；
> 记录见 `../docs/pc-studio-整理记录-2026-12-10.md`。
>
> **2026-12-11 引擎独立成库**：v2 引擎已从本目录提炼为独立子项目 `pcml/`（可单独构建/测试/
> 安装/上传）；`src/` 与 `engine/` 已删除，pc-studio 的示例、生成器、前端导出一律通过 `pcml`
> 使用引擎。记录见 `../docs/pc-studio-底层框架-pcml独立库-2026-12-11.md`。

> 面向「预测编码 + 在线学习」算法的实验引擎：**在图上搭建结构 → 自动生成 schedule → 运行 / 导出 C++**。

项目围绕两个核心设计目标构建：

- **算法改动只发生在图上** —— 无需重写 C++，也无需手算缓冲区偏移。
- **界面与导出的 C++ 一致** —— 同一张图在两侧各跑 2000 步，自由能相对差 ≤ 2e-6（只来自 `sin/cos` 与 float32 累加顺序）。

## 快速开始

```bash
./build.sh                      # 编译（macOS / Linux 均可）
./build/schedule_demo           # 算子层（legacy）：跑一份 v1 生成器产出的 schedule
./build/pc_basic 2000 500       # 图引擎：两层基本模型，打印 F / ε₀ / ε₁
./build/pc_batch 8 5            # 图引擎：批量差分（批量 vs 单样本）+ 吞吐
./build/pc_batch --noalloc 64 20   # S2：run() 零分配 + alloc/bind 逐字节等价
./build/pc_batch --ops 64 100      # S2：逐 op 计时 + 相位分解 + ±5% 自检
./build/pc_basic_batch --check 8 200 100   # S2：pc_basic 同构批量 vs 8 个单样本
./build/pc_row_bench --check 16            # S3b：行算子版 vs 旧 gemm 程序（一步逐位）
./build/pc_row_bench --bench 200           # S3b：B=1/8/16/64 吞吐（exact tanh）
./build/pc_row_bench --fast --bench 200    # S3b：TANH_FAST opt-in 口径
./build/v1_p_update_check                  # P_UPDATE 与 legacy/core/executor.hpp 逐字节
ctest --test-dir build          # 16 条回归（批量差分 / 零分配 / B=1 逐字节 / numpy 对拍 / 行算子 / fast 协议 / v1 P_UPDATE / S4 接口 / p4e parity / 编辑器导出编译）
./build/pc_s4_check                            # S4：kernel 变体 / backend / allocator 自检
PC_BLAS_MIN_WORK=0 ./build/pc_unroll_bench --bench 64   # 强制 BLAS（诊断；默认自适应 4096）
(cd pcml && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build)   # 引擎独立库 pcml：单独构建 + 2 条自测
open pc-studio.html             # 图形界面：单文件构建产物，双击亦可
./launch.sh                     # 或起本地服务器打开 studio/ 源码版
# 等价于：python3 -m http.server 8000 --directory studio
#         然后浏览器访问 http://localhost:8000/index.html
```

## 目录结构

| 路径                         | 说明                                                                                                                                  |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `pcml/` | **引擎独立库（2026-12-11 起）**：`include/pcml.h` 门面 + `pcml-types`/`pcml-kernels`/`pcml-runtime`/`pcml-program` 四层（除 types 外 hpp+cpp）· `include/pcml-single.h` 单 TU 入口 · `examples/`/`tests/`/`docs/`；可独立构建、CTest、安装、单独上传 |
| `legacy/`                    | **v1 归档（2026-12-10 起只读冻结）**：`core/`(算子层) · `tools/`(schedgen.js/emit.js) · `gen/sched_comp1.hpp` · `examples/schedule_demo.cpp` · `probe/`(UI 调试截图) |
| `legacy/gen/sched_comp1.hpp` | v1 生成器产出的 schedule（单块 arena，13 op / 轮；`node legacy/tools/emit.js` 可重新生成）                                             |
| `gen/model.hpp`              | 界面「导出 C++」产出的模型（21 op，二层预测编码）                                                                                     |
| `gen/model_batch.hpp`        | `gen/model.hpp` 的同构批量镜像（10 状态 / 21 op，每样本张量带 batch 维；S2 语义验收用）                                                |
| `legacy/examples/schedule_demo.cpp` | 在 `legacy/core/` 上跑 `legacy/gen/sched_comp1.hpp`：arena、op 数、计时、数值体检                                                |
| `examples/pc_basic.cpp`      | 用 `pcml.h` 搭两层模型并训练                                                                                                   |
| `examples/pc_basic_batch.cpp`| 同构批量镜像：`--check` 批量 vs B 个单样本、`--bench` 三档吞吐、B=1 与 `pc_basic` 逐字节相同                                          |
| `tests/`                     | `check_b1_identical.sh`(S2 逐字节) · `check_ops_numpy.py`(14 算子 vs numpy) · 旧研究侧验收                                                 |
| `examples/pc_batch.cpp`      | **批量差分**：14 算子 / MLP / p4e 拓扑（批量 vs B 次单样本）+ 分阶段吞吐与流量                                                          |
| `examples/pc_row_bench.cpp`  | **S3b 行算子版**：手写 125 op 程序，`--check/--protocol/--bench/--ops/--fast`（对应 `S3b-实现.md`）                                    |
| `examples/pe_bench.hpp`      | p4e 拓扑的批量版（125 op），由 `tools/pegen.py` 生成，勿手改                                                                           |
| `studio/`                    | 图编辑器源码（ES 模块）：`index.html` · `styles/` · `src/engine/`(11 个模块) · `src/ui/`(18 个) · `test/` · `build.mjs`(打包成单文件) |
| `tools/`                     | `pegen.py`(p4e program → 批量版测试头) · `pegen_unroll.py`(行展开版)；v1 的 `schedgen.js`/`emit.js` 已移入 `legacy/tools/`          |
| `pc-studio.html`             | **主入口**：图形界面（由 `node studio/build.mjs` 从 `studio/` 打出的单文件，请勿手改）                                                |
| `launch.sh`                  | 在 `studio/` 上起本地 HTTP 服务的薄包装（macOS / Linux：`./launch.sh`，等价于 `python3 -m http.server 8000 --directory studio`）      |
| `reports/`                   | 两轮实验报告；`reports/data/` 为测量得到的 CSV                                                                                        |
| `CMakeLists.txt`             | 唯一构建入口（`build.sh` 只是它的薄包装）                                                                                             |

```
legacy/core/  说"算什么、在哪算"        ← v1 算子层，已冻结（归档前是 core/）
pcml/         说"什么时候算、内存怎么复用"  ← 图形界面与 v2 主线用它
```

> **v2 引擎 → 独立库 `pcml`（2026-12-11）**：对外入口 `pcml/include/pcml.h`，实现按职责分层
> `pcml-types → pcml-kernels → pcml-runtime → pcml-program`，编译成 `libpcml` 静态库；
> `pcml/include/pcml-single.h` 是单 TU 兼容入口（研究侧 parity、GUI「导出 C++」用它）。pc-studio 的
> 示例/生成器通过 `#include <pcml.h>` 调用。新增算子要跨：`K`/`kname`(pcml-types.h) → `kern::xxx`
> 声明/实现(pcml-kernels.h/.cpp) → adapter+注册(pcml-runtime.cpp) → builder/validate(pcml-program.h/.cpp)。
> 记录见 `docs/pc-studio-底层框架-pcml独立库-2026-12-11.md`。

## 两层架构

|          | `legacy/core/`（v1 算子层，冻结）   | `pcml/`（v2 图引擎）                        |
| -------- | ----------------------------------- | ------------------------------------------ |
| 张量     | 缓冲区 id + 字节偏移（手算）        | `Tens` 句柄 + `Shape{b,r,c}`，偏移由计划器算 |
| 生命周期 | 手写 buffer                         | `build → reserve → alloc/bind → run`；布局冻结后 `run()` 零分配 |
| 内存     | 一个 `StateArena`，粒度到字节       | 区间着色，临时量自动复用                   |
| 次序     | 你给的 `std::vector<Op>` 顺序       | 按 `PH_PREDICT → PH_INFER → PH_LEARN` 排序 |
| 批量     | 无                                  | `b` 是张量维度：一次 `run()` 跑 B 个样本，权重 `b=1` 即共享，`dT=Σ_s` 由 `dst.b=1` 表达 |
| 谁来驱动 | 生成器（`legacy/tools/schedgen.js`）或手写 | 图编辑器（`studio/src/engine/`）           |

算子层（现归档在 `legacy/core/`）的价值在于**下限可控**：生成的 schedule 直接就是 `Op[]`，没有解释器、没有虚函数，arena 大小与每个 op 的形状都是编译期常量。图引擎的价值在于**上限**：形状检查、相位、内存规划、跨语言一致性都在这一层解决。

### 算子层的融合扩展

相比最早的手写版本，`legacy/core/executor.hpp` 增加了以下扩展（`legacy/core/operation.hpp` 中相应加入 `FLAG_ACC` 与两个算子；以下是 v1 历史，v2 对应实现见 `pcml/src/pcml-kernels.cpp` 的 `kern::p_update`）：

| 扩展                 | 作用                                              | 效果                             |
| -------------------- | ------------------------------------------------- | -------------------------------- |
| `FLAG_ACC`           | 矩阵乘 `beta=1`、`SUM_ROWS` 不清零                | 省掉「gemm 之后再 ADD 一遍」     |
| `MUL` 认 `op.scalar` | `dst = src0*src1*scalar`                          | 「MUL 再 SCALE」两趟合一         |
| `PREDICT_ACT`        | 原地：`row0 = tanh(row0+B)`，其余行 `*= 1-row0²`  | 预测头 7 个 op → 1 个            |
| `DIFFUSE`            | 原地：`state[k] += dt*state[k+1]`，末行 `*= -0.1` | 扩散 3 个 op + 1 块临时区 → 1 个 |

## 图形界面

三种打开方式，功能完全一致，按需选择：

1. **双击 `pc-studio.html`** —— 构建产物，`file://` 直接打开，单文件零依赖；
2. **`python3 -m http.server 8000 --directory studio`** —— 直接在源码目录起服务，浏览器访问 `http://localhost:8000/index.html`，修改 `studio/` 下的源文件后刷新即生效，无需构建；
3. **`./launch.sh`** —— 第 2 条命令的包装脚本（macOS / Linux），`./launch.sh` 或双击运行均可。

将左侧组件库拖到画布 → 端口连线 → 点「运行 ▶」；「文件 → 导出 C++」即可得到使用 `pcml/include/pcml-single.h` 单 TU 入口的代码（`emitCpp` 也支持传
`{ include: 'pcml.h' }`，`studio/emit_model.mjs` 用它生成 `gen/model.hpp`）。

| 操作               | 作用                                               |
| ------------------ | -------------------------------------------------- |
| 左键单击 / 拖空白  | 选中 / **框选**                                    |
| Shift · ⌘ + 单击   | 加选、减选                                         |
| 右键拖动（或中键） | **平移视图**                                       |
| 右键单击（不拖动） | 空白处「粘贴到这里」；组件上「删除 / 复制 / 粘贴」 |
| 滚轮 / 右下角滑块  | 缩放（灵敏度在「设置」里）、适应画布               |
| ⌘N · ⌘S · ⌘O       | 新建 / 保存 / 加载图纸（直接读写本地文件）         |
| ⌘C · ⌘V · Delete   | 复制（只带两头都在选区内的连线）/ 粘贴 / 删除      |
| V · S              | 选择 / **剪刀**（按住左键划过连线即断）            |

**端口颜色 = 方向，而且只在接线之后才上色**：

| 状态 | 外观 | 含义 |
|---|---|---|
| 已接线 | 蓝环 + 深蓝小圆 / 黄环 + 深黄小圆 | **蓝 = 输入口**（组件左边，值流进来）、**黄 = 输出口**（组件右边，值流出去） |
| 没接、非必需 | **灰环 + 主黑小圆** | 没接线是正常状态，不占用颜色 |
| 没接、必需 | 红环 + 主黑小圆 | 组件报错会追到这个口：这里少一根线 |

所以每条连线天然是「**黄 → 蓝**」：靠近源（左侧输出口）那头黄，靠近汇（右侧输入口）那头蓝，
顺着一条线看颜色顺序就知道数据往哪边走，不需要箭头。渐变只在中间 42%–58% 过渡，两端仍是纯色。
连接点本身是「半圆环 + 同心小圆」：环画方向色，小圆比环暗一档，所以接没接线一眼能看出来。

组件类型：

- **状态**（输入 x、后验 μ、权重 θ、偏置 β、误差 ε、中间量——名字和形状均可自定义）
- **监视**（把张量画成 ⌈√n⌉ 列的方阵热力图）
- **算子**（MATMUL_NN/NT/TN、ADD、SUB、MUL、SCALE、TANH、ONE_MINUS_SQ、AXPY、CLAMP）
- **集成**（EM：接 μ 与 θ，一次做完两层间的推理 + 学习）

三条核心约定（理解任何一张图只需这三条）：

1. **状态组件的左端口是「写」，右端口是「读」**：算子输出接到 `in` ⇒ 原地写那块状态。
2. **`μ_l` 是 `1 × D_l` 的行向量**，是第 l 层的后验；**高层预测低层**。
3. **连线只有两种语义**：数据与写回 / 别名。颜色只标出"这一端是什么"，算子由组件决定，不由连线决定。

### 老图纸里已经删掉的参数

`spec` 里不再有 **`dims`（层宽数组）**。以前状态组件的形状是从 `dims` 推出来的，现在**每个状态节点自带
`shape`（行 × 列）**，算子接上来时按连线的实际形状校验。所以你可以在同一张图里放任意宽的层、任意多的分支，
不必先声明「有几层、每层多宽」。

兼容性：老图里的 `dims` 会被直接忽略（不报错）；万一某个状态节点连 `shape` 都没有，按 `θ → 64×64`、其余
`→ 1×64` 兜底，打开后手动改一下形状即可。`node studio/import-drawing.mjs` 导入时也会顺手清掉 `dims` / `v`。

顺带删掉的：`spec.v`（版本号属于文件外壳 `{ v, name, spec }`，`spec` 自己不需要）、导出 C++ 里的 `NL` / `D[]`
常量（生成的头只描述「算什么」，宽度由每个张量自己的形状决定），以及 `portShape` 里那段永远走不到的
`def.shape(D, n.l, n)` 分支。

## 工具链

```bash
node legacy/tools/emit.js          # 重新生成 legacy/gen/sched_comp1.hpp（顺便打印各配置规模）
node studio/build.mjs              # 把 studio/ 下的模块和样式打成根目录的 pc-studio.html
node --test "studio/test/*.test.mjs"   # 引擎单测（12 条，零依赖，node 内置 runner）
node studio/dump_js.mjs 2000 500   # 在 node 里跑同一张图，用于和 C++ 对数
node studio/import-drawing.mjs 图纸.json   # 把导出的图纸变成「文件 → 示例图纸」里的内置示例
node studio/emit_model.mjs         # 重新生成 gen/model.hpp（等同于界面里「导出 C++」）
```

跨语言对数：`node studio/dump_js.mjs 2000 500 > /tmp/js.txt` 与 `./build/pc_basic 2000 500 > /tmp/cpp.txt` 逐行应一致（末几位差异来自 `sin/cos` 与 float32 舍入）。

### 开发界面

`pc-studio.html` 是**构建产物**，修改界面请改 `studio/` 里的源文件，再跑一次 `node studio/build.mjs`：

```bash
python3 -m http.server 8000 --directory studio   # 然后访问 http://localhost:8000/index.html
./launch.sh                                      # 同上，一条命令的包装脚本
```

`studio/index.html` 走原生 ES module（改完刷新即可，无需构建）；`pc-studio.html` 是同一个程序打成的单文件，可以 `file://` 直接双击——两轨并存的原因见 `studio/README.md`。

## 集成（S5）

引擎是 `pcnet/studio_export.py` 的后端；p4e 端到端 parity 已进 ctest（缺 python3/numpy 自动 skip）：

```bash
ctest --test-dir build                          # 16/16，含 p4e_parity、p4e_parity_row、studio_export_check
python3 -m experiments.p4e_export               # v2 导出（默认）
python3 -m experiments.p4e_export --opset=row   # G1 行算子导出（需最新 pcnet/）
```

两模式 parity 均 `ok=true`（六状态 max_abs 2.97e-09–3.70e-08）；B=1 单程序 v2 18.14 µs/步 →
row 16.74–16.83。**默认仍是 v2**，切 row 的时点由研究侧定（G1 §6）。

前端编辑器（`studio/`）与引擎的契约由三条机制保证：`pcml/include/pcml.h` 顶部的
`PCML_API_VERSION` 哨兵（当前 4，导出的 `build()` 带 `static_assert`）、导出代码走 S2 生命周期
（`reserve(64,true)` → `alloc()`，需要外部 buffer 时换 `bind`）、以及 ctest 的
`studio_export_check`（需 node ≥20，缺 node 时自动 skip）把导出产物做一次
`c++ -std=c++17 -fsyntax-only`。研究侧 parity 走 `pcml/include/pcml-single.h` 单 TU 入口。
**编辑器本身仍是单样本、演示算子集**：batch 维与 S3 研究算子不在调色板里（见 `studio/README.md`）。

## 性能数据

|                  | op / 轮 | arena      | 说明                            |
| ---------------- | ------- | ---------- | ------------------------------- |
| 手写 schedule    | 28 + 10 | 12.92 MB   | 13 个 CLEAR，临时区 12.58 MB    |
| 生成（local）    | 18 + 7  | 607 KB     | 只用手写已有的算子，逐位一致    |
| 生成（compound） | 9 + 4   | **345 KB** | 融合算子 + `beta=1`，耗时降 43% |

批量（S1）：p4e 拓扑 125 op，`./build/pc_batch 64 200` 实测 arena **378112 B**（**5908 B/样本**，
单样本时 31488 B）、**0.19–0.24 ms/步**（3.0–3.7 µs/样本步）；B=1 同进程 13.9 µs/样本步。
B=1 输出与旧基线逐字节一致，批量差分 max_rel ≤ 6.3e-7。

内存规划（S2）：`reserve()` 后布局冻结，`alloc()` 64B 对齐、`bind()` 可接外部 buffer；
`run()` 窗口内 `operator new` = 0（B=1/8/64），alloc 版与 bind 版逐字节相同。
`reuse=false` 的独占上界：B=1 82688 B / B=64 2066432 B（常规 31488 / 378112 B）。
`gen/model.hpp` 的批量镜像在 B=1 时与 `pc_basic` 2000 步 stdout 逐字节相同；`--check` 8 路 max_rel 8.1e-7。

`./build/schedule_demo`（v1 算子层，已归档，命令不变）的实测：1000 步 19.77 µs/步（2026-12-11 复测），`|M0|²=16.7028  |T0|²=219.77  |B0|²=10.2853`。

## 依赖

- C++17，无第三方库。
- 矩阵乘默认走 **BLAS**：macOS 使用 Accelerate（`CMakeLists.txt` 自动查找头文件与框架），其它平台 `find_package(BLAS)`；均不需要时可 `cmake -DPC_USE_BLAS=OFF` 退回朴素三重循环（该选项转发为 pcml 的 `PCML_USE_BLAS`）。
- `-ffp-contract=off` 默认开启——这是「融合算子」与「拆开写的算子序列」能够逐位对数的前提。
- `Program::bind()` 的外部 buffer 必须 64B 对齐且不小于 `arena_bytes()`；`alloc`/`bind` 互斥，布局在 `reserve()` 后冻结。
- File System Access API 仅 Chromium 系支持；Safari / Firefox 打开界面会退化为「下载文件 + 选择文件打开」，功能不缺，只是无法原地覆盖。

## 文档

- `reports/报告-重构与studio.md` —— 引擎重构、图→schedule 语义、界面实现、跨语言对数的完整说明。
- `reports/报告-schedule-generator.md` —— schedule 自动生成器那一轮：融合分层、内存规划、四个真实 bug、实测数据。
- `docs/pc-studio-底层框架-v2引擎分层-2026-12-10.md` —— v2 引擎「门面 + 四层」拆分记录（在仓库根 `docs/`）。
- `docs/pc-studio-底层框架-pcml独立库-2026-12-11.md` —— 引擎提炼为独立库 pcml、`src/`/`engine/` 退场、单 TU 入口与兼容别名的记录。
- `pcml/README.md`、`pcml/docs/architecture.md` —— 引擎库自身的接口、目录与安装说明。
