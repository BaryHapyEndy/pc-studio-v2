# pc-studio 基线快照（2026-12-09，S0 冻结）

本目录是「底层框架改造」开工前的**逐位回归锚点**。S1 及之后每个里程碑都要用这里的
文件做 diff；数值文件逐字节比较，`schedule_demo.txt` 只有 `time` 行允许变化。

## 环境

见 `toolchain.txt`：Apple M2 / macOS 26.7.3 / Apple clang 21.0.0 / CMake Release /
`PC_USE_BLAS=ON`（Accelerate `cblas_sgemm`）/ `-ffp-contract=off`。

## 复现命令（在 `pc-studio/` 下）

```bash
./build.sh
./build/schedule_demo                      > reports/data/baseline-2026-12-09/schedule_demo.txt
./build/pc_basic 2000 500                  > reports/data/baseline-2026-12-09/pc_basic_2000_500.txt
cd .. && python3 -m experiments.p4e_export  # 结果写到 experiments/results/p4e_parity.json
cd .. && python3 -m unittest discover -s tests | tail -4
```

## 数字

### schedule_demo（v1 算子层，gen/sched_comp1.hpp）

```
schedule : gen_comp1 (fusion=compound, 10 fwd + 1 slow)
ops      : 9 + 4 = 13 / 轮, 1000 步
arena    : 345024 B (1 块缓冲区, 336.9 KB)
time     : 19.11–19.16 us/step (best of 5)      ← 唯一允许逐次变化的量
state    : |M0|^2=16.7028 |T0|^2=219.77 |B0|^2=10.2853
check    : 有限且非零 OK
```

### pc_basic 2000 500（v2 图引擎，gen/model.hpp）

```
# ops=21 arena=805120 B (state 272128 + temp 532992)
     0  0.229311  0.227904  0.00140691
   500  0.0962012 0.0937817 0.00241952
  1000  0.0874389 0.0845871 0.00285178
  1500  0.09246   0.0905125 0.00194751
  1999  0.115072  0.113172  0.00190015
```

补充测量（本轮新测，仅记录，不属于逐位锚点）：`pc_basic 2000 500` 全程 20 ms
（`time` 实测 real 0.020 s）→ 约 **10 µs/step**。

### p4e parity（v2 引擎 × pcnet lowering）

`ok: true`，容差 1e-4；见 `p4e_parity.json`：

| 张量 | 形状 | max_abs | max_rel |
|---|---|---|---|
| M_x  | 2×64 | 2.913e-08 | 2.922e-08 |
| M_h  | 2×32 | 3.704e-08 | 1.563e-07 |
| T_xh | 64×32 | 2.340e-08 | 9.070e-08 |
| T_hx | 32×64 | 2.053e-08 | 8.096e-08 |
| B_xh | 32 | 2.974e-09 | 2.077e-07 |
| B_hx | 64 | 5.513e-09 | 1.340e-07 |

生成的程序规模：10 states / 108 temps / 123 ops（PH_PREDICT 28、PH_INFER 33、PH_LEARN 62），
arena 31488 B。补充计时：完整一步（含每 20 步一次 learn）**18.18 µs/step**。

### 研究侧单测

`Ran 70 tests in 3.278s — OK`（见 `unittests.txt`）。

## S1 的 Python 循环参照（batch 收益的分母）

同一台机器、同一个 `.venv`，用 `pcnet.Network` 逐样本循环（B=64、20 步、每 20 步 learn）：

| 负载 | 总耗时 | 每样本步 |
|---|---|---|
| p4e 拓扑（K=2，D=64/32） | 45.6 ms | 35.6 µs |
| pc_basic 拓扑（K=1，D=64/1024） | 116.8 ms | 91.2 µs |

S1 的「≥20×」指：同一负载、B=64、20 步的 C++ 批量执行 ≤ 上表总耗时的 1/20
（p4e 拓扑 ≤ 2.28 ms；pc_basic 拓扑 ≤ 5.84 ms）。
