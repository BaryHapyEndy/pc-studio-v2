"""把 research 侧 p4e 导出的单样本 program 改写成 batch 版 C++（examples/pe_bench.hpp）。

这是 S1 的差分测试素材，不是产品代码：p4e 的 program 段由
``experiments/p4e_export.py`` 生成到 ``experiments/results/p4e/gen_pcnet.hpp``，
本脚本把其中的 op 序列按下面的规则机械改写成"每样本"形状：

  * 权重/选择子（T_*/B_*/P_*/sel0/onesK1）保持 ``sh(r,c)``，所有样本共享；
  * 其余张量一律 ``shb(B,r,c)``（每样本一份）；
  * 梯度 dT_*/dB_* 保持 b=1（沿 batch 求和），dT0→dT2 的两段式收缩保留；
  * 原 program 里 ``add(dB, G, dB)`` 这种沿 batch 求和的写法改成
    ``sum_rows(G) → (1,C)`` 再 add（等价且 batch 侧无累加歧义）；
  * 学习率常量替换成构造参数 ``lr``（差分测试用 lr=0 让逐样本参考互相独立）。

用法（仓库根或 pc-studio/ 下都行）：
    python3 tools/pegen.py
需要先跑过 ``python3 -m experiments.p4e_export``。
"""

import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments/results/p4e/gen_pcnet.hpp"
OUT = ROOT / "pc-studio/examples/pe_bench.hpp"
body = SRC.read_text().splitlines()[628:871]
assert body[0].lstrip().startswith('M_x = pr.state')
shared = {"T_xh","B_xh","P_xh","T_hx","B_hx","P_hx","sel0","onesK1",
          "dT_xh_78","dT2_xh_80","dB_xh_81","dT_hx_105","dT2_hx_107","dB_hx_108"}
member = {"M_x","M_h","T_xh","B_xh","P_xh","T_hx","B_hx","P_hx","sel0","onesK1",
          "dT_xh_78","dB_xh_81","dT_hx_105","dB_hx_108"}
grad = {"dT_xh_78","dT2_xh_80","dB_xh_81","dT_hx_105","dT2_hx_107","dB_hx_108"}
extra = {"b_sumG_xh": (1,32), "b_sumG_hx": (1,64)}
fields, decl, ops = [], [], []
for ln in body:
    s = ln.strip()
    m = re.match(r'^(?:pc::Tens )?(?P<var>\w+) = pr\.(state|temp)\("(?P<name>\w+)", pc::sh\((?P<r>\d+), (?P<c>\d+)\)\);$', s)
    if m:
        v, kind, r, c = m.group('var'), m.group(2), m.group('r'), m.group('c')
        shape = f"pc::sh({r}, {c})" if v in shared else f"pc::shb(B, {r}, {c})"
        if v in grad:
            fields.append(f"    pc::Tens {v};")
            decl.append(f'    {v} = stable_grads ? pr.state("{v}", {shape}) : pr.temp("{v}", {shape});')

        elif v in member:
            fields.append(f"    pc::Tens {v};")
            decl.append(f'    {v} = pr.{kind}("{v}", {shape});')
        else:
            decl.append(f'    pc::Tens {v} = stable_all ? pr.state("{v}", {shape}) : pr.temp("{v}", {shape});')
        continue
    s = s.replace("0.0199999996f", "lr")
    if s.startswith("pr.add(dB_xh_81, l_xh_G_77, dB_xh_81,"):
        ops += ["    pr.sum_rows(l_xh_G_77, b_sumG_xh, false, pc::PH_LEARN);",
                "    pr.add(dB_xh_81, b_sumG_xh, dB_xh_81, pc::PH_LEARN);"]
        continue
    if s.startswith("pr.add(dB_hx_108, l_hx_G_104, dB_hx_108,"):
        ops += ["    pr.sum_rows(l_hx_G_104, b_sumG_hx, false, pc::PH_LEARN);",
                "    pr.add(dB_hx_108, b_sumG_hx, dB_hx_108, pc::PH_LEARN);"]
        continue
    ops.append("    " + s)
while ops and ops[-1].strip() in ("}", "pr.plan();"):
    ops.pop()
for v, (r, c) in extra.items():
    fields.append(f"    pc::Tens {v};")
    decl.append(f'    {v} = pr.temp("{v}", pc::sh({r}, {c}));')

hdr = '''// examples/pe_bench.hpp —— p4e 拓扑的批量版（gen_pcnet 的 op 序列，机械改写）
//
// 与 experiments/results/p4e/gen_pcnet.hpp 的唯一区别：
//   * 每样本张量（M_x/M_h 与全部 f_*/g_*/gs_*/l_* 中间量）加 b=B；
//   * 权重/选择子（T/B/P/sel0/onesK1）保持 b=1，批量时共享；
//   * dT*/dB* 保持 b=1，语义是"沿 batch 求和后的共享权重梯度"；
//   * 原 dB += G（两样本张量相加）在批量下改为 sum_rows(G) 先沿 batch 求和，再加；
//   * 学习率从常量变成构造参数 lr。
// 形状与 op 顺序原样保留，便于和研究侧 gen_pcnet 逐 op 对照。
#pragma once
#include <pcml.h>

namespace pe_bench {

struct PeModel {
    PeModel(pc::Program& pr, pc::i32 B, float lr, bool stable_grads = false,
            bool stable_all = false)
        : pr(pr), B(B), lr(lr), stable_grads(stable_grads), stable_all(stable_all) {}
    pc::Program& pr;
    pc::i32 B;
    float lr;
    bool stable_grads;   // 差分测试用：梯度缓冲改 state，避免被区间复用覆盖
    bool stable_all;     // 诊断用：全部中间量改 state，可逐张量对数
%s
    void build();

    // 固定 seed 的确定性初始化：B 不变则逐位可复现
    void init_bench();
};

inline void PeModel::build() {
%s
}

inline void PeModel::init_bench() {
    pr.reset_states();
    pr.seed(20260101u);
    pr.fill_uniform(M_x, -0.9f, 0.9f);
    pr.fill_uniform(M_h, -0.9f, 0.9f);
    pr.fill_uniform(T_xh, -0.05f, 0.05f);
    pr.fill_uniform(T_hx, -0.05f, 0.05f);
    pr.fill(B_xh, 0.f);
    pr.fill(B_hx, 0.f);
    pr.fill_uniform(P_xh, 0.8f, 1.2f);
    pr.fill_uniform(P_hx, 0.8f, 1.2f);
    pr.fill(sel0, 0.f);
    pr.ptr(sel0)[0] = 1.f;
    pr.fill(onesK1, 1.f);
}

}  // namespace pe_bench
''' % ("\n".join(fields), "\n".join(decl + ops))
OUT.write_text(hdr)
print(len(fields), "fields", len(decl), "decls", len(ops), "ops")
