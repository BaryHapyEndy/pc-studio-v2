"""把 p4e（K=2 行）program 按行展开成"每行一张 (1,C) 张量"的批量版 C++（S3a）。

p4e 的 program 用 2 行张量 + `sel0`/`onesK1` 两个 1×2 / 2×1 选择子做
"取第 0 行 / 复制到 2 行"；这两个选择子被出口化成 28 个微型 gemm，
在 B=64 上占 44% 的步时间（几乎全是 BLAS 调用开销）。

本脚本不碰 pcml：它把"行"这一维显式展开成独立张量
（`M_x0` / `M_x1` …），于是 `sel0`/`onesK1` 的 gemm 被

  * 直接取 `*_0`（原来 `mm(sel0, X)`）；
  * 直接把同一张量用于两行（原来 `mm(onesK1, x)`）；
  * `WZrest = WZ - rep(WZ0)` 化简为 `WZ1 - WZ0`（第 0 行恒为 0，整块消失）；

替代，语义逐元素相同。只有两处跨行的求和（dT、dB）从"gemm 内部 K=2 求和"
改成"两个 gemm 结果相加"，浮点结合顺序不同，误差在 1e-6 量级。

输出：examples/pe_bench_unroll.hpp（namespace pe_unroll）。校验器
examples/pc_unroll_bench.cpp 用它和旧 pe_bench 对拍。
"""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "examples" / "pe_bench_unroll.hpp"

PH = {"p": "pc::PH_PREDICT", "i": "pc::PH_INFER", "l": "pc::PH_LEARN"}


class Emit:
    def __init__(self):
        self.temps = []   # (name, r, c)，每样本
        self.shared = []  # (name, r, c)，b=1
        self.ops = []     # (fn, args tuple)

    def temp(self, name, r, c):
        self.temps.append((name, r, c))
        return name

    def sh(self, name, r, c):
        self.shared.append((name, r, c))
        return name

    def op(self, fn, *args):
        self.ops.append((fn, args))


def fwd(out, prefix, e, o0, o1, p0, p1, phase):
    """一条边的一次前向：输入 M0/M1，输出 E0/E1（相对目标行 o0/o1）。"""
    C = e["Cout"]
    n = lambda s: f"{prefix}_{s}"
    for s in ["Z0", "Z1", "z", "p0", "D0", "W0", "W1", "tmp",
              "corr0", "pred0", "E0", "E1", "w0", "w1", "U0", "U1"]:
        out.temp(n(s), 1, C)
    out.op("mm", e["M0"], e["T"], n("Z0"), "false", phase)
    out.op("mm", e["M1"], e["T"], n("Z1"), "false", phase)
    out.op("add", n("Z0"), e["B"], n("z"), phase)
    out.op("tanh", n("z"), n("p0"), phase)
    out.op("one_minus_sq", n("p0"), n("D0"), phase)
    out.op("mul", n("Z0"), n("D0"), n("W0"), phase)
    out.op("mul", n("Z1"), n("D0"), n("W1"), phase)
    out.op("mul", n("D0"), n("Z0"), n("tmp"), phase)
    out.op("sub", n("p0"), n("tmp"), n("corr0"), phase)
    # 旧 program 里 mmta(sel0, corr0) = [corr0; 0]：只加到第 0 行
    out.op("add", n("W0"), n("corr0"), n("pred0"), phase)
    out.op("sub", o0, n("pred0"), n("E0"), phase)
    out.op("sub", o1, n("W1"), n("E1"), phase)
    out.op("mul", n("E0"), p0, n("w0"), phase)
    out.op("mul", n("E1"), p1, n("w1"), phase)
    out.op("mul", n("w0"), n("D0"), n("U0"), phase)
    out.op("mul", n("w1"), n("D0"), n("U1"), phase)


def second_order(out, prefix, fwd_prefix, e, phase):
    """二阶项：旧 program 的 WZrest = WZ - [WZ0; 0] = [0; WZ1]，再 sum_rows
    后 G = C ⊙ WZ1。返回 G 的名字。"""
    C = e["Cout"]
    n = lambda s: f"{prefix}_{s}"
    f = lambda s: f"{fwd_prefix}_{s}"
    for s in ["WZ1", "Ct", "C", "G"]:
        out.temp(n(s), 1, C)
    out.op("mul", f("w1"), f("Z1"), n("WZ1"), phase)
    out.op("mul", f("p0"), f("D0"), n("Ct"), phase)
    out.op("mulc", "-2.0f", n("Ct"), n("C"), phase)
    out.op("mul", n("C"), n("WZ1"), n("G"), phase)
    return n("G")


def build_body():
    out = Emit()
    xh = dict(M0="M_x0", M1="M_x1", T="T_xh", B="B_xh", Cout=32)
    hx = dict(M0="M_h0", M1="M_h1", T="T_hx", B="B_hx", Cout=64)

    # ── predict ───────────────────────────────────────────
    fwd(out, "f_xh", xh, "M_h0", "M_h1", "P_xh0", "P_xh1", PH["p"])
    fwd(out, "f_hx", hx, "M_x0", "M_x1", "P_hx0", "P_hx1", PH["p"])

    # ── infer ─────────────────────────────────────────────
    out.temp("g_x0", 1, 64); out.temp("g_x1", 1, 64)
    out.temp("gs_xh0", 1, 64); out.temp("gs_xh1", 1, 64)
    out.op("clear", "g_x0", PH["i"])
    out.op("clear", "g_x1", PH["i"])
    out.op("axpy", "1.0f", "f_hx_w0", "g_x0", PH["i"])
    out.op("axpy", "1.0f", "f_hx_w1", "g_x1", PH["i"])
    out.op("mmtb", "f_xh_U0", "T_xh", "gs_xh0", "false", PH["i"])
    out.op("mmtb", "f_xh_U1", "T_xh", "gs_xh1", "false", PH["i"])
    out.op("axpy", "-1.0f", "gs_xh0", "g_x0", PH["i"])
    out.op("axpy", "-1.0f", "gs_xh1", "g_x1", PH["i"])
    g = second_order(out, "gs2_xh", "f_xh", xh, PH["i"])
    out.temp("gsG_xh", 1, 64)
    out.op("mmtb", g, "T_xh", "gsG_xh", "false", PH["i"])
    out.op("axpy", "-1.0f", "gsG_xh", "g_x0", PH["i"])

    out.temp("g_h0", 1, 32); out.temp("g_h1", 1, 32)
    out.temp("gs_hx0", 1, 32); out.temp("gs_hx1", 1, 32)
    out.op("clear", "g_h0", PH["i"])
    out.op("clear", "g_h1", PH["i"])
    out.op("axpy", "1.0f", "f_xh_w0", "g_h0", PH["i"])
    out.op("axpy", "1.0f", "f_xh_w1", "g_h1", PH["i"])
    out.op("mmtb", "f_hx_U0", "T_hx", "gs_hx0", "false", PH["i"])
    out.op("mmtb", "f_hx_U1", "T_hx", "gs_hx1", "false", PH["i"])
    out.op("axpy", "-1.0f", "gs_hx0", "g_h0", PH["i"])
    out.op("axpy", "-1.0f", "gs_hx1", "g_h1", PH["i"])
    g = second_order(out, "gs2_hx", "f_hx", hx, PH["i"])
    out.temp("gsG_hx", 1, 32)
    out.op("mmtb", g, "T_hx", "gsG_hx", "false", PH["i"])
    out.op("axpy", "-1.0f", "gsG_hx", "g_h0", PH["i"])
    out.op("axpy", "-0.05f", "g_h0", "M_h0", PH["i"])
    out.op("axpy", "-0.05f", "g_h1", "M_h1", PH["i"])

    # ── learn xh ──────────────────────────────────────────
    fwd(out, "l_xh", xh, "M_h0", "M_h1", "P_xh0", "P_xh1", PH["l"])
    gx = second_order(out, "ls2_xh", "l_xh", xh, PH["l"])
    dTa = out.sh("dT_xh_a", 64, 32)
    dTb = out.sh("dT_xh_b", 64, 32)
    dT2 = out.sh("dT2_xh", 64, 32)
    dB = out.sh("dB_xh", 1, 32)
    dBp = out.temp("dBp_xh", 1, 32)
    bc = out.sh("bc_xh", 1, 32)
    out.op("mmta", "M_x0", "l_xh_U0", dTa, "false", PH["l"])
    out.op("axpy", "lr", dTa, "T_xh", PH["l"])
    out.op("mmta", "M_x1", "l_xh_U1", dTb, "false", PH["l"])
    out.op("axpy", "lr", dTb, "T_xh", PH["l"])
    out.op("mmta", "M_x0", gx, dT2, "false", PH["l"])
    out.op("axpy", "lr", dT2, "T_xh", PH["l"])
    out.op("add", "l_xh_U0", "l_xh_U1", dBp, PH["l"])
    out.op("sum_rows", dBp, dB, "false", PH["l"])
    out.op("sum_rows", gx, bc, "false", PH["l"])
    out.op("add", dB, bc, dB, PH["l"])
    out.op("axpy", "lr", dB, "B_xh", PH["l"])

    # ── learn hx ──────────────────────────────────────────
    fwd(out, "l_hx", hx, "M_x0", "M_x1", "P_hx0", "P_hx1", PH["l"])
    gx = second_order(out, "ls2_hx", "l_hx", hx, PH["l"])
    dTa = out.sh("dT_hx_a", 32, 64)
    dTb = out.sh("dT_hx_b", 32, 64)
    dT2 = out.sh("dT2_hx", 32, 64)
    dB = out.sh("dB_hx", 1, 64)
    dBp = out.temp("dBp_hx", 1, 64)
    bc = out.sh("bc_hx", 1, 64)
    out.op("mmta", "M_h0", "l_hx_U0", dTa, "false", PH["l"])
    out.op("axpy", "lr", dTa, "T_hx", PH["l"])
    out.op("mmta", "M_h1", "l_hx_U1", dTb, "false", PH["l"])
    out.op("axpy", "lr", dTb, "T_hx", PH["l"])
    out.op("mmta", "M_h0", gx, dT2, "false", PH["l"])
    out.op("axpy", "lr", dT2, "T_hx", PH["l"])
    out.op("add", "l_hx_U0", "l_hx_U1", dBp, PH["l"])
    out.op("sum_rows", dBp, dB, "false", PH["l"])
    out.op("sum_rows", gx, bc, "false", PH["l"])
    out.op("add", dB, bc, dB, PH["l"])
    out.op("axpy", "lr", dB, "B_hx", PH["l"])
    return out


def main():
    out = build_body()
    L = []
    L.append('// examples/pe_bench_unroll.hpp —— p4e 拓扑的「按行展开」批量版（tools/pegen_unroll.py 生成）')
    L.append('//')
    L.append('// 与 pe_bench.hpp 数学等价，但把 p4e 的 2 行张量展开成 M_x0/M_x1 …，')
    L.append('// 去掉 sel0/onesK1 的 28 个微型 gemm（B=64 上占 ~44% 步时间）。')
    L.append('// 校验：examples/pc_unroll_bench.cpp --check。')
    L.append('#pragma once')
    L.append('#include <pcml.h>')
    L.append('')
    L.append('namespace pe_unroll {')
    L.append('')
    L.append('struct PeModelU {')
    L.append('    PeModelU(pc::Program& pr, pc::i32 B, float lr) : pr(pr), B(B), lr(lr) {}')
    L.append('    pc::Program& pr;')
    L.append('    pc::i32 B;')
    L.append('    float lr;')
    L.append('    pc::Tens M_x0, M_x1, M_h0, M_h1;')
    L.append('    pc::Tens T_xh, B_xh, P_xh0, P_xh1, T_hx, B_hx, P_hx0, P_hx1;')
    L.append('    void build();')
    L.append('    void init_bench();')
    L.append('};')
    L.append('')
    L.append('inline void PeModelU::build() {')
    for name, r, c in [("M_x0", 1, 64), ("M_x1", 1, 64), ("M_h0", 1, 32), ("M_h1", 1, 32)]:
        L.append(f'    {name} = pr.state("{name}", pc::shb(B, {r}, {c}));')
    for name, r, c in [("T_xh", 64, 32), ("B_xh", 1, 32), ("P_xh0", 1, 32),
                       ("P_xh1", 1, 32), ("T_hx", 32, 64), ("B_hx", 1, 64),
                       ("P_hx0", 1, 64), ("P_hx1", 1, 64)]:
        L.append(f'    {name} = pr.state("{name}", pc::sh({r}, {c}));')
    for name, r, c in out.temps:
        L.append(f'    pc::Tens {name} = pr.temp("{name}", pc::shb(B, {r}, {c}));')
    for name, r, c in out.shared:
        L.append(f'    pc::Tens {name} = pr.temp("{name}", pc::sh({r}, {c}));')
    # 注意：shared 里的临时量要在 op 前声明，所以把声明集中在这里，op 统一排在后面
    for fn, args in out.ops:
        L.append(f"    pr.{fn}({', '.join(args)});")
    L.append('}')
    L.append('')
    L.append('inline void PeModelU::init_bench() {')
    L.append('    pr.reset_states();')
    L.append('    pr.seed(20260101u);')
    L.append('    pr.fill_uniform(M_x0, -0.9f, 0.9f);')
    L.append('    pr.fill_uniform(M_x1, -0.9f, 0.9f);')
    L.append('    pr.fill_uniform(M_h0, -0.9f, 0.9f);')
    L.append('    pr.fill_uniform(M_h1, -0.9f, 0.9f);')
    L.append('    pr.fill_uniform(T_xh, -0.05f, 0.05f);')
    L.append('    pr.fill_uniform(T_hx, -0.05f, 0.05f);')
    L.append('    pr.fill(B_xh, 0.f);')
    L.append('    pr.fill(B_hx, 0.f);')
    L.append('    pr.fill_uniform(P_xh0, 0.8f, 1.2f);')
    L.append('    pr.fill_uniform(P_xh1, 0.8f, 1.2f);')
    L.append('    pr.fill_uniform(P_hx0, 0.8f, 1.2f);')
    L.append('    pr.fill_uniform(P_hx1, 0.8f, 1.2f);')
    L.append('}')
    L.append('')
    L.append('}  // namespace pe_unroll')
    L.append('')
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
