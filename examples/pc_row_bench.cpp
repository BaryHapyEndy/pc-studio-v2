// examples/pc_row_bench.cpp —— S3b：用通用引擎 op（EXTRACT_ROW/ROW_BROADCAST/EMBED_ROW0）
// 重写 p4e 拓扑，证明「不靠 unroll 生成器」也能到 20×。
//
// 与 pe_bench.hpp 的差别只在 28 个占位小 gemm：
//   mm(sel0, Z)        → extract_row(Z, 0)
//   mm(onesK1, D0)     → row_broadcast(D0)
//   mmta(sel0, corr0)  → embed_row0(corr0)      （语义是「嵌入第 0 行、其余为 0」）
// 这些替换都是精确拷贝（1·x + 0·y），因此旧/新程序应当逐位一致，不是容差级一致。
//
// 用法：
//   pc_row_bench --check [B]      与 PeModel 一步差分 + 8 步学习轨迹
//   pc_row_bench --protocol [B]   p4e_export 协议（19×PH_INFER + 1×PH_LEARN）20 步，≤1e-4
//   pc_row_bench --bench [steps]  B=1/8/16/64 吞吐（默认 200 步）
//   pc_row_bench --fast <以上>    用 TANH_FAST 代替 tanh（opt-in，误差 ≤1e-6）
//   pc_row_bench --ops [B]        逐 op 计时表（默认 B=64）

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <pcml.h>
#include "pe_bench.hpp"

namespace {

using Clock = std::chrono::steady_clock;

int g_fail = 0;

double rel_of(const float* x, const float* y, std::size_t n) {
    double scale = 1e-6, worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        scale = std::max(scale, double(std::fabs(x[i])));
        scale = std::max(scale, double(std::fabs(y[i])));
    }
    for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, double(std::fabs(x[i] - y[i])));
    return worst / scale;
}

double rel_delta(const float* x0, const float* x1, const float* y0, const float* y1,
                 std::size_t n) {
    double scale = 1e-6, worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        scale = std::max(scale, double(std::fabs(x1[i] - x0[i])));
        scale = std::max(scale, double(std::fabs(y1[i] - y0[i])));
    }
    for (std::size_t i = 0; i < n; ++i)
        worst = std::max(worst, double(std::fabs((x1[i] - x0[i]) - (y1[i] - y0[i]))));
    return worst / scale;
}

void report(const char* what, double rel, double tol) {
    const bool ok = rel <= tol;
    std::printf("  %-28s max_rel=%.3e  %s\n", what, rel, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static bool g_fast = false;  // --fast：TANH_FAST 代替 tanh

// ── 行算子版模型 ───────────────────────────────────────────────────
struct RowModel {
    pc::Program& pr;
    pc::i32 B;
    float lr;
    pc::Tens M_x, M_h, T_xh, B_xh, P_xh, T_hx, B_hx, P_hx;

    RowModel(pc::Program& p, pc::i32 b, float l) : pr(p), B(b), lr(l) {}
    void build();
    void init();

private:
    pc::Tens temp(pc::i32 b, pc::i32 r, pc::i32 c) { return pr.temp("t", pc::shb(b, r, c)); }
    struct Fwd {
        pc::Tens Z, Z0, z, p0, D0, Drep, W, corr0, corr, pred, E, w, U;
    };
    Fwd fwd(pc::Tens M, pc::Tens T, pc::Tens Bp, pc::Tens P, pc::Tens tgt, int ph);
    void learn(Fwd& e, pc::Tens M, pc::Tens T, pc::Tens Bp, int ph);
    void infer(Fwd& fx, Fwd& fh);
};

RowModel::Fwd RowModel::fwd(pc::Tens M, pc::Tens T, pc::Tens Bp, pc::Tens P, pc::Tens tgt, int ph) {
    const pc::i32 C = T.s.c;
    Fwd e;
    e.Z = temp(B, 2, C);
    pr.mm(M, T, e.Z, false, ph);
    e.Z0 = temp(B, 1, C);
    pr.extract_row(e.Z, e.Z0, 0, ph);
    e.z = temp(B, 1, C);
    pr.add(e.Z0, Bp, e.z, ph);
    e.p0 = temp(B, 1, C);
    if (g_fast) pr.tanh_fast(e.z, e.p0, ph);
    else pr.tanh(e.z, e.p0, ph);
    e.D0 = temp(B, 1, C);
    pr.one_minus_sq(e.p0, e.D0, ph);
    e.Drep = temp(B, 2, C);
    pr.row_broadcast(e.D0, e.Drep, ph);
    e.W = temp(B, 2, C);
    pr.mul(e.Z, e.Drep, e.W, ph);
    e.corr0 = temp(B, 1, C);
    pc::Tens tmp = temp(B, 1, C);
    pr.mul(e.D0, e.Z0, tmp, ph);
    pr.sub(e.p0, tmp, e.corr0, ph);
    e.corr = temp(B, 2, C);
    pr.embed_row0(e.corr0, e.corr, ph);
    e.pred = temp(B, 2, C);
    pr.add(e.W, e.corr, e.pred, ph);
    e.E = temp(B, 2, C);
    pr.sub(tgt, e.pred, e.E, ph);
    e.w = temp(B, 2, C);
    pr.mul(e.E, P, e.w, ph);
    e.U = temp(B, 2, C);
    pr.mul(e.w, e.Drep, e.U, ph);
    return e;
}

// 推理相位：g_x/g_h 与二阶项，最后 M_h += −0.05·g_h（和 PeModel 的 infer 段逐 op 对齐）
void RowModel::infer(Fwd& fx, Fwd& fh) {
    const int ph = pc::PH_INFER;
    pc::Tens g_x = temp(B, 2, 64);
    pr.clear(g_x, ph);
    pr.axpy(1.f, fh.w, g_x, ph);   // x 的误差来自 hx 边
    pc::Tens gs_xh = temp(B, 2, 64);
    pr.mmtb(fx.U, T_xh, gs_xh, false, ph);
    pr.axpy(-1.f, gs_xh, g_x, ph);
    {
        pc::Tens WZ = temp(B, 2, 32);
        pr.mul(fx.w, fx.Z, WZ, ph);
        pc::Tens WZ0 = temp(B, 1, 32);
        pr.extract_row(WZ, WZ0, 0, ph);
        pc::Tens WZ0rep = temp(B, 2, 32);
        pr.embed_row0(WZ0, WZ0rep, ph);
        pc::Tens WZrest = temp(B, 2, 32);
        pr.sub(WZ, WZ0rep, WZrest, ph);
        pc::Tens Ctmp = temp(B, 1, 32);
        pr.mul(fx.p0, fx.D0, Ctmp, ph);
        pc::Tens Cc = temp(B, 1, 32);
        pr.mulc(-2.f, Ctmp, Cc, ph);
        pc::Tens Crep = temp(B, 2, 32);
        pr.row_broadcast(Cc, Crep, ph);
        pc::Tens Gfull = temp(B, 2, 32);
        pr.mul(WZrest, Crep, Gfull, ph);
        pc::Tens G = temp(B, 1, 32);
        pr.sum_rows(Gfull, G, false, ph);
        pc::Tens gsG = temp(B, 1, 64);
        pr.mmtb(G, T_xh, gsG, false, ph);
        pc::Tens gsGrep = temp(B, 2, 64);
        pr.embed_row0(gsG, gsGrep, ph);
        pr.axpy(-1.f, gsGrep, g_x, ph);
    }
    pc::Tens g_h = temp(B, 2, 32);
    pr.clear(g_h, ph);
    pr.axpy(1.f, fx.w, g_h, ph);
    pc::Tens gs_hx = temp(B, 2, 32);
    pr.mmtb(fh.U, T_hx, gs_hx, false, ph);
    pr.axpy(-1.f, gs_hx, g_h, ph);
    {
        pc::Tens WZ = temp(B, 2, 64);
        pr.mul(fh.w, fh.Z, WZ, ph);
        pc::Tens WZ0 = temp(B, 1, 64);
        pr.extract_row(WZ, WZ0, 0, ph);
        pc::Tens WZ0rep = temp(B, 2, 64);
        pr.embed_row0(WZ0, WZ0rep, ph);
        pc::Tens WZrest = temp(B, 2, 64);
        pr.sub(WZ, WZ0rep, WZrest, ph);
        pc::Tens Ctmp = temp(B, 1, 64);
        pr.mul(fh.p0, fh.D0, Ctmp, ph);
        pc::Tens Cc = temp(B, 1, 64);
        pr.mulc(-2.f, Ctmp, Cc, ph);
        pc::Tens Crep = temp(B, 2, 64);
        pr.row_broadcast(Cc, Crep, ph);
        pc::Tens Gfull = temp(B, 2, 64);
        pr.mul(WZrest, Crep, Gfull, ph);
        pc::Tens G = temp(B, 1, 64);
        pr.sum_rows(Gfull, G, false, ph);
        pc::Tens gsG = temp(B, 1, 32);
        pr.mmtb(G, T_hx, gsG, false, ph);
        pc::Tens gsGrep = temp(B, 2, 32);
        pr.embed_row0(gsG, gsGrep, ph);
        pr.axpy(-1.f, gsGrep, g_h, ph);
    }
    pr.axpy(-0.0500000007f, g_h, M_h, ph);
}

void RowModel::learn(Fwd& e, pc::Tens M, pc::Tens T, pc::Tens Bp, int ph) {
    const pc::i32 C = T.s.c;
    const pc::i32 Cin = T.s.r;
    pc::Tens WZ = temp(B, 2, C);
    pr.mul(e.w, e.Z, WZ, ph);
    pc::Tens WZ0 = temp(B, 1, C);
    pr.extract_row(WZ, WZ0, 0, ph);
    pc::Tens WZ0rep = temp(B, 2, C);
    pr.embed_row0(WZ0, WZ0rep, ph);
    pc::Tens WZrest = temp(B, 2, C);
    pr.sub(WZ, WZ0rep, WZrest, ph);
    pc::Tens Ctmp = temp(B, 1, C);
    pr.mul(e.p0, e.D0, Ctmp, ph);
    pc::Tens Cc = temp(B, 1, C);
    pr.mulc(-2.f, Ctmp, Cc, ph);
    pc::Tens Crep = temp(B, 2, C);
    pr.row_broadcast(Cc, Crep, ph);
    pc::Tens Gfull = temp(B, 2, C);
    pr.mul(WZrest, Crep, Gfull, ph);
    pc::Tens G = temp(B, 1, C);
    pr.sum_rows(Gfull, G, false, ph);

    pc::Tens dT = pr.temp("dT", pc::sh(Cin, C));
    pr.mmta(M, e.U, dT, false, ph);
    pr.axpy(lr, dT, T, ph);
    pc::Tens dT0 = temp(B, 1, Cin);
    pr.extract_row(M, dT0, 0, ph);
    pc::Tens dT2 = pr.temp("dT2", pc::sh(Cin, C));
    pr.mmta(dT0, G, dT2, false, ph);
    pr.axpy(lr, dT2, T, ph);
    pc::Tens dB1 = temp(B, 1, C);
    pr.sum_rows(e.U, dB1, false, ph);
    pc::Tens dB2 = temp(B, 1, C);
    pr.sum_rows(G, dB2, false, ph);
    pr.add(dB1, dB2, dB1, ph);
    pr.axpy(lr, dB1, Bp, ph);
}

void RowModel::build() {
    M_x = pr.state("M_x", pc::shb(B, 2, 64));
    M_h = pr.state("M_h", pc::shb(B, 2, 32));
    T_xh = pr.state("T_xh", pc::sh(64, 32));
    B_xh = pr.state("B_xh", pc::sh(1, 32));
    P_xh = pr.state("P_xh", pc::sh(2, 32));
    T_hx = pr.state("T_hx", pc::sh(32, 64));
    B_hx = pr.state("B_hx", pc::sh(1, 64));
    P_hx = pr.state("P_hx", pc::sh(2, 64));
    Fwd fx = fwd(M_x, T_xh, B_xh, P_xh, M_h, pc::PH_PREDICT);
    Fwd fh = fwd(M_h, T_hx, B_hx, P_hx, M_x, pc::PH_PREDICT);
    infer(fx, fh);
    Fwd lx = fwd(M_x, T_xh, B_xh, P_xh, M_h, pc::PH_LEARN);
    learn(lx, M_x, T_xh, B_xh, pc::PH_LEARN);
    Fwd lh = fwd(M_h, T_hx, B_hx, P_hx, M_x, pc::PH_LEARN);
    learn(lh, M_h, T_hx, B_hx, pc::PH_LEARN);
}

void RowModel::init() {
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
}

struct Env {
    Env(pc::i32 B, float lr = 0.02f) : p(), m(p, B, lr), B(B) {
        m.build();
        p.reserve(64, true);
        p.alloc();
        m.init();
    }
    pc::Program p;
    RowModel m;
    pc::i32 B;
};

struct OldEnv {
    OldEnv(pc::i32 B, float lr = 0.02f) : p(), m(p, B, lr) {
        m.build();
        p.reserve(64, true);
        p.alloc();
        m.init_bench();
    }
    pc::Program p;
    pe_bench::PeModel m;
};

// 同步写一行输入：p4e 的 set_x 把同一个 64 维向量拷进 M_x 的所有行。
void set_x(pc::Program& pr, pc::Tens M_x, const float* x, pc::i32 B, pc::i32 rows) {
    float* p = pr.ptr(M_x);
    for (pc::i32 s = 0; s < B; ++s)
        for (pc::i32 k = 0; k < rows; ++k)
            std::memcpy(p + (pc::usize(s) * rows + k) * 64, x, sizeof(float) * 64);
}

void dump_vec(pc::Program& pr, pc::Tens t, std::vector<float>& v) {
    v.assign(pr.ptr(t), pr.ptr(t) + t.s.n());
}

// ── --check ─────────────────────────────────────────────────────────
void run_check(pc::i32 B) {
    std::printf("[check] 行算子 vs 旧 gemm（B=%d，8 步）\n", B);
    OldEnv old_env(B);
    Env row_env(B);
    auto& op = old_env.p;
    auto& rp = row_env.p;
    auto& om = old_env.m;
    auto& rm = row_env.m;

    // 初始状态逐位相同（同 seed、同填充顺序）
    struct Pair { pc::Tens a, b; };
    const Pair states[8] = {{om.M_x, rm.M_x}, {om.M_h, rm.M_h}, {om.T_xh, rm.T_xh},
                            {om.T_hx, rm.T_hx}, {om.B_xh, rm.B_xh}, {om.B_hx, rm.B_hx},
                            {om.P_xh, rm.P_xh}, {om.P_hx, rm.P_hx}};
    double worst_init = 0.0;
    for (const Pair& s : states)
        worst_init = std::max(worst_init, rel_of(op.ptr(s.a), rp.ptr(s.b), s.a.s.n()));
    report("初始状态", worst_init, 0.0);

    std::vector<float> ot0, ob0, rt0, rb0, ot1, ob1, rt1, rb1;
    dump_vec(op, om.T_xh, ot0);
    dump_vec(op, om.T_hx, ob0);
    dump_vec(rp, rm.T_xh, rt0);
    dump_vec(rp, rm.T_hx, rb0);
    op.run(pc::PH_LEARN);
    rp.run(pc::PH_LEARN);
    dump_vec(op, om.T_xh, ot1);
    dump_vec(op, om.T_hx, ob1);
    dump_vec(rp, rm.T_xh, rt1);
    dump_vec(rp, rm.T_hx, rb1);
    report("一步 ΔT_xh", rel_delta(ot0.data(), ot1.data(), rt0.data(), rt1.data(), ot0.size()), 1e-6);
    report("一步 ΔT_hx", rel_delta(ob0.data(), ob1.data(), rb0.data(), rb1.data(), ob0.size()), 1e-6);

    // 8 步学习轨迹（从相同初值重跑）
    OldEnv o2(B);
    Env r2(B);
    for (int i = 0; i < 8; ++i) {
        o2.p.run(pc::PH_LEARN);
        r2.p.run(pc::PH_LEARN);
    }
    report("8 步 M_h", rel_of(o2.p.ptr(o2.m.M_h), r2.p.ptr(r2.m.M_h), o2.m.M_h.s.n()), 1e-5);
    report("8 步 T_xh", rel_of(o2.p.ptr(o2.m.T_xh), r2.p.ptr(r2.m.T_xh), o2.m.T_xh.s.n()), 5e-3);
    report("8 步 T_hx", rel_of(o2.p.ptr(o2.m.T_hx), r2.p.ptr(r2.m.T_hx), o2.m.T_hx.s.n()), 5e-3);
    std::printf("  %s\n", g_fail == 0 ? "row parity ok" : "row parity FAIL");
}

// ── --protocol ──────────────────────────────────────────────────────
void run_protocol(pc::i32 B) {
    std::printf("[protocol] p4e_export 协议（19 infer + 1 learn，20 步，B=%d）\n", B);
    OldEnv oe(B);
    Env re(B);
    std::uint32_t seed = 12345u;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return float((seed >> 8) & 0xFFFF) / 65535.0f * 2.f - 1.f;
    };
    std::array<float, 64> x{};
    for (int t = 0; t < 20; ++t) {
        for (float& v : x) v = next();
        set_x(oe.p, oe.m.M_x, x.data(), B, 2);
        set_x(re.p, re.m.M_x, x.data(), B, 2);
        const int ph = (t == 19) ? pc::PH_LEARN : pc::PH_INFER;
        oe.p.run(ph);
        re.p.run(ph);
    }
    report("M_x", rel_of(oe.p.ptr(oe.m.M_x), re.p.ptr(re.m.M_x), oe.m.M_x.s.n()), 1e-4);
    report("M_h", rel_of(oe.p.ptr(oe.m.M_h), re.p.ptr(re.m.M_h), oe.m.M_h.s.n()), 1e-4);
    report("T_xh", rel_of(oe.p.ptr(oe.m.T_xh), re.p.ptr(re.m.T_xh), oe.m.T_xh.s.n()), 1e-4);
    report("T_hx", rel_of(oe.p.ptr(oe.m.T_hx), re.p.ptr(re.m.T_hx), oe.m.T_hx.s.n()), 1e-4);
    report("B_xh", rel_of(oe.p.ptr(oe.m.B_xh), re.p.ptr(re.m.B_xh), oe.m.B_xh.s.n()), 1e-4);
    report("B_hx", rel_of(oe.p.ptr(oe.m.B_hx), re.p.ptr(re.m.B_hx), oe.m.B_hx.s.n()), 1e-4);
    std::printf("  %s\n", g_fail == 0 ? "protocol ok" : "protocol FAIL");
}

// ── --bench ─────────────────────────────────────────────────────────
void bench_one(pc::i32 B, int steps, bool print) {
    Env env(B);
    for (int i = 0; i < 8; ++i) env.p.run();
    std::vector<double> samples;   // 每次 5×steps，单位 µs/step
    samples.reserve(5);
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = Clock::now();
        for (int i = 0; i < steps; ++i) env.p.run();
        samples.push_back(ms_since(t0) * 1000.0 / steps);
    }
    std::sort(samples.begin(), samples.end());
    const double best = samples.front(), med = samples[samples.size() / 2];
    if (print) {
        std::printf("  B=%2d  steps=%d ops=%zu arena=%7zu B (state %zu + temp %zu)"
                    "  最小 %8.3f ms / %7.3f µs/step / %6.2f µs/样本步"
                    "  中位 %7.3f µs/step\n",
                    B, steps, env.p.num_ops(), env.p.bytes(), env.p.state_bytes(),
                    env.p.temp_bytes(), best * steps / 1000.0, best, best / B, med);
        // 分阶段
        std::vector<double> once(env.p.num_ops(), 0.0), us(env.p.num_ops(), 1e18);
        for (int r = 0; r < 3; ++r) {
            std::fill(once.begin(), once.end(), 0.0);
            for (int i = 0; i < steps; ++i) env.p.run_profiled(pc::PH_LEARN, once.data());
            for (std::size_t i = 0; i < once.size(); ++i) us[i] = std::min(us[i], once[i] / steps);
        }
        double ph[3] = {0, 0, 0};
        const auto& ops = env.p.ops();
        for (std::size_t i = 0; i < ops.size(); ++i) ph[ops[i].phase] += us[i];
        std::printf("        阶段 predict %.1f · infer %.1f · learn %.1f µs/step\n", ph[0], ph[1],
                    ph[2]);
    }
}

void run_bench(int steps) {
    std::printf("[bench] 行算子版：B=1/8/16/64（%d 步 × 5 次；最小/中位；空载、单线程、"
                "Release、-ffp-contract=off）\n", steps);
    for (pc::i32 B : {1, 8, 16, 64}) bench_one(B, steps, true);
}

const char* kernel_name(pc::K k) {
    switch (k) {
        case pc::K::Clear: return "clear";
        case pc::K::Copy: return "copy";
        case pc::K::Add: return "add";
        case pc::K::Sub: return "sub";
        case pc::K::Mul: return "mul";
        case pc::K::Scale: return "scale";
        case pc::K::Tanh: return "tanh";
        case pc::K::OneMinusSq: return "one_minus_sq";
        case pc::K::Clamp: return "clamp";
        case pc::K::AddScaled: return "axpy";
        case pc::K::SumRows: return "sum_rows";
        case pc::K::Matmul: return "mm";
        case pc::K::MatmulTA: return "mmta";
        case pc::K::MatmulTB: return "mmtb";
        case pc::K::ExtractRow: return "extract_row";
        case pc::K::RowBroadcast: return "row_broadcast";
        case pc::K::EmbedRow0: return "embed_row0";
        case pc::K::Div: return "div";
        case pc::K::Recip: return "recip";
        case pc::K::Sigmoid: return "sigmoid";
        case pc::K::DSigmoid: return "d_sigmoid";
        case pc::K::D2Tanh: return "d2_tanh";
        case pc::K::Concat: return "concat";
        case pc::K::Shift: return "shift";
        case pc::K::PUpdate: return "p_update";
        case pc::K::TanhFast: return "tanh_fast";
    }
    return "?";
}

void run_ops(pc::i32 B, int steps) {
    Env env(B);
    for (int i = 0; i < 8; ++i) env.p.run();
    std::vector<double> samples;   // 每次 5×steps，单位 µs/step
    samples.reserve(5);
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = Clock::now();
        for (int i = 0; i < steps; ++i) env.p.run();
        samples.push_back(ms_since(t0) * 1000.0 / steps);
    }
    std::sort(samples.begin(), samples.end());
    const double best = samples.front(), med = samples[samples.size() / 2];
    std::vector<double> us(env.p.num_ops(), 1e18), once(env.p.num_ops(), 0.0);
    for (int r = 0; r < 5; ++r) {
        std::fill(once.begin(), once.end(), 0.0);
        for (int i = 0; i < steps; ++i) env.p.run_profiled(pc::PH_LEARN, once.data());
        for (std::size_t i = 0; i < once.size(); ++i) us[i] = std::min(us[i], once[i] / steps);
    }
    struct Row {
        double us;
        std::size_t idx;
        const char* k;
        int ph;
    };
    std::vector<Row> rows;
    double phase_us[3] = {0, 0, 0}, sum = 0;
    const auto& ops = env.p.ops();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        rows.push_back(Row{us[i], i, kernel_name(ops[i].k), ops[i].phase});
        phase_us[ops[i].phase] += us[i];
        sum += us[i];
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.us > b.us; });
    std::printf("\n[ops] 行算子版 B=%d：逐 op 计时（%d 步）\n", B, steps);
    std::printf("  idx  kernel         µs/步   占比\n");
    const std::size_t top = std::min<std::size_t>(rows.size(), 20);
    double shown = 0;
    for (std::size_t i = 0; i < top; ++i) {
        shown += rows[i].us;
        std::printf("  %3zu  %-13s %6.2f  %5.1f%%\n", rows[i].idx, rows[i].k, rows[i].us,
                    100.0 * rows[i].us / sum);
    }
    if (rows.size() > top)
        std::printf("  ...  其余 %zu 个合计 %.2f µs\n", rows.size() - top, sum - shown);
    std::printf("  合计 %.2f µs/步  predict %.1f · infer %.1f · learn %.1f\n", sum, phase_us[0],
                phase_us[1], phase_us[2]);
    std::printf("  自检: Σ per_op %.1f vs 整步 %.1f µs/步 (%+.1f%%)  %s\n", sum, best,
                (sum - best) / best * 100.0, std::fabs((sum - best) / best) <= 0.05 ? "ok" : "FAIL");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<char*> args;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) g_fast = true;
        else args.push_back(argv[i]);
    }
    if (g_fast) std::printf("[fast] tanh → TANH_FAST\n");
    const char* mode = !args.empty() ? args[0] : "--check";
    const int n = args.size() > 1 ? std::atoi(args[1]) : 0;
    if (std::strcmp(mode, "--check") == 0) {
        run_check(n > 0 ? n : 16);
    } else if (std::strcmp(mode, "--protocol") == 0) {
        run_protocol(n > 0 ? n : 16);
    } else if (std::strcmp(mode, "--bench") == 0) {
        run_bench(n > 0 ? n : 200);
    } else if (std::strcmp(mode, "--ops") == 0) {
        run_ops(n > 0 ? n : 64, 100);
    } else {
        std::printf("用法: pc_row_bench [--check|--protocol|--bench|--ops] [B|steps]\n");
        return 2;
    }
    return g_fail ? 1 : 0;
}
