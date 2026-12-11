// examples/pc_batch.cpp —— S1 批量语义的验收 + p4e 拓扑吞吐基准
//
// 三件事：
//   1. 14 个算子逐个做「批量 vs B 次单样本」差分（含两种 batch 规约）；
//   2. 一个小 MLP 图做同样的差分（覆盖合并 gemm 路径）；
//   3. 把 p4e 拓扑（pe_bench.hpp，125 个 op 的机械改写）在 B=1 与 B=N 下跑，
//      与 S0 基线（研究侧 35.6 µs/样本步）对比吞吐。
//
// 构造约定（和研究侧对齐）：
//   * 每样本信号/中间量用 shb(B, r, c)；
//   * 权重、选择子、批梯度用 sh(r, c)（b=1，共享）；
//   * 梯度按 phase 归属：predict → infer → learn，learn 里 clear 在累加之前。
//
// 用法：pc_batch [B] [steps]           默认 B=8 steps=20
//       pc_batch --dump <json> [B]      导出 14 算子的输入/输出，给 tests/check_ops_numpy.py 对拍

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <atomic>
#include <new>
#include <string>
#include <vector>

#include <pcml.h>
#include "pe_bench.hpp"

// --noalloc 用：只在这个测试二进制里统计 operator new（run() 窗口内必须为 0）。
// atomic 是 constant-initialized，静态初始化阶段也不会出问题。
namespace {
std::atomic<std::size_t> g_new_calls{0};
std::atomic<std::size_t> g_new_bytes{0};
}  // namespace
void* operator new(std::size_t n) {
    ++g_new_calls;
    g_new_bytes += n;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using Clock = std::chrono::steady_clock;

// 批量 ↔ 逐样本的允许相对误差。BLAS 的归约顺序在两种路径下不同，
// 因此不是逐位比较；PC_USE_BLAS=OFF 时朴素循环顺序一致，实际误差应远小于此。
constexpr double kMaxRel = 1e-5;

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

void report(const char* what, double rel) {
    const bool ok = rel <= kMaxRel;
    std::printf("  %-30s max_rel=%.3e  %s\n", what, rel, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<float> plane_of(pc::Program& p, pc::Tens t, pc::i32 s) {
    std::vector<float> v(std::size_t(t.s.plane()));
    std::memcpy(v.data(), p.ptr(t) + std::size_t(s) * std::size_t(t.s.plane()),
                v.size() * sizeof(float));
    return v;
}

// 把 b=1 的张量从 a 拷到 b（形状必须相同）
void copy_shared(pc::Program& from, pc::Program& to, pc::Tens a, pc::Tens b) {
    std::memcpy(to.ptr(b), from.ptr(a), a.s.bytes());
}

// ── 14 算子差分 ────────────────────────────────────────────
struct Ops14 {
    pc::Tens src, src2, w, acc;
    pc::Tens t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;

    void build(pc::Program& p, pc::i32 B) {
        src = p.state("src", pc::shb(B, 3, 4));
        src2 = p.state("src2", pc::shb(B, 3, 4));
        w = p.state("w", pc::sh(4, 3));       // 共享权重
        acc = p.state("acc", pc::sh(1, 4));   // 共享累加器
        t0 = p.temp("t0", pc::shb(B, 3, 4));
        t1 = p.temp("t1", pc::shb(B, 3, 4));
        t2 = p.temp("t2", pc::shb(B, 3, 4));
        t3 = p.temp("t3", pc::shb(B, 3, 4));
        t4 = p.temp("t4", pc::shb(B, 3, 4));
        t5 = p.temp("t5", pc::shb(B, 3, 4));
        t6 = p.temp("t6", pc::shb(B, 3, 4));
        // 参与对数的结果用 state：temp 的存储会被区间复用，跑完后的内容是最后一个占位者
        t7 = p.state("t7", pc::shb(B, 3, 4));
        t8 = p.state("t8", pc::shb(B, 3, 3));
        t9 = p.state("t9", pc::shb(B, 3, 4));
        t10 = p.state("t10", pc::sh(1, 4));
        t11 = p.state("t11", pc::sh(4, 3));

        p.clear(t0);
        p.copy(src, t0);
        p.add(t0, src2, t1);
        p.sub(t1, src, t2);
        p.mul(t2, src2, t3);
        p.mulc(0.5f, t3, t4);
        p.tanh(t4, t5);
        p.one_minus_sq(t5, t6);
        p.clamp(t6, t7, 0.5f);
        p.mm(src, w, t8);                     // (B,3,4)·(4,3)
        p.mmtb(t8, w, t9);                    // (B,3,3)·(3,4)ᵀ → (B,3,4)
        p.sum_rows(t9, t10, false, pc::PH_PREDICT);  // 沿 (batch, 行) 求和 → (1,4)
        p.mmta(src, t8, t11);                 // Σ_s srcᵀ·t8 → (4,3)
        p.axpy(0.25f, t10, acc);              // 共享累加器
        p.plan();
    }
};

void check_ops14(pc::i32 B) {
    pc::Program pb;
    Ops14 vb;
    vb.build(pb, B);
    pb.seed(11);
    pb.fill_uniform(vb.src, -1.f, 1.f);
    pb.fill_uniform(vb.src2, -0.5f, 0.5f);
    pb.fill_uniform(vb.w, -0.5f, 0.5f);
    pb.fill(vb.acc, 0.f);
    pb.run();

    pc::Program p1;
    Ops14 v1;
    v1.build(p1, 1);
    copy_shared(pb, p1, vb.w, v1.w);

    std::vector<std::vector<float>> ref_t7, ref_t8, ref_t9;
    std::vector<float> sum_t10(std::size_t(vb.t10.s.plane()), 0.f);
    std::vector<float> sum_t11(std::size_t(vb.t11.s.plane()), 0.f);
    std::vector<float> sum_acc(std::size_t(vb.acc.s.plane()), 0.f);
    for (pc::i32 s = 0; s < B; ++s) {
        auto x = plane_of(pb, vb.src, s);
        auto x2 = plane_of(pb, vb.src2, s);
        p1.fill_sample(v1.src, 0, x.data());
        p1.fill_sample(v1.src2, 0, x2.data());
        p1.fill(v1.acc, 0.f);
        p1.run();
        ref_t7.push_back(plane_of(p1, v1.t7, 0));
        ref_t8.push_back(plane_of(p1, v1.t8, 0));
        ref_t9.push_back(plane_of(p1, v1.t9, 0));
        auto a10 = plane_of(p1, v1.t10, 0);
        auto a11 = plane_of(p1, v1.t11, 0);
        auto a12 = plane_of(p1, v1.acc, 0);
        for (std::size_t i = 0; i < sum_t10.size(); ++i) sum_t10[i] += a10[i];
        for (std::size_t i = 0; i < sum_t11.size(); ++i) sum_t11[i] += a11[i];
        for (std::size_t i = 0; i < sum_acc.size(); ++i) sum_acc[i] += a12[i];
    }

    double w7 = 0, w8 = 0, w9 = 0;
    for (pc::i32 s = 0; s < B; ++s) {
        w7 = std::max(w7, rel_of(plane_of(pb, vb.t7, s).data(), ref_t7[std::size_t(s)].data(),
                                 std::size_t(vb.t7.s.plane())));
        w8 = std::max(w8, rel_of(plane_of(pb, vb.t8, s).data(), ref_t8[std::size_t(s)].data(),
                                 std::size_t(vb.t8.s.plane())));
        w9 = std::max(w9, rel_of(plane_of(pb, vb.t9, s).data(), ref_t9[std::size_t(s)].data(),
                                 std::size_t(vb.t9.s.plane())));
    }
    report("14ops: 逐元素链 t7", w7);
    report("14ops: mm 合并 t8", w8);
    report("14ops: mmtb 合并 t9", w9);
    report("14ops: sum_rows 规约", rel_of(pb.ptr(vb.t10), sum_t10.data(), sum_t10.size()));
    report("14ops: mmta 批量规约", rel_of(pb.ptr(vb.t11), sum_t11.data(), sum_t11.size()));
    // axpy 在批量下只执行一次（dst.b==as.b==1），参考侧是"逐样本各加一次"再求和，
    // 因此批量结果应等于 0.25·Σ_s t10_s，而不是 Σ_s acc_s。
    std::vector<float> expect_acc = sum_t10;
    for (auto& v : expect_acc) v *= 0.25f;
    report("14ops: axpy 规约", rel_of(pb.ptr(vb.acc), expect_acc.data(), expect_acc.size()));
    (void)sum_acc;
}

// ── 小 MLP 图差分 ─────────────────────────────────────────
struct Mlp {
    pc::Tens x, y, W1, W2;
    pc::Tens z1, a1, z2, e, g, dsq, dz1, dW1, dW2;

    void build(pc::Program& p, pc::i32 B, float lr) {
        x = p.state("x", pc::shb(B, 4, 3));
        y = p.state("y", pc::shb(B, 4, 3));
        W1 = p.state("W1", pc::sh(3, 5));
        W2 = p.state("W2", pc::sh(5, 3));
        z1 = p.temp("z1", pc::shb(B, 4, 5));
        a1 = p.temp("a1", pc::shb(B, 4, 5));
        z2 = p.state("z2", pc::shb(B, 4, 3));   // 参与对数
        e = p.temp("e", pc::shb(B, 4, 3));
        g = p.temp("g", pc::shb(B, 4, 5));
        dsq = p.temp("dsq", pc::shb(B, 4, 5));
        dz1 = p.temp("dz1", pc::shb(B, 4, 5));
        dW1 = p.state("dW1", pc::sh(3, 5));     // 参与对数
        dW2 = p.state("dW2", pc::sh(5, 3));

        p.mm(x, W1, z1, false, pc::PH_PREDICT);
        p.tanh(z1, a1, pc::PH_PREDICT);
        p.mm(a1, W2, z2, false, pc::PH_PREDICT);
        p.sub(z2, y, e, pc::PH_PREDICT);
        p.mmtb(e, W2, g, false, pc::PH_INFER);          // e·W2ᵀ
        p.one_minus_sq(a1, dsq, pc::PH_INFER);
        p.mul(g, dsq, dz1, pc::PH_INFER);               // dz1 = e·W2ᵀ ⊙ (1-a1²)
        p.clear(dW1, pc::PH_LEARN);
        p.clear(dW2, pc::PH_LEARN);
        p.mmta(x, dz1, dW1, false, pc::PH_LEARN);       // Σ_s xᵀ·dz1 → (3,5)
        p.mmta(a1, e, dW2, false, pc::PH_LEARN);        // Σ_s a1ᵀ·e  → (5,3)
        p.axpy(lr, dW1, W1, pc::PH_LEARN);
        p.axpy(lr, dW2, W2, pc::PH_LEARN);
        p.plan();
    }
};

void check_mlp(pc::i32 B) {
    pc::Program pb;
    Mlp vb;
    vb.build(pb, B, 0.f);   // lr=0：参考侧逐样本跑，不能有跨样本的权重更新
    pb.seed(23);
    pb.fill_uniform(vb.x, -1.f, 1.f);
    pb.fill_uniform(vb.y, -1.f, 1.f);
    pb.fill_uniform(vb.W1, -0.4f, 0.4f);
    pb.fill_uniform(vb.W2, -0.4f, 0.4f);
    pb.run();

    pc::Program p1;
    Mlp v1;
    v1.build(p1, 1, 0.f);
    copy_shared(pb, p1, vb.W1, v1.W1);
    copy_shared(pb, p1, vb.W2, v1.W2);

    std::vector<float> sum_dW1(std::size_t(vb.dW1.s.plane()), 0.f);
    std::vector<float> sum_dW2(std::size_t(vb.dW2.s.plane()), 0.f);
    double wz = 0;
    for (pc::i32 s = 0; s < B; ++s) {
        auto xs = plane_of(pb, vb.x, s);
        auto ys = plane_of(pb, vb.y, s);
        p1.fill_sample(v1.x, 0, xs.data());
        p1.fill_sample(v1.y, 0, ys.data());
        p1.run();
        wz = std::max(wz, rel_of(plane_of(pb, vb.z2, s).data(),
                                 plane_of(p1, v1.z2, 0).data(),
                                 std::size_t(vb.z2.s.plane())));
        auto d1 = plane_of(p1, v1.dW1, 0);
        auto d2 = plane_of(p1, v1.dW2, 0);
        for (std::size_t i = 0; i < sum_dW1.size(); ++i) sum_dW1[i] += d1[i];
        for (std::size_t i = 0; i < sum_dW2.size(); ++i) sum_dW2[i] += d2[i];
    }
    report("mlp: 预测 z2（合并 gemm）", wz);
    report("mlp: dW1 = Σ_s xᵀdz1", rel_of(pb.ptr(vb.dW1), sum_dW1.data(), sum_dW1.size()));
    report("mlp: dW2 = Σ_s a1ᵀe", rel_of(pb.ptr(vb.dW2), sum_dW2.data(), sum_dW2.size()));
}

// ── p4e 拓扑：批量 vs 逐样本 ──────────────────────────────
void check_pe(pc::i32 B) {
    pc::Program pb;
    pe_bench::PeModel mb(pb, B, 0.f, true);   // lr=0：只比梯度/后验，不比权重更新
    mb.build();
    pb.reserve();
    pb.alloc();
    mb.init_bench();
    // 先快照每样本的输入状态：run() 的 infer 阶段会就地更新 M_h，
    // 事后从 pb 里读到的已经是后验，参考侧再更新一次就双重更新了。
    std::vector<std::vector<float>> snap_x, snap_h;
    for (pc::i32 s = 0; s < B; ++s) {
        snap_x.push_back(plane_of(pb, mb.M_x, s));
        snap_h.push_back(plane_of(pb, mb.M_h, s));
    }
    pb.run();

    pc::Program pr;
    pe_bench::PeModel mr(pr, 1, 0.f, true);
    mr.build();
    pr.reserve();
    pr.alloc();
    copy_shared(pb, pr, mb.T_xh, mr.T_xh);
    copy_shared(pb, pr, mb.B_xh, mr.B_xh);
    copy_shared(pb, pr, mb.P_xh, mr.P_xh);
    copy_shared(pb, pr, mb.T_hx, mr.T_hx);
    copy_shared(pb, pr, mb.B_hx, mr.B_hx);
    copy_shared(pb, pr, mb.P_hx, mr.P_hx);
    copy_shared(pb, pr, mb.sel0, mr.sel0);
    copy_shared(pb, pr, mb.onesK1, mr.onesK1);

    auto zeros = [](std::size_t n) { return std::vector<float>(n, 0.f); };
    std::vector<float> sdT_xh = zeros(std::size_t(mb.dT_xh_78.s.plane()));
    std::vector<float> sdT_hx = zeros(std::size_t(mb.dT_hx_105.s.plane()));
    std::vector<float> sdB_xh = zeros(std::size_t(mb.dB_xh_81.s.plane()));
    std::vector<float> sdB_hx = zeros(std::size_t(mb.dB_hx_108.s.plane()));
    double wMx = 0, wMh = 0;

    for (pc::i32 s = 0; s < B; ++s) {
        pr.fill_sample(mr.M_x, 0, snap_x[std::size_t(s)].data());
        pr.fill_sample(mr.M_h, 0, snap_h[std::size_t(s)].data());
        pr.run();
        auto a = plane_of(pr, mr.dT_xh_78, 0);
        auto b1 = plane_of(pr, mr.dT_hx_105, 0);
        auto c = plane_of(pr, mr.dB_xh_81, 0);
        auto d = plane_of(pr, mr.dB_hx_108, 0);
        for (std::size_t i = 0; i < sdT_xh.size(); ++i) sdT_xh[i] += a[i];
        for (std::size_t i = 0; i < sdT_hx.size(); ++i) sdT_hx[i] += b1[i];
        for (std::size_t i = 0; i < sdB_xh.size(); ++i) sdB_xh[i] += c[i];
        for (std::size_t i = 0; i < sdB_hx.size(); ++i) sdB_hx[i] += d[i];
        wMx = std::max(wMx, rel_of(plane_of(pb, mb.M_x, s).data(),
                                   plane_of(pr, mr.M_x, 0).data(),
                                   std::size_t(mb.M_x.s.plane())));
        wMh = std::max(wMh, rel_of(plane_of(pb, mb.M_h, s).data(),
                                   plane_of(pr, mr.M_h, 0).data(),
                                   std::size_t(mb.M_h.s.plane())));
    }
    report("pe: 后验 M_x", wMx);
    report("pe: 后验 M_h", wMh);
    report("pe: dT_xh = Σ_s", rel_of(pb.ptr(mb.dT_xh_78), sdT_xh.data(), sdT_xh.size()));
    report("pe: dT_hx = Σ_s", rel_of(pb.ptr(mb.dT_hx_105), sdT_hx.data(), sdT_hx.size()));
    report("pe: dB_xh = Σ_s", rel_of(pb.ptr(mb.dB_xh_81), sdB_xh.data(), sdB_xh.size()));
    report("pe: dB_hx = Σ_s", rel_of(pb.ptr(mb.dB_hx_108), sdB_hx.data(), sdB_hx.size()));
}

// ── 吞吐 ──────────────────────────────────────────────────
struct PeEnv {
    pc::Program p;
    pe_bench::PeModel m;
    explicit PeEnv(pc::i32 B) : m(p, B, 0.02f) { m.build(); }
};

void bench_pe(pc::i32 B, int steps) {
    pc::Program p;
    pe_bench::PeModel m(p, B, 0.02f);
    m.build();          // build 只构图，不分配
    p.reserve();        // S2：布局固定后 alloc 一次，之后 run() 零分配
    p.alloc();
    m.init_bench();
    for (int i = 0; i < 2; ++i) p.run();   // warmup
    auto t0 = Clock::now();
    for (int i = 0; i < steps; ++i) p.run();
    const double ms = ms_since(t0);
    const double per_step = ms / steps;
    std::printf("  B=%-3d steps=%-3d ops=%-4zu arena=%8zu B (state %zu + temp %zu)"
                "  per_sample=%6zu B  %8.3f ms  %7.3f ms/step  %6.2f µs/样本步\n",
                B, steps, p.num_ops(), p.bytes(), p.state_bytes(), p.temp_bytes(),
                p.bytes() / std::size_t(B), ms, per_step, per_step * 1000.0 / B);
    // 分阶段耗时（run(max_phase) 只跑该阶段及之前的 op，所以按阶段前缀可归因：
    // predict = run(0)，infer 增量 = run(1)-run(0)，learn 增量 = run(2)-run(1)）
    double t[3] = {1e18, 1e18, 1e18};
    for (int rep = 0; rep < 3; ++rep)
        for (int ph = 0; ph < 3; ++ph) {
            const auto a = Clock::now();
            for (int i = 0; i < steps; ++i) p.run(ph);
            const double us = ms_since(a) * 1000.0 / steps;
            if (us < t[ph]) t[ph] = us;
        }
    const double mb = double(p.traffic_bytes()) / (1024.0 * 1024.0);
    std::printf("       阶段: predict %6.1f µs/step | infer %6.1f µs/step | learn %6.1f µs/step"
                " | 流量 %.2f MB/步 → %.1f GB/s\n",
                t[0], t[1] - t[0], t[2] - t[1], mb, mb / (per_step * 1e-3) / 1024.0);
}


// ── 逐 op 计时（S3 的输入）────────────────────────────────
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
    }
    return "?";
}

std::string shape_str(pc::Shape s) {
    char buf[64];
    if (s.b == 1) std::snprintf(buf, sizeof buf, "%d×%d", s.r, s.c);
    else std::snprintf(buf, sizeof buf, "B%d:%d×%d", s.b, s.r, s.c);
    return std::string(buf);
}

void run_ops(pc::i32 B, int steps) {
    PeEnv env(B);
    env.p.reserve(64, true);
    env.p.alloc();
    env.m.init_bench();
    for (int i = 0; i < 8; ++i) env.p.run();   // 预热

    // 参考：不插计时的整步时间（取 5 次最小值）
    double best = 1e18;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = Clock::now();
        for (int i = 0; i < steps; ++i) env.p.run();
        best = std::min(best, ms_since(t0) * 1000.0 / steps);
    }

    // 计时窗口有 ~1–2% 的系统性开销，单轮噪声会让 Σ 自检抖动；
    // 逐 op 跑 5 轮取「最小」，与整步 best（同样是最小值）同一口径。
    const int reps = 5;
    std::vector<double> us(env.p.num_ops(), 1e18), once(env.p.num_ops(), 0.0);
    for (int r = 0; r < reps; ++r) {
        std::fill(once.begin(), once.end(), 0.0);
        for (int i = 0; i < steps; ++i) env.p.run_profiled(pc::PH_LEARN, once.data());
        for (std::size_t i = 0; i < us.size(); ++i) us[i] = std::min(us[i], once[i] / steps);
    }

    struct Row {
        double us;
        std::size_t idx;
        const char* k;
        std::string dst;
        int ph;
    };
    std::vector<Row> rows;
    double phase_us[3] = {0, 0, 0};
    const auto& ops = env.p.ops();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const double u = us[i];
        const Row r{u, i, kernel_name(ops[i].k), env.p.name(ops[i].d), ops[i].phase};
        rows.push_back(r);
        phase_us[ops[i].phase] += u;
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.us > b.us; });

    std::printf("\n[ops] p4e 拓扑 B=%d：逐 op 计时（%d 步，只用于排序；timer 开销约 2–3%%）\n",
                B, steps);
    std::printf("  idx  kernel        dst                  µs/步    占比\n");
    const std::size_t top = std::min<std::size_t>(rows.size(), 30);
    double shown = 0.0, sum = 0.0;
    for (const Row& r : rows) sum += r.us;
    for (std::size_t i = 0; i < top; ++i) {
        const Row& r = rows[i];
        shown += r.us;
        std::printf("  %3zu  %-12s  %-20s %6.2f  %5.1f%%\n", r.idx, r.k, r.dst.c_str(), r.us,
                    100.0 * r.us / sum);
    }
    if (rows.size() > top)
        std::printf("  ...  其余 %zu 个 op 合计 %6.2f µs  %5.1f%%\n", rows.size() - top,
                    sum - shown, 100.0 * (sum - shown) / sum);
    std::printf("  合计 %6.2f µs/步   predict %.1f · infer %.1f · learn %.1f\n", sum,
                phase_us[0], phase_us[1], phase_us[2]);

    // 自检：Σ per_op 应与整步时间同量级（±5%），否则说明计时窗口套错了
    const double err = (sum - best) / best * 100.0;
    const bool ok = std::fabs(err) <= 5.0;
    std::printf("  自检: Σ per_op %.1f vs 整步 %.1f µs/步（%+.1f%%）  %s\n", sum, best, err,
                ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// ── 零分配 + alloc/bind 等价（ctest pc_batch_noalloc）─────────────
std::vector<float> snapshot_states(pc::Program& p) {
    std::vector<float> v;
    for (const auto& e : p.layout())
        if (e.is_state) {
            const float* src = p.data() + e.off / sizeof(float);
            v.insert(v.end(), src, src + e.s.n());
        }
    return v;
}

void run_noalloc(pc::i32 B, int steps) {
    std::printf("[noalloc] B=%d steps=%d\n", B, steps);
    pc::usize arena_true = 0;
    std::vector<float> snaps[2];
    for (int mode = 0; mode < 2; ++mode) {
        PeEnv env(B);
        env.p.reserve(64, true);
        void* raw = nullptr;
        if (mode == 0) {
            env.p.alloc();
            arena_true = env.p.arena_bytes();
            // 64B 对齐只有「每个张量的 offset 也是 64B 倍数」时才有向量化意义
            bool aligned = true;
            for (const auto& e : env.p.layout())
                if (e.off % 64 != 0) aligned = false;
            std::printf("  layout: 全部 %zu 个张量 offset 64B 对齐  %s\n", env.p.layout().size(),
                        aligned ? "ok" : "FAIL");
            if (!aligned) ++g_fail;
        } else {
            const pc::usize n = env.p.arena_bytes() ? env.p.arena_bytes() : 64;
            if (posix_memalign(&raw, 64, n) != 0) {
                std::printf("  %s: posix_memalign 失败\n", mode ? "bind" : "alloc");
                ++g_fail;
                return;
            }
            env.p.bind(static_cast<float*>(raw), n);
        }
        env.m.init_bench();
        for (int i = 0; i < 8; ++i) env.p.run();   // 预热：吸收 BLAS 首次内部缓冲分配
        const std::size_t c0 = g_new_calls.load();
        float* const d0 = env.p.data();
        for (int i = 0; i < steps; ++i) env.p.run();
        const std::size_t c1 = g_new_calls.load();
        const bool same_ptr = env.p.data() == d0;
        if (c1 != c0 || !same_ptr) {
            ++g_fail;
            std::printf("  %s: run() 内分配了 %zu 次 / base 变动 %s → FAIL\n",
                        mode ? "bind" : "alloc", c1 - c0, same_ptr ? "否" : "是");
        } else {
            std::printf("  %s: run() 内 operator new = 0，base 不变  ok\n",
                        mode ? "bind " : "alloc");
        }
        snaps[mode] = snapshot_states(env.p);
        if (raw) std::free(raw);
    }
    {
        // reuse=false 的账：同一张图、不共享临时空间
        PeEnv e2(B);
        e2.p.reserve(64, false);
        std::printf("  arena(reuse=true)=%zu B  arena(reuse=false)=%zu B  per_sample(false)=%zu B\n",
                    arena_true, e2.p.arena_bytes(), e2.p.arena_bytes() / std::size_t(B));
    }
    if (snaps[0].size() != snaps[1].size() ||
        std::memcmp(snaps[0].data(), snaps[1].data(), snaps[0].size() * sizeof(float)) != 0) {
        ++g_fail;
        std::printf("  alloc 版与 bind 版结果不同 → FAIL\n");
    } else {
        std::printf("  alloc 版与 bind 版逐字节相同（%zu 个 float）  ok\n", snaps[0].size());
    }
}

// ───────────────────────── numpy 对拍素材 ─────────────────────────
// 把 14 个 kernel 各跑一次（含广播、沿 batch 求和、转置 matmul），
// 把「初始值 / op 序列 / 最终值」dump 成 JSON；python 侧按同一 op 序列重放并与 numpy 比对。
void dump_json(const char* path, pc::i32 B) {
    pc::Program p;
    struct T { const char* name; pc::Tens t; };
    std::vector<T> ts;
    auto st = [&](const char* name, pc::Shape s) {
        pc::Tens t = p.state(name, s);
        ts.push_back(T{name, t});
        return t;
    };
    auto sb = [B](pc::i32 r, pc::i32 c) { return pc::shb(B, r, c); };

    pc::Tens x = st("x", sb(4, 3)), wb = st("wb", pc::sh(4, 3)), w = st("w", pc::sh(3, 5)),
             Tb = st("T", pc::sh(3, 5)), sel0 = st("sel0", pc::sh(1, 4)),
             onesK1 = st("onesK1", pc::sh(3, 1));
    pc::Tens c0 = st("c0", sb(2, 3)), cp = st("cp", sb(4, 3));
    pc::Tens s1 = st("s1", sb(4, 3)), s2 = st("s2", sb(4, 3)), s3 = st("s3", sb(4, 3)),
             s4 = st("s4", sb(4, 3)), s5 = st("s5", sb(4, 3)), s6 = st("s6", sb(4, 3)),
             s7 = st("s7", sb(4, 3));
    pc::Tens r1 = st("r1", sb(1, 3)), ay = st("ay", sb(4, 3));
    pc::Tens g1 = st("g1", sb(4, 5)), g2 = st("g2", sb(4, 3));
    pc::Tens r2 = st("r2", pc::sh(3, 5)), r3 = st("r3", pc::sh(1, 3)), r4 = st("r4", pc::sh(1, 3));
    pc::Tens z0 = st("z0", sb(1, 3)), rep = st("rep", sb(3, 3));
    // S3b 新算子
    pc::Tens et = st("et", sb(2, 3)), et0 = st("et0", sb(1, 3)), rb = st("rb", sb(2, 3)),
             emb = st("emb", sb(3, 3)), y = st("y", sb(4, 3)), dv = st("dv", sb(4, 3)),
             rc = st("rc", sb(4, 3)), sg = st("sg", sb(4, 3)), dg = st("dg", sb(4, 3)),
             d2 = st("d2", sb(4, 3)), cc = st("cc", sb(2, 3)), sh = st("sh", sb(2, 3)),
             ps = st("ps", sb(1, 3)), pe = st("pe", sb(1, 3)), pp = st("pp", sb(1, 3)),
             tf = st("tf", sb(4, 3));

    std::vector<std::array<const char*, 4>> ops;   // {op, a, b, d}
    std::vector<float> vals;                       // 与 ops 对齐的标量（scale/axpy/clamp）
    auto reg = [&](const char* op, const char* a, const char* b, const char* d, float v) {
        ops.push_back({op, a, b, d});
        vals.push_back(v);
    };

    p.clear(c0);                              reg("clear", "", "", "c0", 0.f);
    p.copy(x, cp);                            reg("copy", "x", "", "cp", 0.f);
    p.add(x, wb, s1);                         reg("add", "x", "wb", "s1", 0.f);
    p.sub(x, wb, s2);                         reg("sub", "x", "wb", "s2", 0.f);
    p.mul(x, wb, s3);                         reg("mul", "x", "wb", "s3", 0.f);
    p.mulc(0.5f, x, s4);                      reg("mulc", "x", "", "s4", 0.5f);
    p.tanh(x, s5);                            reg("tanh", "x", "", "s5", 0.f);
    p.one_minus_sq(s5, s6);                   reg("one_minus_sq", "s5", "", "s6", 0.f);
    p.clamp(x, s7, 0.3f);                     reg("clamp", "x", "", "s7", 0.3f);
    p.sum_rows(x, r1, false, pc::PH_PREDICT); reg("sum_rows", "x", "", "r1", 0.f);
    p.axpy(2.f, x, ay);                       reg("axpy", "x", "", "ay", 2.f);
    p.mm(x, w, g1);                           reg("mm", "x", "w", "g1", 0.f);
    p.mmtb(g1, Tb, g2);                       reg("mmtb", "g1", "T", "g2", 0.f);
    p.mmta(x, g1, r2);                        reg("mmta", "x", "g1", "r2", 0.f);
    p.sum_rows(x, r3, false, pc::PH_PREDICT); reg("sum_rows", "x", "", "r3", 0.f);
    p.clear(r4);                              reg("clear", "", "", "r4", 0.f);
    p.axpy(1.f, r1, r4);                      reg("axpy", "r1", "", "r4", 1.f);
    p.mm(sel0, x, z0);                        reg("mm", "sel0", "x", "z0", 0.f);
    p.mm(onesK1, z0, rep);                    reg("mm", "onesK1", "z0", "rep", 0.f);
    p.extract_row(et, et0, 0);                reg("extract_row", "et", "", "et0", 0.f);
    p.row_broadcast(r1, rb);                  reg("row_broadcast", "r1", "", "rb", 0.f);
    p.embed_row0(r1, emb);                    reg("embed_row0", "r1", "", "emb", 0.f);
    p.div(x, y, dv);                          reg("div", "x", "y", "dv", 0.f);
    p.recip(x, rc);                           reg("recip", "x", "", "rc", 0.f);
    p.sigmoid(x, sg);                         reg("sigmoid", "x", "", "sg", 0.f);
    p.d_sigmoid(sg, dg);                      reg("d_sigmoid", "sg", "", "dg", 0.f);
    p.d2_tanh(s5, s5, d2);                    reg("d2_tanh", "s5", "s5", "d2", 0.f);
    p.concat(r1, r3, cc);                     reg("concat", "r1", "r3", "cc", 0.f);
    p.shift(et, sh);                          reg("shift", "et", "", "sh", 0.f);
    p.p_update(ps, pe, pp);                   reg("p_update", "ps", "pe", "pp", 0.f);
    p.tanh_fast(x, tf);                       reg("tanh_fast", "x", "", "tf", 0.f);
    p.plan();   // ptr() 要求布局已定：先 build 全部 op 再 plan，然后才能填初值

    // 确定性初值（两侧都以 dump 出来的 init 为准，平台差异无关紧要）
    for (std::size_t k = 0; k < ts.size(); ++k) {
        float* q = p.ptr(ts[k].t);
        const int n = ts[k].t.s.n();
        for (int i = 0; i < n; ++i) q[i] = 0.6f + 0.35f * float(std::sin(0.7 * i + 0.3 * double(k)));
    }
    std::memset(p.ptr(sel0), 0, sel0.s.bytes());
    p.ptr(sel0)[0] = 1.f;
    std::memset(p.ptr(onesK1), 0, onesK1.s.bytes());
    for (int i = 0; i < onesK1.s.n(); ++i) p.ptr(onesK1)[i] = 1.f;


    std::vector<std::vector<float>> init;
    init.reserve(ts.size());
    for (const T& e : ts) init.emplace_back(p.ptr(e.t), p.ptr(e.t) + e.t.s.n());

    p.run();

    FILE* f = std::fopen(path, "w");
    if (!f) { std::perror(path); std::exit(2); }
    auto put = [&](const float* q, int n) {
        std::fprintf(f, "[");
        for (int i = 0; i < n; ++i) std::fprintf(f, i ? ",%.9g" : "%.9g", double(q[i]));
        std::fprintf(f, "]");
    };
    std::fprintf(f, "{\"B\":%d,\"ops\":[", B);
    for (std::size_t i = 0; i < ops.size(); ++i)
        std::fprintf(f, "%s{\"op\":\"%s\",\"a\":\"%s\",\"b\":\"%s\",\"d\":\"%s\",\"v\":%.9g}",
                     i ? "," : "", ops[i][0], ops[i][1], ops[i][2], ops[i][3], double(vals[i]));
    std::fprintf(f, "],\"tensors\":[");
    for (std::size_t k = 0; k < ts.size(); ++k) {
        const pc::Shape s = ts[k].t.s;
        std::fprintf(f, "%s{\"name\":\"%s\",\"shape\":[%d,%d,%d],\"init\":", k ? "," : "",
                     ts[k].name, s.b, s.r, s.c);
        put(init[k].data(), s.n());
        std::fprintf(f, ",\"final\":");
        put(p.ptr(ts[k].t), s.n());
        std::fprintf(f, "}");
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
    std::printf("dump: %s (B=%d, %zu op, %zu tensor)\n", path, B, ops.size(), ts.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[1], "--dump") == 0) {
        dump_json(argv[2], argc > 3 ? pc::i32(std::atoi(argv[3])) : 16);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--noalloc") == 0) {
        run_noalloc(argc > 2 ? pc::i32(std::atoi(argv[2])) : 64, argc > 3 ? std::atoi(argv[3]) : 20);
        return g_fail != 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--ops") == 0) {
        run_ops(argc > 2 ? pc::i32(std::atoi(argv[2])) : 64, argc > 3 ? std::atoi(argv[3]) : 200);
        return g_fail != 0;
    }
    if (const char* w = std::getenv("PC_BLAS_MIN_WORK")) pc::kern::set_kblas_min_work(std::atoi(w));
    const pc::i32 B = argc > 1 ? pc::i32(std::atoi(argv[1])) : 8;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 20;
    if (B < 1 || B > 256) {
        std::fprintf(stderr, "usage: pc_batch [B<=256] [steps]\n");
        return 2;
    }
#ifdef PC_USE_BLAS
    const char* blas = "on";
#else
    const char* blas = "off";
#endif
    std::printf("pc_batch: B=%d steps=%d BLAS=%s\n", B, steps, blas);

    std::printf("[check] 14 算子差分（批量 vs %d 次单样本）\n", B);
    check_ops14(B);
    std::printf("[check] MLP 图差分\n");
    check_mlp(B);
    std::printf("[check] p4e 拓扑差分\n");
    check_pe(B);

    std::printf("[bench] p4e 拓扑（op 数见下表 ops= 列）\n");
    bench_pe(1, steps);
    bench_pe(8, steps);
    bench_pe(64, steps);
    if (B != 1 && B != 8 && B != 64) bench_pe(B, steps);

    if (g_fail != 0) {
        std::printf("PC_BATCH_CHECK FAIL (%d)\n", g_fail);
        return 1;
    }
    std::printf("PC_BATCH_CHECK ok\n");
    return 0;
}
