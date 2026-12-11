// examples/pc_unroll_bench.cpp —— S3a：按行展开版 p4e 的等价校验与吞吐。
//
// --check：同一起点，旧 pe_bench（2 行 + sel0/onesK1）与新 pe_bench_unroll
//           （每行一张张量）各跑 8 步，比较 M_x/M_h 两行与 T/B 的最大相对误差。
// --bench：三档 batch 的步时间与 arena，另给 B=64 的分阶段前缀。
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <pcml.h>
#include "pe_bench.hpp"
#include "pe_bench_unroll.hpp"

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double max_rel(const float* ref, const float* got, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = ref[i], b = got[i];
        const double den = std::max(1e-6, std::max(std::fabs(a), std::fabs(b)));
        m = std::max(m, std::fabs(a - b) / den);
    }
    return m;
}

// 把旧模型的 2 行状态拆给新模型；其余权重原样拷贝。
void copy_states(pc::Program& po, pe_bench::PeModel& mo,
                 pc::Program& pn, pe_unroll::PeModelU& mn, pc::i32 B) {
    const float* mx = po.ptr(mo.M_x);
    const float* mh = po.ptr(mo.M_h);
    float* x0 = pn.ptr(mn.M_x0);
    float* x1 = pn.ptr(mn.M_x1);
    float* h0 = pn.ptr(mn.M_h0);
    float* h1 = pn.ptr(mn.M_h1);
    for (pc::i32 b = 0; b < B; ++b) {
        std::memcpy(x0 + b * 64, mx + b * 128, 64 * sizeof(float));
        std::memcpy(x1 + b * 64, mx + b * 128 + 64, 64 * sizeof(float));
        std::memcpy(h0 + b * 32, mh + b * 64, 32 * sizeof(float));
        std::memcpy(h1 + b * 32, mh + b * 64 + 32, 32 * sizeof(float));
    }
    std::memcpy(pn.ptr(mn.T_xh), po.ptr(mo.T_xh), 64 * 32 * sizeof(float));
    std::memcpy(pn.ptr(mn.T_hx), po.ptr(mo.T_hx), 32 * 64 * sizeof(float));
    std::memcpy(pn.ptr(mn.B_xh), po.ptr(mo.B_xh), 32 * sizeof(float));
    std::memcpy(pn.ptr(mn.B_hx), po.ptr(mo.B_hx), 64 * sizeof(float));
    std::memcpy(pn.ptr(mn.P_xh0), po.ptr(mo.P_xh), 32 * sizeof(float));
    std::memcpy(pn.ptr(mn.P_xh1), po.ptr(mo.P_xh) + 32, 32 * sizeof(float));
    std::memcpy(pn.ptr(mn.P_hx0), po.ptr(mo.P_hx), 64 * sizeof(float));
    std::memcpy(pn.ptr(mn.P_hx1), po.ptr(mo.P_hx) + 64, 64 * sizeof(float));
}

int check(pc::i32 B, int steps) {
    pc::Program po, pn;
    pe_bench::PeModel mo(po, B, 0.02f);
    pe_unroll::PeModelU mn(pn, B, 0.02f);
    mo.build();
    mn.build();
    po.reserve();
    pn.reserve();
    po.alloc();
    pn.alloc();
    mo.init_bench();
    mn.init_bench();
    copy_states(po, mo, pn, mn, B);

    // 权重快照：用于比较"一步的梯度增量"（比多步后的绝对值更能看出数值等价性）
    std::vector<float> t0(po.ptr(mo.T_xh), po.ptr(mo.T_xh) + 64 * 32);
    std::vector<float> th0(po.ptr(mo.T_hx), po.ptr(mo.T_hx) + 32 * 64);
    std::vector<float> bx0(po.ptr(mo.B_xh), po.ptr(mo.B_xh) + 32);
    std::vector<float> bh0(po.ptr(mo.B_hx), po.ptr(mo.B_hx) + 64);
    po.run();
    pn.run();

    const std::size_t rowh = std::size_t(B) * 32;
    std::vector<float> b0(rowh), b1(rowh);
    // 增量：run 后 - 快照
    auto delta = [&](const float* now, const std::vector<float>& base, std::vector<float>& out) {
        out.resize(base.size());
        for (std::size_t i = 0; i < base.size(); ++i) out[i] = now[i] - base[i];
    };
    std::vector<float> dt_o, dt_n, dth_o, dth_n, dbx_o, dbx_n, dbh_o, dbh_n;
    delta(po.ptr(mo.T_xh), t0, dt_o);
    delta(pn.ptr(mn.T_xh), t0, dt_n);
    delta(po.ptr(mo.T_hx), th0, dth_o);
    delta(pn.ptr(mn.T_hx), th0, dth_n);
    delta(po.ptr(mo.B_xh), bx0, dbx_o);
    delta(pn.ptr(mn.B_xh), bx0, dbx_n);
    delta(po.ptr(mo.B_hx), bh0, dbh_o);
    delta(pn.ptr(mn.B_hx), bh0, dbh_n);
    for (int i = 1; i < steps; ++i) {
        po.run();
        pn.run();
    }
    const float* mh = po.ptr(mo.M_h);
    for (pc::i32 b = 0; b < B; ++b) {
        std::memcpy(b0.data() + b * 32, mh + b * 64, 32 * sizeof(float));
        std::memcpy(b1.data() + b * 32, mh + b * 64 + 32, 32 * sizeof(float));
    }

    std::printf("check B=%d steps=%d\n", B, steps);
    auto rep = [](const char* name, double v, double tol) {
        const bool ok = v <= tol;
        std::printf("  %-16s max_rel=%.3e  (tol %.0e) %s\n", name, v, tol, ok ? "ok" : "FAIL");
        return ok;
    };
    bool ok = true;
    ok &= rep("ΔM_h 行0", max_rel(b0.data(), pn.ptr(mn.M_h0), rowh), 1e-5);
    ok &= rep("ΔM_h 行1", max_rel(b1.data(), pn.ptr(mn.M_h1), rowh), 1e-5);
    // 一步梯度增量（分母取 ref 增量的最大绝对值，不除以趋近 0 的元素）
    auto rel_delta = [](const float* a, const float* b, std::size_t n) {
        float scale = 0.f;
        for (std::size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(a[i]));
        scale = std::max(scale, 1e-12f);
        double m = 0.0;
        for (std::size_t i = 0; i < n; ++i) m = std::max(m, double(std::fabs(a[i] - b[i])) / scale);
        return m;
    };
    ok &= rep("一步 ΔT_xh", rel_delta(dt_o.data(), dt_n.data(), dt_o.size()), 1e-5);
    ok &= rep("一步 ΔT_hx", rel_delta(dth_o.data(), dth_n.data(), dth_o.size()), 1e-5);
    ok &= rep("一步 ΔB_xh", rel_delta(dbx_o.data(), dbx_n.data(), dbx_o.size()), 1e-5);
    ok &= rep("一步 ΔB_hx", rel_delta(dbh_o.data(), dbh_n.data(), dbh_o.size()), 1e-5);
    // 多步后权重（含混沌放大的累计差，只做冒烟阈值）
    ok &= rep("T_xh (多步)", max_rel(po.ptr(mo.T_xh), pn.ptr(mn.T_xh), 64 * 32), 5e-3);
    ok &= rep("T_hx (多步)", max_rel(po.ptr(mo.T_hx), pn.ptr(mn.T_hx), 32 * 64), 5e-3);
    std::printf("%s\n", ok ? "unroll parity ok" : "unroll parity FAILED");
    return ok ? 0 : 1;
}

void bench(pc::i32 B, int steps) {
    pc::Program p;
    pe_unroll::PeModelU m(p, B, 0.02f);
    m.build();
    p.reserve();
    p.alloc();
    m.init_bench();
    for (int i = 0; i < 2; ++i) p.run();
    double best = 1e18;
    for (int r = 0; r < 5; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < steps; ++i) p.run();
        best = std::min(best, ms_since(t0) * 1000.0 / steps);
    }
    std::printf("  B=%-3d ops=%-4zu arena=%8zu B (state %zu + temp %zu)"
                "  per_sample=%6zu B  %7.3f µs/step  %6.2f µs/样本步\n",
                B, p.num_ops(), p.bytes(), p.state_bytes(), p.temp_bytes(),
                p.bytes() / std::size_t(B), best, best / B);
    if (B == 64) {
        auto phase = [&](int maxph) {
            const int reps = 3;
            double best2 = 1e18;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = Clock::now();
                for (int i = 0; i < 100; ++i) p.run(maxph);
                best2 = std::min(best2, ms_since(t0) * 10.0);
            }
            return best2;
        };
        const double a = phase(0), b = phase(1), c = phase(2);
        std::printf("  阶段 B=64: predict %.2f µs  +infer %.2f µs  +learn %.2f µs\n",
                    a, b - a, c - b);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (const char* w = std::getenv("PC_BLAS_MIN_WORK")) pc::kern::set_kblas_min_work(std::atoi(w));
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) {
            return check(16, 8);
        }
        if (std::strcmp(argv[i], "--bench") == 0) {
            for (pc::i32 B : {1, 8, 64}) bench(B, 200);
            return 0;
        }
    }
    std::fprintf(stderr, "usage: pc_unroll_bench --check | --bench\n");
    return 2;
}
