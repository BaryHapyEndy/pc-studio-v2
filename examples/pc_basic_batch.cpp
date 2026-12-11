// pc_basic 的批量镜像：同一个图（gen/model_batch.hpp），三种用法
//
//   pc_basic_batch [steps] [every]        B=1，输出格式与 pc_basic 逐字节相同
//                                         （tests/check_b1_identical.sh 直接 diff 两份 stdout）
//   pc_basic_batch --batch <B> <steps> [every]
//                                         批量跑，打印 Σ_s F/E0/E1 与内存账
//   pc_basic_batch --check <B> <steps> [every]
//                                         B 路批量 vs B 个单样本模型锁步对照（S2 验收：
//                                         检查点相对误差 ≤ 1e-5）
//   pc_basic_batch --bench <B> <steps>    只测吞吐（µs/step、µs/样本步）
//
// 数据流与 pc_basic 完全一致：3 个随机频率正弦叠加、归一化到 [-1,1]；
// 第 s 个样本用 seed 11+s 的流，权重 T1 在 B 路之间共享。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <pcml.h>
#include "gen/model.hpp"
#include "gen/model_batch.hpp"

using namespace pc;

namespace {

constexpr double kMaxRel = 1e-5;   // 与 pc_batch 的批量差分阈值一致

// 与 pc_basic.cpp 里逐字相同的流（种子不同则样本不同）
struct Stream {
    std::mt19937 rng;
    int N;
    std::vector<float> v;
    explicit Stream(int n, uint32_t seed = 11) : rng(seed), N(n), v(size_t(n)) {}
    float u(float lo, float hi) {
        return lo + (hi - lo) * float(double(rng()) / 4294967296.0);
    }
    void next() {
        std::fill(v.begin(), v.end(), 0.f);
        for (int f = 0; f < 3; ++f) {
            const float a = u(-1, 1), b = u(-1, 1);
            const int q = 1 + int(u(0, 3));
            for (int i = 0; i < N; ++i) {
                const double t = 2.0 * 3.14159265358979323846 * double(i) / double(N);
                v[size_t(i)] += a * float(std::sin(q * t)) + b * float(std::cos((q + 1) * t));
            }
        }
        float m = 0.f;
        for (float x : v) m = std::max(m, std::abs(x));
        for (float& x : v) x /= (m > 0.f ? m : 1.f);
    }
};

float sumsq(Program& pr, Tens t) {
    const float* p = pr.ptr(t);
    float s = 0.f;
    for (i32 i = 0; i < t.s.n(); ++i) s += p[i] * p[i];
    return s;
}

// 把 src 的 plane s 原样拷到 dst 的 plane 0（单样本参考侧用）
void copy_plane(Program& dst, Tens dt, Program& src, Tens st, i32 s) {
    const i32 n = st.s.plane();
    std::memcpy(dst.ptr(dt), src.ptr(st) + s * n, std::size_t(n) * sizeof(float));
}

struct Batch {
    gen_model_batch::Model m;
    explicit Batch(i32 B) : m(B) {}
    void build_and_alloc() {
        gen_model_batch::build(m);
        m.pr.reserve();
        m.pr.alloc();
    }
};

void run_plain(i32 B, int steps, int every) {
    Batch b(B);
    b.build_and_alloc();
    gen_model_batch::init(b.m, 42);
    Program& pr = b.m.pr;
    std::printf("# ops=%zu arena=%zu B (state %zu + temp %zu)\n", pr.num_ops(), pr.bytes(),
                pr.state_bytes(), pr.temp_bytes());
    std::printf("# step  F          E0         E1\n");
    const i32 inW = 64;
    std::vector<Stream> st;
    st.reserve(std::size_t(B));
    for (i32 s = 0; s < B; ++s) st.emplace_back(inW, 11u + uint32_t(s));
    float* x = pr.ptr(b.m.x);
    for (int it = 0; it < steps; ++it) {
        if (it % 20 == 0) {
            for (i32 s = 0; s < B; ++s) {
                st[size_t(s)].next();
                std::memcpy(x + std::size_t(s) * inW, st[size_t(s)].v.data(),
                            std::size_t(inW) * sizeof(float));
            }
        }
        pr.run((it % 20) == 19 ? PH_LEARN : PH_INFER);
        if (it % every == 0 || it == steps - 1) {
            const float e0 = sumsq(pr, b.m.E0), e1 = sumsq(pr, b.m.E1);
            std::printf("%6d  %.6g  %.6g  %.6g\n", it, double(e0 + e1), double(e0), double(e1));
        }
    }
}

// B 路批量 vs B 个单样本模型锁步对照
int run_check(i32 B, int steps, int every) {
    Batch b(B);
    b.build_and_alloc();
    gen_model_batch::init(b.m, 42);
    Program& pb = b.m.pr;

    // B 个单样本参考模型：与 pc_basic 用同一份 gen/model.hpp
    std::vector<std::unique_ptr<gen_model::Model>> ref;
    for (i32 s = 0; s < B; ++s) {
        auto m = std::make_unique<gen_model::Model>();
        gen_model::build(*m);          // 内部 plan()
        gen_model::init(*m, 42);
        // 共享权重从批量模型抄（B>1 时 RNG 抽取次数不同，初值不能各算各的）
        std::memcpy(m->pr.ptr(m->t3), pb.ptr(b.m.T1), std::size_t(1024 * 64) * sizeof(float));
        // 每样本初值：批量模型第 s 片 → 单样本模型
        copy_plane(m->pr, m->t0, pb, b.m.x, s);
        copy_plane(m->pr, m->t1, pb, b.m.M0, s);
        copy_plane(m->pr, m->t2, pb, b.m.M1, s);
        copy_plane(m->pr, m->t4, pb, b.m.B1, 0);   // 共享偏置：每路同一份
        copy_plane(m->pr, m->t5, pb, b.m.P0, s);
        copy_plane(m->pr, m->t6, pb, b.m.d0, s);
        copy_plane(m->pr, m->t7, pb, b.m.E0, s);
        copy_plane(m->pr, m->t8, pb, b.m.g0, s);
        copy_plane(m->pr, m->t9, pb, b.m.E1, s);
        ref.push_back(std::move(m));
    }

    std::vector<Stream> st;
    st.reserve(std::size_t(B));
    for (i32 s = 0; s < B; ++s) st.emplace_back(64, 11u + uint32_t(s));
    float* x = pb.ptr(b.m.x);

    float* ref_x = nullptr;
    double worst = 0.0;
    int checks = 0;
    for (int it = 0; it < steps; ++it) {
        if (it % 20 == 0) {
            for (i32 s = 0; s < B; ++s) {
                st[size_t(s)].next();
                std::memcpy(x + std::size_t(s) * 64, st[size_t(s)].v.data(),
                            std::size_t(64) * sizeof(float));
                ref_x = ref[size_t(s)]->pr.ptr(ref[size_t(s)]->t0);
                std::memcpy(ref_x, st[size_t(s)].v.data(), std::size_t(64) * sizeof(float));
            }
        }
        pb.run((it % 20) == 19 ? PH_LEARN : PH_INFER);
        for (auto& m : ref) m->pr.run((it % 20) == 19 ? PH_LEARN : PH_INFER);
        // 共享参数（T1、B1）的更新：批量侧一次写入 Σ_s 梯度，参考侧必须跟同一份参数，
        // 否则比的是「学习率被放大 B 倍」的差异，而不是批量语义的差异。
        // 语义说明：批量图里共享参数每步更新一次、梯度取 Σ_s；B 个单样本模型各更新一次。
        if ((it % 20) == 19) {
            for (auto& m : ref) {
                std::memcpy(m->pr.ptr(m->t3), pb.ptr(b.m.T1), std::size_t(1024 * 64) * sizeof(float));
                std::memcpy(m->pr.ptr(m->t4), pb.ptr(b.m.B1), std::size_t(64) * sizeof(float));
            }
        }
        if (it % every == 0 || it == steps - 1) {
            const float fb = sumsq(pb, b.m.E0) + sumsq(pb, b.m.E1);
            float fr = 0.f;
            for (auto& m : ref) fr += sumsq(m->pr, m->t7) + sumsq(m->pr, m->t9);
            const double scale = std::max(1e-6, double(std::fabs(fr)));
            const double rel = std::fabs(double(fb) - double(fr)) / scale;
            worst = std::max(worst, rel);
            ++checks;
            std::printf("  it=%-5d batch=%.9g single·Σ=%.9g  rel=%.3e  %s\n", it, double(fb),
                        double(fr), rel, rel <= kMaxRel ? "ok" : "FAIL");
        }
    }
    const bool ok = worst <= kMaxRel;
    std::printf("[check] B=%d steps=%d：%d 个检查点，max_rel=%.3e  %s\n", B, steps, checks, worst,
                ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

void run_bench(i32 B, int steps) {
    Batch b(B);
    b.build_and_alloc();
    gen_model_batch::init(b.m, 42);
    Program& pr = b.m.pr;
    for (int i = 0; i < 8; ++i) pr.run();
    double best = 1e18;
    for (int rep = 0; rep < 3; ++rep) {
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        for (int i = 0; i < steps; ++i) pr.run();
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        best = std::min(best, ms);
    }
    std::printf("  B=%-3d steps=%-4d arena=%8zu B (state %zu + temp %zu) per_sample=%6zu B "
                "%8.3f ms  %7.3f ms/step  %6.2f µs/样本步\n",
                B, steps, pr.bytes(), pr.state_bytes(), pr.temp_bytes(),
                pr.bytes() / std::size_t(B), best, best / steps, best / steps * 1000.0 / B);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--batch") == 0) {
        const i32 B = i32(std::atoi(argv[2]));
        const int steps = argc > 3 ? std::atoi(argv[3]) : 600;
        const int every = argc > 4 ? std::atoi(argv[4]) : 100;
        run_plain(B, steps, every);
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--check") == 0) {
        const i32 B = i32(std::atoi(argv[2]));
        const int steps = argc > 3 ? std::atoi(argv[3]) : 200;
        const int every = argc > 4 ? std::atoi(argv[4]) : 100;
        return run_check(B, steps, every);
    }
    if (argc >= 3 && std::strcmp(argv[1], "--bench") == 0) {
        const i32 B = i32(std::atoi(argv[2]));
        const int steps = argc > 3 ? std::atoi(argv[3]) : 200;
        run_bench(B, steps);
        return 0;
    }
    const int steps = argc > 1 ? std::atoi(argv[1]) : 600;
    const int every = argc > 2 ? std::atoi(argv[2]) : 100;
    run_plain(1, steps, every);
    return 0;
}
