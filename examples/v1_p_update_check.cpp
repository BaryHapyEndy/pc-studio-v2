// v1_p_update_check.cpp —— P_UPDATE 与 v1 可执行体（legacy/core/executor.hpp::exec_p_update）逐位对拍
//
// S3b 裁决 §1.2-2：把「numpy 差 6.6e-8」换成「与 v1 可执行体逐位相同」的证据。
// 做法：同一组 S/E/P 初值，一份喂 v1 `Executor` 的 P_UPDATE op，一份喂 pc 引擎的 `p_update`，
// 逐字节比较两个输出缓冲区。
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "legacy/core/core.hpp"

// 本文件同 TU 同时用到 legacy/core（自身定义 namespace pc）与 pcml；pcml 的兼容别名
// `namespace pc = pcml` 会与 legacy 的 pc 撞名，所以关掉别名，用局部 using 引入词汇类型。
#define PCML_NO_PC_ALIAS
#include <pcml.h>

using i32 = pcml::i32;       // pcml 词汇表（与 legacy core 的 i32 同为 int32_t）
using usize = pcml::usize;   // std::size_t

namespace {

int g_fail = 0;

void fail(const char* what) {
    std::printf("  %-28s FAIL\n", what);
    ++g_fail;
}

// 同一组初值：S 覆盖 0..1、E 覆盖 0..1，P 覆盖 (0,1]，含剪枝边界（S 很大 → P 归零）
void fill(float* s, float* e, float* p, i32 n, double seed) {
    for (i32 i = 0; i < n; ++i) {
        const double t = 0.37 * i + seed;
        s[i] = float(2.5 * std::sin(t) + 0.9 * std::cos(3.1 * t));  // 跨过剪枝阈值
        e[i] = float(0.3 + 0.2 * std::sin(0.9 * t + 1.0));
        p[i] = float(0.05 + 0.9 * std::abs(std::sin(1.7 * t)));
        if (p[i] <= 0.f) p[i] = 1e-3f;
    }
}

bool run_case(i32 n, double seed) {
    // 初值只生成一次，两份执行器各拷一份
    std::vector<float> s0, e0, p0;
    s0.resize(std::size_t(n)); e0.resize(std::size_t(n)); p0.resize(std::size_t(n));
    fill(s0.data(), e0.data(), p0.data(), n, seed);

    // v1 可执行体：StateArena 三个缓冲 + 一条 P_UPDATE op
    pc::core::StateArena arena;
    arena.allocate({usize(n) * 4, usize(n) * 4, usize(n) * 4});
    float* vs = arena.ptr(0);
    float* ve = arena.ptr(1);
    float* vp = arena.ptr(2);
    std::memcpy(vs, s0.data(), usize(n) * 4);
    std::memcpy(ve, e0.data(), usize(n) * 4);
    std::memcpy(vp, p0.data(), usize(n) * 4);

    pc::core::Op op{};
    op.code = pc::core::OpCode::P_UPDATE;
    op.src0 = 0; op.s0_off = 0; op.s0_R = usize(n); op.s0_C = 1;
    op.src1 = 1; op.s1_off = 0; op.s1_R = usize(n); op.s1_C = 1;
    op.dst = 2;  op.d_off = 0;  op.d_R = usize(n);  op.d_C = 1;
    std::vector<pc::core::Op> sched{op};
    pc::core::Executor().run(sched, arena);

    // pc 引擎：同样的三张量 + p_update
    pcml::Program pr;
    pcml::Tens S = pr.state("S", pcml::sh(1, n)), E = pr.state("E", pcml::sh(1, n)),
              P = pr.state("P", pcml::sh(1, n));
    pr.p_update(S, E, P);
    pr.reserve(64, true);
    pr.alloc();
    std::memcpy(pr.ptr(S), s0.data(), usize(n) * 4);
    std::memcpy(pr.ptr(E), e0.data(), usize(n) * 4);
    std::memcpy(pr.ptr(P), p0.data(), usize(n) * 4);
    pr.run(pcml::PH_LEARN);

    const bool s_ok = std::memcmp(pr.ptr(S), vs, usize(n) * 4) == 0;
    const bool p_ok = std::memcmp(pr.ptr(P), vp, usize(n) * 4) == 0;
    if (!s_ok || !p_ok) {
        std::printf("  n=%d seed=%.1f  S:%s P:%s\n", n, seed, s_ok ? "ok" : "FAIL",
                    p_ok ? "ok" : "FAIL");
        ++g_fail;
    }
    return s_ok && p_ok;
}

}  // namespace

int main() {
    std::printf("[v1_p_update] P_UPDATE vs legacy/core/executor.hpp::exec_p_update（逐字节）\n");
    for (i32 n : {1, 3, 7, 32, 129}) {
        for (double seed : {0.0, 1.3, 7.9}) run_case(n, seed);
    }
    std::printf("  %s\n", g_fail == 0 ? "v1 p_update 逐位一致" : "v1 p_update FAIL");
    return g_fail == 0 ? 0 : 1;
}
