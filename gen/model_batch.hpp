// 由 pc-studio 的 gen/model.hpp 机械改写 —— 同一个图（10 个状态，21 个 op），
// 但把「每样本张量」升成 batch 维，用来验收 S2 的批量语义：
//
//   * 名字/种类/顺序与 gen/model.hpp 完全一致（逐行对照，不增不减）；
//   * 每样本：x M0 M1 P0 d0 E0 g0 E1 + 临时量 pre1 f0 mu_hat1 dmu1 dT1；
//   * 共享：B1、be_hat1（1×64 偏置量）、T1（1024×64）、th_hat1（1024×64 梯度累加器）；
//   * 三处 Σ_s 规约：dT1 = Σ_s M1_sᵀ g0_s、th_hat1 += dT1、be_hat1 += g0。
//     这里**故意**不写 `be_hat1 += Σ_s g0`：按确认意见 §1.1，批量规约算子就是
//     现在可用的做法；导出器在 S3 再决定要不要产出显式的 SUM 节点。
//
// B=1 时张量宽度与 gen/model.hpp 逐项相同、RNG 抽取次数也相同，
// 因此 init(seed=42) 之后的初值逐位一致（examples/pc_basic_batch 直接 diff 旧输出）。
#pragma once
#include <cstdint>
#include <pcml.h>

namespace gen_model_batch {

struct Model {
    pc::Program pr;
    pc::i32 B = 1;
    pc::Tens x, M0, M1, T1, B1, P0, d0, E0, g0, E1;
    explicit Model(pc::i32 b) : B(b) {}
};

inline void build(Model& m) {
    pc::Program& pr = m.pr;
    const pc::i32 B = m.B;
    m.x = pr.state("x", pc::shb(B, 1, 64));
    m.M0 = pr.state("M0", pc::shb(B, 1, 64));
    m.M1 = pr.state("M1", pc::shb(B, 1, 1024));
    m.T1 = pr.state("T1", pc::sh(1024, 64));
    m.B1 = pr.state("B1", pc::sh(1, 64));   // 偏置是共享参数（与 T1 同类）
    m.P0 = pr.state("P0", pc::shb(B, 1, 64));
    m.d0 = pr.state("d0", pc::shb(B, 1, 64));
    m.E0 = pr.state("E0", pc::shb(B, 1, 64));
    m.g0 = pr.state("g0", pc::shb(B, 1, 64));
    m.E1 = pr.state("E1", pc::shb(B, 1, 1024));
    auto pre1 = pr.temp("pre1", pc::shb(B, 1, 64));
    auto f0 = pr.temp("f0", pc::shb(B, 1, 64));
    auto mu_hat1 = pr.temp("mu_hat1", pc::shb(B, 1, 1024));
    auto th_hat1 = pr.temp("th_hat1", pc::sh(1024, 64));
    auto be_hat1 = pr.temp("be_hat1", pc::sh(1, 64));
    auto dmu1 = pr.temp("dmu1", pc::shb(B, 1, 1024));
    auto dT1 = pr.temp("dT1", pc::shb(B, 1024, 64));

    // 与 gen/model.hpp 的 op 顺序逐行对应（相位也一样）
    pr.mm(m.M1, m.T1, pre1, false);
    pr.add(pre1, m.B1, f0);
    pr.tanh(f0, f0);
    pr.mulc(0.02f, m.M1, m.E1);
    pr.one_minus_sq(m.P0, m.d0);
    pr.sub(m.M0, m.P0, m.E0);
    pr.mul(m.E0, m.d0, m.g0);
    pr.copy(m.x, m.M0);
    pr.copy(f0, m.P0);
    pr.mmtb(m.g0, m.T1, dmu1, false, pc::PH_INFER);
    pr.sub(dmu1, m.E1, dmu1, pc::PH_INFER);
    pr.copy(m.M1, mu_hat1, pc::PH_INFER);
    pr.axpy(0.1f, dmu1, mu_hat1, pc::PH_INFER);
    pr.copy(mu_hat1, m.M1, pc::PH_INFER);
    pr.mmta(m.M1, m.g0, dT1, false, pc::PH_LEARN);
    pr.copy(m.T1, th_hat1, pc::PH_LEARN);
    pr.axpy(0.01f, dT1, th_hat1, pc::PH_LEARN);
    pr.copy(th_hat1, m.T1, pc::PH_LEARN);
    pr.copy(m.B1, be_hat1, pc::PH_LEARN);
    pr.axpy(0.01f, m.g0, be_hat1, pc::PH_LEARN);
    pr.copy(be_hat1, m.B1, pc::PH_LEARN);
    // 只构图：reserve()/alloc() 由调用方显式做（S2：build 不再内部分配）
}

// 初始化顺序与 gen/model.hpp::init 一致；B=1 时 RNG 序列完全相同。
inline void init(Model& m, uint32_t seed = 42) {
    auto& pr = m.pr;
    pr.seed(seed);
    pr.fill(m.x, 0.f);
    pr.fill_uniform(m.M0, -0.1f, 0.1f);
    pr.fill_uniform(m.M1, -0.1f, 0.1f);
    pr.fill_uniform(m.T1, -0.1f, 0.1f);
    pr.fill(m.B1, 0.05f);
    pr.fill(m.P0, 0.f);
    pr.fill(m.d0, 0.f);
    pr.fill(m.E0, 0.f);
    pr.fill(m.g0, 0.f);
    pr.fill(m.E1, 0.f);
}

// 每步：相位 0/1 全跑；每 20 步跑一次相位 2（学习）——与 pc_basic 相同
inline void step(Model& m, int it) {
    m.pr.run(it % 20 == 19 ? pc::PH_LEARN : pc::PH_INFER);
}

}  // namespace gen_model_batch
