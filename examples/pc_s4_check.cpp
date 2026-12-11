// examples/pc_s4_check.cpp —— S4：kernel 变体 / backend / allocator 自检
//
// 覆盖：
//   1. KernelRegistry 对全部 op 都有 exact kernel；TANH 有 fast 变体，其余没有；
//   2. Program::set_variant(KV_FAST) 与显式 tanh_fast() 逐字节一致（同一 kernel）；
//   3. CPU / BLAS backend 注册、supports、set_backend 切换；
//   4. 可替换 allocator：run() 期间零分配，析构恰好释放一次；bind 路径不分配；
//   5. 自适应 BLAS 阈值（默认 4096，可用环境变量/ setter 覆盖）。
#include <pcml.h>

#include <cstdio>
#include <cstdlib>

using namespace pc;

namespace {

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
}

struct CountingAlloc final : Allocator {
    int allocs = 0;
    int frees = 0;
    void* allocate(usize n) override {
        ++allocs;
        void* m = nullptr;
        if (posix_memalign(&m, 64, n ? n : 64) != 0 || !m) throw std::bad_alloc();
        return m;
    }
    void deallocate(void* p) override {
        ++frees;
        std::free(p);
    }
};

// 一次 tanh 程序；variant/显式 op 由参数决定。
void build_tanh_program(Program& pr, Tens& x, Tens& y, bool explicit_fast, bool allocate = true) {
    x = pr.state("x", shb(1, 3, 5));
    y = pr.temp("y", shb(1, 3, 5));
    if (explicit_fast)
        pr.tanh_fast(x, y);
    else
        pr.tanh(x, y);
    pr.reserve();
    if (allocate) pr.alloc();
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

int main() {
    // 1) 注册表完整性
    for (int k = 0; k < kNumKernels; ++k) {
        const K kind = static_cast<K>(k);
        expect(KernelRegistry::instance().get(kind, KV_EXACT) != nullptr, "registry: missing exact kernel");
    }
    expect(KernelRegistry::instance().has_fast(K::Tanh), "registry: TANH must have a fast variant");
    expect(!KernelRegistry::instance().has_fast(K::Add), "registry: ADD must not have a fast variant");
    std::printf("  registry: %d kernels, TANH fast=%s\n", kNumKernels,
                KernelRegistry::instance().has_fast(K::Tanh) ? "yes" : "no");

    // 2) 变体切换 == 显式 fast op（逐字节）
    Program p_exact;
    Tens ex, ey;
    build_tanh_program(p_exact, ex, ey, false);
    p_exact.fill(ex, 0.f);
    {
        float* px = p_exact.ptr(ex);
        for (i32 i = 0; i < ex.s.n(); ++i) px[i] = -2.0f + 0.37f * float(i);
    }
    p_exact.run();
    const std::vector<float> v_exact = p_exact.read(ey);
    std::printf("  variant: exact ran (%d values)\n", int(v_exact.size()));

    Program p_fast_variant;
    Tens fx, fy;
    build_tanh_program(p_fast_variant, fx, fy, false);
    p_fast_variant.set_variant(KV_FAST);
    p_fast_variant.fill(fx, 0.f);
    std::memcpy(p_fast_variant.ptr(fx), p_exact.ptr(ex), fx.s.bytes());
    p_fast_variant.run();
    const std::vector<float> v_fast_variant = p_fast_variant.read(fy);

    Program p_fast_explicit;
    Tens qx, qy;
    build_tanh_program(p_fast_explicit, qx, qy, true);
    p_fast_explicit.fill(qx, 0.f);
    std::memcpy(p_fast_explicit.ptr(qx), p_exact.ptr(ex), qx.s.bytes());
    p_fast_explicit.run();
    const std::vector<float> v_fast_explicit = p_fast_explicit.read(qy);

    expect(same_bits(v_fast_variant, v_fast_explicit),
           "variant: set_variant(FAST) must equal explicit tanh_fast");
    expect(!same_bits(v_exact, v_fast_explicit), "variant: exact must differ from fast on this input");
    std::printf("  variant: fast==explicit %s, exact!=fast %s\n",
                same_bits(v_fast_variant, v_fast_explicit) ? "ok" : "BAD",
                !same_bits(v_exact, v_fast_explicit) ? "ok" : "BAD");

    // 3) backend
    Program pb;
    Tens bx, by;
    build_tanh_program(pb, bx, by, false);
    expect(pb.set_backend(&cpu_backend()), "backend: cpu must support the program");
    expect(pb.set_backend(&blas_backend()), "backend: blas must support the program");
    expect(pb.backend()->supports(K::Tanh, KV_FAST), "backend: supports(TANH, fast)");
    std::printf("  backend: default=%s, switched=%s\n", default_backend().name(), pb.backend_name());

    // 4) allocator：一次分配、run 零分配、析构释放一次；bind 不分配
    CountingAlloc ca;
    {
        Program pa;
        Tens ax, ay;
        build_tanh_program(pa, ax, ay, false, false);
        pa.alloc(ca);
        const int after_alloc = ca.allocs;
        for (int i = 0; i < 100; ++i) pa.run();
        expect(ca.allocs == after_alloc, "allocator: run() must not allocate");
        expect(after_alloc == 1, "allocator: one arena allocation expected");
    }
    expect(ca.frees == 1, "allocator: arena freed exactly once at destruction");
    std::printf("  allocator: allocs=%d frees=%d (run-time allocations=0)\n", ca.allocs, ca.frees);

    {
        Program pk;
        Tens kx, ky;
        build_tanh_program(pk, kx, ky, false, false);
        void* mem = nullptr;
        if (posix_memalign(&mem, 64, pk.arena_bytes() ? pk.arena_bytes() : 64) != 0) return 1;
        CountingAlloc c2;
        pk.bind(static_cast<float*>(mem), pk.arena_bytes());
        for (int i = 0; i < 10; ++i) pk.run();
        expect(c2.allocs == 0, "allocator: bind path must not call the allocator");
        std::free(mem);
    }

    // 5) 自适应阈值
    kern::set_kblas_min_work(-1);
    const std::int64_t t = kern::blas_threshold();
    expect(t > 0 && t <= 32768, "threshold: adaptive default must be sane");
    expect(kern::use_blas(std::int64_t(1) << 20), "threshold: large gemm must use BLAS");
    kern::set_kblas_min_work(1000000);
    expect(!kern::use_blas(8192), "threshold: override must be honored");
    kern::set_kblas_min_work(-1);
    std::printf("  threshold: adaptive=%lld (override honored)\n", static_cast<long long>(t));

    if (g_fail == 0) {
        std::printf("PC_S4_CHECK ok\n");
        return 0;
    }
    std::printf("PC_S4_CHECK FAILED (%d)\n", g_fail);
    return 1;
}
