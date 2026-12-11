cmake_minimum_required(VERSION 3.16)
project(pc_studio VERSION 2.0.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# 基本设置
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(PC_USE_BLAS "用 cblas 做矩阵乘（关掉则退回朴素三重循环，便于在没有 BLAS 的机器上跑）" ON)

# 公共编译选项。ffp-contract=off 保证 "融合算子" 与 "拆开写的算子序列" 逐位可比，
# 这是能拿生成代码跟手写实现直接对数的前提（pcml 也会 PUBLIC 传播同一选项）。
add_library(pc_common INTERFACE)
target_include_directories(pc_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(pc_common INTERFACE -Wall -Wextra -ffp-contract=off)

# ---------------------------------------------------------------------------
# pcml：独立运算层子项目（源码在 pc-studio/pcml/，单独维护/上传）
#   pc-studio 是它当前的主要消费者：用 add_subdirectory 编进同一个构建树。
#   pcml 自己的 examples / tests / install 目标在这里关掉——pc-studio 有自己的
#   examples 与 ctest；安装/上传在 pcml 目录里单独做。
#   BLAS 开关转发给 pcml：`PC_USE_BLAS` 是 pc-studio 历史命令行入口名。
# ---------------------------------------------------------------------------
set(PCML_USE_BLAS ${PC_USE_BLAS})
set(PCML_BUILD_EXAMPLES OFF)
set(PCML_BUILD_TESTS OFF)
set(PCML_INSTALL OFF)
add_subdirectory(pcml)

# legacy v1 core（legacy/core/，2026-12-10 只读冻结）用历史上的 `PC_USE_BLAS` 宏选择 cblas
# 路径；pcml 已检测到 BLAS 时补上这个宏，否则 ./build/schedule_demo 会退回朴素循环（约 15× 慢）。
if(PCML_HAVE_BLAS)
    target_compile_definitions(pc_common INTERFACE PC_USE_BLAS)
endif()

# 挂 runtime：链接 pcml 即可（include 路径 / PCML_USE_BLAS / BLAS 链接 / -ffp-contract=off
# 都由 pcml 的 INTERFACE 传播）；pc_common 只补 pc-studio 自己的 include 根（gen/、legacy/）。
function(pc_link_runtime target)
    target_link_libraries(${target} PRIVATE pc_common pcml::pcml)
endfunction()

# ---------------------------------------------------------------------------
# 可执行文件
#   pc_basic       —— 两层预测编码模型（pcml 图 → schedule → 运行）
#   schedule_demo  —— legacy/core/：直接跑一份 v1 生成器产出的 schedule（2026-12-10 归档，只读冻结）
#                     注意：target 名与产物路径保持不变，文档与基线命令仍用 ./build/schedule_demo
#   pc_batch       —— batch 语义验收 + p4e 拓扑吞吐基准
# ---------------------------------------------------------------------------
add_executable(pc_basic examples/pc_basic.cpp)
pc_link_runtime(pc_basic)

add_executable(schedule_demo legacy/examples/schedule_demo.cpp)
pc_link_runtime(schedule_demo)

# pc_batch —— S1：batch 语义验收（14 算子 + MLP + p4e 拓扑差分）与吞吐基准
add_executable(pc_batch examples/pc_batch.cpp)
add_executable(v1_p_update_check examples/v1_p_update_check.cpp)
add_executable(pc_row_bench examples/pc_row_bench.cpp)
pc_link_runtime(pc_batch)
pc_link_runtime(v1_p_update_check)
pc_link_runtime(pc_row_bench)

# pc_basic_batch —— S2：gen/model.hpp 的同构批量镜像（同一 10 状态 / 21 op，
# 每样本张量升 batch 维；B=1 输出与 pc_basic 逐字节相同）
add_executable(pc_basic_batch examples/pc_basic_batch.cpp)
pc_link_runtime(pc_basic_batch)

# pc_unroll_bench —— S3a：按行展开版 p4e 的等价校验与吞吐（不碰 pcml 实现）
add_executable(pc_unroll_bench examples/pc_unroll_bench.cpp)
pc_link_runtime(pc_unroll_bench)

# pc_s4_check —— S4：kernel 变体 / backend / allocator / 自适应阈值自检
add_executable(pc_s4_check examples/pc_s4_check.cpp)
pc_link_runtime(pc_s4_check)

# ---------------------------------------------------------------------------
# 测试（ctest）：批量 vs 逐样本差分
# ---------------------------------------------------------------------------
enable_testing()
add_test(NAME pc_batch_check COMMAND pc_batch 8 5)
add_test(NAME pc_batch_check_b1 COMMAND pc_batch 1 5)
add_test(NAME pc_batch_check_b64 COMMAND pc_batch 64 5)   # §1.2：mmta 批量规约的 collapse 路径

# S2：零分配 + alloc/bind 等价（run() 窗口内 operator new 必须为 0）
add_test(NAME pc_batch_noalloc COMMAND pc_batch --noalloc 64 20)
# S2：pc_basic 同构图批量 vs B 个单样本模型（检查点 rel ≤ 1e-5）
add_test(NAME pc_basic_batch_check COMMAND pc_basic_batch --check 8 200 100)
# S2：B=1 输出与 pc_basic 逐字节相同（§1.3 的硬指标）
add_test(NAME pc_basic_batch_b1
         COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_b1_identical.sh
                 $<TARGET_FILE:pc_basic> $<TARGET_FILE:pc_basic_batch>)

# S3a：按行展开版（无 sel0/onesK1）与 p4e 逐 op 版对拍，8 步后 M/T/B rel ≤ 1e-5
add_test(NAME pe_unroll_check COMMAND pc_unroll_bench --check)
add_test(NAME pe_row_check COMMAND pc_row_bench --check 16)
# §1.2-2：P_UPDATE 与 v1 可执行体逐位对拍
add_test(NAME v1_p_update_check COMMAND v1_p_update_check)
add_test(NAME pe_row_protocol COMMAND pc_row_bench --protocol 16)
# S4：kernel 变体切换 == 显式 fast op、backend 切换、可替换 allocator 零分配
add_test(NAME pc_s4_check COMMAND pc_s4_check)

# §1.2-1：fast 口径（TANH_FAST）是 20× 性能口径的正式依据，必须有永久回归
add_test(NAME pe_row_protocol_fast COMMAND pc_row_bench --fast --protocol 64)

# 14 个 kernel 的 numpy 对拍（研究侧 S1 确认意见 §3 附表③）；numpy 缺失时脚本返回 77 = skip。
# 用 PATH 里的 python3 而不是 CMake 探测到的那个：后者常是没装 numpy 的框架版。
find_program(PC_PYTHON3 NAMES python3 python)
if(PC_PYTHON3)
  add_test(NAME ops_numpy
           COMMAND ${PC_PYTHON3} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ops_numpy.py
                   --exe $<TARGET_FILE:pc_batch>)
  set_tests_properties(ops_numpy PROPERTIES SKIP_RETURN_CODE 77)
endif()

# S5：研究侧 p4e 端到端 parity 进 CI（v2 默认 + G1 的 row 导出两模式）。
# 脚本只读运行研究侧 experiments/p4e_export.py；缺 python3/numpy 时返回 77（skip）。
if(PC_PYTHON3)
  add_test(NAME p4e_parity
           COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_p4e_parity.sh)
  add_test(NAME p4e_parity_row
           COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_p4e_parity.sh --opset=row)
  set_tests_properties(p4e_parity p4e_parity_row PROPERTIES SKIP_RETURN_CODE 77)
endif()

# 前端「导出 C++」→ pcml 单 TU 入口（pcml/include/pcml-single.h）的编译期契约（node ≥20；缺 node 时 skip）。
# 覆盖 codegen 的 S2 生命周期与 PCML_API_VERSION 哨兵，防止编辑器与引擎静默漂移。
add_test(NAME studio_export_check
         COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_studio_export.sh)
set_tests_properties(studio_export_check PROPERTIES SKIP_RETURN_CODE 77)

message(STATUS "pc-studio ${PROJECT_VERSION}: pcml 子项目，BLAS = ${PC_USE_BLAS}, build type = ${CMAKE_BUILD_TYPE}")
