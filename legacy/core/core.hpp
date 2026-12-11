// legacy/core/core.hpp —— v1 算子层三件套的入口（2026-12-10 归档，只读冻结）
//
//   operation.hpp   OpCode / Op         ("说什么")
//   stateArena.hpp  StateArena          ("在哪")
//   executor.hpp    Executor            ("怎么算")
//
// v2 的 engine/pc.hpp 已独立实现同一层能力，不依赖本目录；
// 生成器（legacy/tools/schedgen.js）则可以绕过 engine，直接吐 Op[] 交给 Executor 跑。
#pragma once
#include "legacy/core/executor.hpp"
#include "legacy/core/operation.hpp"
#include "legacy/core/stateArena.hpp"
