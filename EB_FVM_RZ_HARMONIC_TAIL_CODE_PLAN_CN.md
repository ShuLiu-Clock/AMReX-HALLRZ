# EB-FVM/RZ Harmonic Tail 当前代码计划

日期：2026-06-12

> 每次 compact context 后先读本文件，再读：
>
> ```text
> EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
> EB_FVM_RZ_HYBRID_GMG_GALERKIN_TAIL_PLAN_CN.md
> EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md
> ```
>
> 旧的逐 Stage 报告已经合并进 `EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md`，不要再恢复分散报告。

## 1. 当前结论

当前目标是为 HallRZ EB-FVM/RZ solver 设计一个可生产化的：

```text
Hybrid geometric MG + energy-minimizing / harmonic Galerkin tail
```

已确认：

```text
1. 不应继续强开 rejected geometric mglev7。
2. naive 2x2 piecewise-constant tail 不可作为 production coarse space：
       512^2 CPU np=2/4: A_T e_T = r_T singular / RHS inconsistent
       2048^2 GPU np=2: exact solve 可解，但向 sliver/regular 区域注入 residual
3. 正确方向是最后一个健康 geometric level L 上的 F/C Schur tail：
       F = protected EB/sliver/boundary layer
       C = regular core unknown
       g_F = A_FF^{-1} r_F
       H = -A_FF^{-1} A_FC
       S = A_CC + A_CF H + H^T A_FC + H^T A_FF H
4. 由于 S 不是 roundoff symmetric，bottom solver 不能假设 SPD CG。
5. 当前 harmonic/Galerkin tail bottom 已有 solver-side gate/cache 壳层，但仍未通过
   production correctness gate；默认关闭，不能作为性能路径。
6. 当前可冻结的 production 优化是 all-level aggregation safe fallback。
```

当前最佳已验证诊断路径：

```text
level-L harmonic Schur + particular g_F
direct support from aggregation metadata
local EB-FVM/RZ stencil value formula
sparse block cache AFF/AFC/ACF/ACC
cache.applyS(x) / cache.makeRhs()
BiCGStab diagnostic solve
```

## 2. 最新已通过状态

已通过 Stage 56：

```text
512^2 CPU np=2 tail requested, vcycle_bottom off -> skip+fallback
512^2 CPU np=2 safe fallback tail off
512^2 CPU np=4 tail requested, vcycle_bottom off -> skip+fallback
2048^2 GPU single-card np=2 tail requested, vcycle_bottom off -> skip+fallback
2048^2 GPU single-card np=2 safe fallback tail off
```

Stage 56 验收结论：

```text
1. `eb_fvm_rz_galerkin_tail_vcycle_bottom = 0` 是默认硬 gate。
2. 只有同时满足：
       eb_fvm_rz_galerkin_tail_production = 1
       eb_fvm_rz_galerkin_tail_direct_bottom = 1
       eb_fvm_rz_galerkin_tail_vcycle_bottom = 1
   tail bottom 才允许影响 MLMG V-cycle。
3. prepareForSolve cache build、tail builder、getDefaultBottomSolver 三处 gate 已对齐。
4. 临时 Codex 诊断 tag 已移除；MyTest.cpp 仍保留诊断 gate
   和普通 diagnostic id。
5. strict sparse-local/direct tail bottom 曾在 CPU 512^2 暴露 singular/stall 或 residual
   injection，不能作为 production 路径。
```

关键数据：

```text
local-stencil fill:
    512^2 CPU np=4      2.5782e-5 s
    2048^2 GPU np=2     1.06832e-4 s

local sparse cache pipeline:
    512^2 CPU np=4      1.06209e-3 s
    2048^2 GPU np=2     1.45824e-3 s

Fapply-based pattern/cached/touched fill:
    512^2 CPU np=4      0.0256958 / 0.0526529 / 0.0207064 s
    2048^2 GPU np=2     0.104239 / 0.413455 / 0.0938745 s

sparse cache:
    nnz = 4294
    estimated payload = 68704 bytes
    rhs/Sx vs lambda reference = 0
    rhs/Sx vs dense/reference = roundoff

pattern-indexed sparse accumulation:
    hits = 4505
    misses = 0
    AFF/AFC/ACF/ACC row mismatch = 0
    AFF/AFC/ACF/ACC rel diff vs constructed reference = roundoff

matrix-free BiCGStab diagnostic:
    CPU/GPU relative residual <= 1e-10

ownership/fold diagnostics:
    owner_sum = 1089
    mapped_sum = 911
    unmapped_sum = 178
    effective fan-in max = 2
    folded sliver owner count = 27
    orphan sliver owner count = 0
    ownership stats now live in HarmonicOwnershipStats helper

mapping/cache structure:
    full_to_eff mapping now lives in HarmonicFullToEffMap helper
    local cache materialization now uses HarmonicLocalStencilCache::defineFromRows
    local-stencil value fill now uses a helper returning HarmonicLocalStencilValueFillStats
    local-stencil flattened-data access now lives in HarmonicLocalStencilValueFillInput
    HarmonicLocalStencilValueFillInput initialization now lives in define()
    local-stencil value-fill loop now lives in HarmonicLocalStencilValueFillInput::fillValues()
    managed MultiFab copy and flatten setup now live in HarmonicLocalStencilFlatData
    effective DOF F/C role maps now live in HarmonicEffRoleMap
    sparse block check reports now share emit_sparse_block_check inside the diagnostic gate
    repeated Fapply-column basis setup now lives in apply_level_column_to_yb inside the diagnostic gate
    pattern/cached/touched stats+probe+check now share emit_sparse_block_probe inside the diagnostic gate
    cached-column rows still materialize through reference-only CachedColumnFillResult
        inside the construct_blocks diagnostic gate
    touched-column rows still materialize through reference-only TouchedColumnFillResult
        inside the construct_blocks diagnostic gate
    CachedColumnFillResult / TouchedColumnRequest / TouchedColumnFillResult
        remain reference-only local helpers inside construct_blocks diagnostics
    row-pattern summary fields now live in HarmonicSparseRowPatternSummary
    sparse row math now lives in HarmonicSparseRowOps
    sparse block accumulation now lives in HarmonicSparseBlockAccumulator at file scope
    HarmonicLocalStencilCache now lives in the shared SparseRow helper section
    local cache stats/pipeline report now lives in HarmonicLocalStencilCache
    SparseRow/HarmonicSparseRowPatternSummary/HarmonicSparseRowOps now live at file scope
    HarmonicLocalStencilCache now lives at file scope
    HarmonicOwnershipStats now lives at file scope
    HarmonicFullToEffMap now lives at file scope
    HarmonicEffRoleMap now lives at file scope
    HarmonicLocalStencilValueFillStats now lives at file scope
    HarmonicLocalStencilFlatData now lives at file scope
    HarmonicLocalStencilValueFillInput now lives at file scope
    HarmonicLocalStencilCacheBuildResult now lives at file scope
    HarmonicLocalStencilCacheBuilder now lives at file scope

safe fallback:
    mglev6 aggregation accepted
    mglev7 rejected by geom_vratio_below_guard
    latest GPU np=2 final iter = 14
    latest GPU np=2 final residual = 8.409716163e-06
    latest GPU np=2 residual ratio = 9.359728618e-07
    phi/E finite, NaN/Inf = 0
```

## 3. 当前允许修改范围

允许：

```text
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.H
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
本计划和合并进展报告
```

限制：

```text
1. 暂不修改 MLMG / MLNodeLinOp / MLLinOp public contract。
2. 暂不改变 EB-FVM fine operator stencil。
3. 暂不改变 EB Robin / Dirichlet / Neumann flux closure。
4. 暂不默认启用 production Galerkin tail bottom；tail bottom 必须 gated default off。
5. 不把 dense A_L、dense S、naive 2x2 tail、或未通过 strict gate 的 sparse-local
   direct tail 当 production 路径。
```

## 4. Stage 38 状态

Stage 38 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. CachedColumnFillResult、TouchedColumnRequest、TouchedColumnFillResult
   从 construct_blocks 下游 lambda 附近移动到 SparseRow 共享局部 helper 区域。
2. cached/touched fill 的执行逻辑、输出字段和数值合同未改变。
3. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 5. Stage 39 状态

Stage 39 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. row_pattern_summary 内部匿名 Summary 改为共享局部
   HarmonicSparseRowPatternSummary。
2. pattern summary 输出字段和值语义未改变。
3. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 6. Stage 40 状态

Stage 40 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 新增 HarmonicSparseRowOps，集中 SparseRow 的 add/count/apply/norm/diff/pattern 工具。
2. 删除原先分散的 add_entry/count_nnz/apply_rows/rel_vec_diff/rows_rel_diff 等 lambda。
3. 数值路径和输出字段未改变。
4. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 7. Stage 41 状态

Stage 41 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. HarmonicLocalStencilCache 从 construct_blocks gate 内移到 SparseRow
   共享 helper 区域。
2. local cache 的 applyS/makeRhs/nnz/estimatedBytes 语义未改变。
3. 不引入新的数学路径，不改变 existing sparse-primary cache 计算结果。
4. 保持 sparse-primary cache path 为主路径，constructed/dense reference 仍只由 explicit gate 触发。
5. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 8. Stage 42 计划

Stage 42 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 在 HarmonicLocalStencilCache 中增加 applySFromRows/makeRhsFromRows
   静态 Schur helper。
2. local cache member path、constructed reference、sparse probe 和 local stencil
   reference 共用同一份 Sx/rhs 公式。
3. 删除 construct_blocks gate 内旧的 apply_sparse_schur_from/make_rhs_from_blocks
   重复 lambda。
4. 数值路径和输出字段未改变。
5. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 9. Stage 43 计划

Stage 43 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. HarmonicLocalStencilCache 增加 statsLine/pipelineLine。
2. local sparse cache 的 stats/pipeline 报告从 runTailExactDiagnostics 主体
   收敛到 cache helper。
3. 输出字段、数值路径和 reference 差分未改变。
4. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 10. Stage 44 计划

Stage 44 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. SparseRow、HarmonicSparseRowPatternSummary、HarmonicSparseRowOps
   从 runTailExactDiagnostics 局部作用域提升到文件级 anonymous namespace。
2. HarmonicLocalStencilCache 仍留在诊断局部，避免一次搬迁过多依赖。
3. 输出字段、数值路径和 reference 差分未改变。
4. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

## 11. Stage 45 计划

Stage 45 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. HarmonicLocalStencilCache 提升到文件级 anonymous namespace。
2. 删除 runTailExactDiagnostics 内局部 duplicate cache 类型。
3. 继续保留 dense/reference check 显式 gate，不改变 sparse-primary cache path。
4. 数值路径和输出字段未改变。
5. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

验收标准：

```text
CPU build pass
CUDA build pass

512^2 CPU np=4 gate-on:
    sparse-primary cache applyS/makeRhs vs Stage25 reference = roundoff
    ownership/fold stats finite and MPI-consistent
    cache applyS/makeRhs vs dense/reference = roundoff
    existing sparse block check reports unchanged
    matrix-free BiCGStab rel <= 1e-10

512^2 CPU np=2 gate-off:
    construct_blocks=0 skips local cache path
    harmonic diagnostic still pass

2048^2 GPU single-card np=2 gate-on:
    sparse-primary cache applyS/makeRhs vs Stage25 reference = roundoff
    ownership/fold stats finite and MPI-consistent
    cache applyS/makeRhs vs dense/reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

2048^2 GPU single-card np=2 tail-off safe fallback:
    MLMG final residual O(1e-6)
    phi/E finite
    NaN/Inf = 0
```

## 12. Stage 46 计划

Stage 46 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 对 runTailExactDiagnostics 中剩余 reference-only helper 做边界整理：
       CachedColumnFillResult
       TouchedColumnRequest
       TouchedColumnFillResult
   它们只服务 construct_blocks reference/probe，不应混入 production-candidate path。
2. HarmonicSparseBlockAccumulator 提升到文件级 helper。
3. 保持 HarmonicLocalStencilCache + local-stencil value formula 为 sparse-primary
   production candidate。
4. 不改变 Sx/rhs 数学公式，不改变 MLMG public contract。
5. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
```

验收标准：

```text
CPU build pass
CUDA build pass

512^2 CPU np=4 gate-on:
    local sparse cache rhs/Sx vs reference = roundoff
    pattern/cached/touched reference reports still gated and unchanged
    matrix-free BiCGStab rel <= 1e-10

512^2 CPU np=2 gate-off:
    construct_blocks=0 skips reference block paths
    harmonic diagnostic still pass

2048^2 GPU single-card np=2 gate-on:
    local sparse cache rhs/Sx vs reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

2048^2 GPU single-card np=2 tail-off safe fallback:
    MLMG final residual O(1e-6)
    phi/E finite
    NaN/Inf = 0
```

## 13. Stage 47 状态

Stage 47 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 将 production-candidate metadata helpers 从 runTailExactDiagnostics 局部
   提升到文件级 helper 区域：
       HarmonicOwnershipStats
       HarmonicFullToEffMap
       HarmonicEffRoleMap
2. 保持 cached/touched column helpers 作为 construct_blocks reference-only local helpers。
3. 不改变 aggregation ownership/fold 语义，不改变 full_to_eff reduce 语义。
4. 不改变 Sx/rhs 数学公式，不改变 MLMG / MLNodeLinOp / MLLinOp public contract。
5. production bottom 仍不得接入。
6. CPU np=2/np=4、GPU single-card np=2、GPU safe fallback 均通过。
```

验收标准：

```text
CPU build pass
CUDA build pass

512^2 CPU np=4 gate-on:
    ownership/fold stats finite and unchanged in meaning
    local sparse cache rhs/Sx vs reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

512^2 CPU np=2 gate-off:
    construct_blocks=0 skips reference block paths
    harmonic diagnostic still pass

2048^2 GPU single-card np=2 gate-on:
    ownership/fold stats finite and MPI-consistent
    local sparse cache rhs/Sx vs reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

2048^2 GPU single-card np=2 tail-off safe fallback:
    MLMG final residual O(1e-6)
    phi/E finite
    NaN/Inf = 0
```

## 14. Stage 48 状态

Stage 48 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 合并提升 local-stencil builder 相关 production-candidate helpers：
       HarmonicLocalStencilValueFillStats
       HarmonicLocalStencilFlatData
       HarmonicLocalStencilValueFillInput
2. 让 runTailExactDiagnostics 的 local-stencil cache builder 只保留 orchestration：
       metadata map
       flattened-data helper
       value-fill input define/fillValues
       HarmonicLocalStencilCache materialization
3. 保持 CachedColumnFillResult / TouchedColumnRequest /
   TouchedColumnFillResult 继续作为 construct_blocks reference-only local helpers。
4. 不改变 local EB-FVM/RZ stencil formula，不改变 Sx/rhs 数学公式。
5. 不改变 MLMG / MLNodeLinOp / MLLinOp public contract。
6. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
7. production bottom 仍不得接入。
```

验收标准：

```text
CPU build pass
CUDA build pass

512^2 CPU np=4 gate-on:
    local sparse cache rhs/Sx vs reference = roundoff
    ownership/fold stats finite and unchanged in meaning
    matrix-free BiCGStab rel <= 1e-10

512^2 CPU np=2 gate-off:
    construct_blocks=0 skips reference block paths
    harmonic diagnostic still pass

2048^2 GPU single-card np=2 gate-on:
    local-stencil fill remains O(1e-4 s)
    local sparse cache rhs/Sx vs reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

2048^2 GPU single-card np=2 tail-off safe fallback:
    MLMG final residual O(1e-6)
    phi/E finite
    NaN/Inf = 0
```

## 15. Stage 49 状态

Stage 49 已完成，仍保持 diagnostic-only。

完成内容：

```text
1. 新增 production-candidate cache-builder helper，封装 local cache 构建流程：
       HarmonicLocalStencilFlatData
       HarmonicFullToEffMap
       HarmonicOwnershipStats
       HarmonicEffRoleMap
       HarmonicSparseBlockAccumulator
       HarmonicLocalStencilValueFillInput::fillValues()
       HarmonicLocalStencilCache::defineFromRows()
2. runTailExactDiagnostics 调用该 helper 获取：
       HarmonicLocalStencilCache
       ownership report
       sparse accumulation stats
       local value-fill stats
       pipeline timing
3. 保持 constructed/dense reference diagnostics 显式 gate，不混入主 cache builder。
4. 不改变 stencil formula、Sx/rhs、fold/reduce/ownership 语义。
5. 不改变 MLMG / MLNodeLinOp / MLLinOp public contract。
6. CPU build、CUDA build、CPU np=2/np=4、GPU single-card np=2、
   GPU tail-off safe fallback 均通过。
7. production bottom 仍不得接入。
```

验收标准：

```text
CPU build pass
CUDA build pass

512^2 CPU np=4 gate-on:
    local sparse cache rhs/Sx vs reference = roundoff
    sparse_accum hits/misses unchanged in meaning
    matrix-free BiCGStab rel <= 1e-10

512^2 CPU np=2 gate-off:
    construct_blocks=0 skips reference block paths
    harmonic diagnostic still pass

2048^2 GPU single-card np=2 gate-on:
    local cache pipeline remains O(1e-3 s)
    local sparse cache rhs/Sx vs reference = roundoff
    matrix-free BiCGStab rel <= 1e-10

2048^2 GPU single-card np=2 tail-off safe fallback:
    MLMG final residual O(1e-6)
    phi/E finite
    NaN/Inf = 0
```

## 16. Stage 50 状态：首轮 production gate 与安全性能基线

Stage 50 已完成首轮 AMReX solver 侧接入保护，但 harmonic/Galerkin tail 仍不得默认进入
production solve。

完成内容：

```text
1. 新增 runtime gate:
       eb_fvm_rz_galerkin_tail_production = 0  # default off
       eb_fvm_rz_galerkin_tail_direct_bottom = 0  # default off
2. eb_fvm_rz_galerkin_tail=1 现在只表示允许/请求 tail 相关功能；
   production gate 未开时，不构建 solver-side tail cache，不改变 bottom solver。
3. 只有 production=1 且 direct_bottom=1 时，默认 bottom solver 才切到 smoother/direct path。
4. production=1 但 dense cache 构建失败时，必须清空 tail cache 并回退到当前
   safe geometric + aggregation + BiCGStab bottom path。
5. RZ EB-FVM small-cell aggregation 现在默认打开：
       eb_fvm_rz_small_cell_aggregation = 1
   仍可用 eb_fvm_rz_small_cell_aggregation=0 显式关闭做对照。
6. CUDA build 下 dense production-tail helper 当前显式不可用；这是临时保护，
   因为该 dense helper 尚未通过 GPU production 验收。真正 GPU tail 应迁入
   文件级 sparse/local-stencil helper，而不是继续使用 private member device lambda。
```

首轮默认性能收益来自当前已验证的 all-level aggregation safe fallback：

```text
2048^2 GPU single-card np=2, tau=1e-3:
    aggregation off:
        final iter = 20
        solve = 4.812502234 s
    aggregation on by default:
        final iter = 14
        solve = 4.022319901 s
    speedup ~= 16.4%
    phi/E finite, NaN/Inf = 0

512^2 CPU np=4:
    aggregation on:
        final iter = 10
        solve = 0.281624027 s
```

当前结论：

```text
1. 首轮 production 接入必须默认使用 safe aggregation path。
2. harmonic/Galerkin tail production path 还不能作为性能优化交付；
   现有 solver-side dense builder 与已验证 MyTest sparse/local-stencil builder 不是同一套逻辑。
3. 下一步若继续推进 tail，必须把 MyTest.cpp 中已通过 CPU/GPU/MPI 验证的
   HarmonicLocalStencilCacheBuilder 正式迁入 solver 私有实现，并保持 default off。
```

## 17. Stage 51 状态：solver 侧 sparse-local backend 壳层与完整测试报告

Stage 51 已完成一个不改变默认数值路径的 production 接入增量。

完成内容：

```text
1. solver 侧新增 Galerkin tail cache backend gate:
       eb_fvm_rz_galerkin_tail_backend = 1
   约定：
       0 = dense_schur
       1 = sparse_local
   默认选择 sparse_local，因为 dense_schur 不是 production 方向。
2. 新增 EBFVMGalerkinTailSparseCache 壳层，用于保存：
       nlev / nf / nc
       nnz_s / nnz_h
       estimated_bytes
       build_seconds
       last_bottom_iterations
       last_bottom_relative_residual
3. summarizeEBFVMGalerkinTailBottom() 现在报告：
       cache_backend
       cache DOF/nnz/build time
       bottom iteration/residual 字段
4. NodeEB_HallRZ tail diagnostic 输出同步打印这些字段，
   方便后续 CPU/GPU 日志直接判断 tail backend 和 bottom 状态。
5. sparse_local production apply 尚未接入时：
       production=1, backend=sparse_local
   会明确打印：
       reason=sparse_local_cache_not_yet_connected
   然后清空 tail cache 并回退到当前 safe geometric + aggregation path。
6. 默认 solve 语义不改变：
       eb_fvm_rz_galerkin_tail_production = 0
       eb_fvm_rz_galerkin_tail_direct_bottom = 0
```

本轮完整测试矩阵：

| Case | Backend | MPI | Mode | Outer iter | Solve(s) | Bottom(s) | Bottom Krylov | Result |
|---|---|---:|---|---:|---:|---:|---|---|
| 512^2 | CPU | 2 | default aggregation, tail off | 14 | 0.475366820 | 0.167341953 | 14 calls, iter 129..201, avg 195.86, 13 failed bottom solves | pass, NaN/Inf=0 |
| 512^2 | CPU | 4 | default aggregation, tail off | 9 | 0.209150884 | 0.090378445 | 9 calls, iter 132..201, avg 193.33, 8 failed bottom solves | pass, NaN/Inf=0 |
| 512^2 | CPU | 2 | production=1, backend=sparse_local, direct=0 | 17 | 0.567812991 | 0.204729745 | 17 calls, iter 129..201, avg 196.76, 16 failed bottom solves | pass, sparse_local skip+safe fallback |
| 2048^2 | GPU single-card | 2 | default aggregation, tail off | 14 | 4.006154717 | 0.449768485 | 14 calls, iter 127..160, avg 140.07, 0 failed | pass, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | aggregation off, tail off | 20 | 4.808599896 | 0.429409782 | 20 calls, iter 124..163, avg 144.00, 0 failed | pass, NaN/Inf=0 |

Stage 51 结论：

```text
1. 首轮默认性能收益仍成立：
       2048^2 GPU np=2:
           aggregation off 20 iter / 4.8086 s
           default aggregation on 14 iter / 4.0062 s
           speedup ~= 16.7%
2. CPU bottom BiCGStab 在 512^2 小算例中经常 hit max iteration 并被 MLMG
   标记 Bottom solve failed，但外层仍能收敛；这不是本轮新增问题。
3. sparse_local backend gate 现在是安全壳层，不是性能路径。
   production=1 + sparse_local 当前只用于验证 fallback，不应作为性能结果。
4. 下一阶段必须真正迁入 sparse/local-stencil cache builder，并接入
       y_C = S x_C
       rhs_C_eff = P^T(r_L - A g)
   否则 tail 对 solve 性能没有贡献。
```

## 18. Stage 52-56 状态：production gate hardening 与验收结论

Stage 52-56 已完成本轮 production 接入前的 hardening。结论是：

```text
1. safe aggregation fallback 可以作为当前 AMReX production 路径冻结；
2. harmonic/Galerkin tail bottom 仍不能作为 production 性能路径；
3. tail bottom 必须保持 default off，并且需要 vcycle_bottom 硬 gate。
```

完成内容：

```text
1. Stage 52:
       sparse-local/direct tail bottom 尝试接入 bottom path。
       strict CPU 512^2 case 暴露 singular/stall/不稳定行为，
       因此 rejected，不进入 production。

2. Stage 53:
       加严 P/R/RAP global reduction、representative read 和 owner-mask 语义。
       旧 fast direct-tail 路径被确认不是 consistent Galerkin path，
       不得作为性能结果。

3. Stage 54:
       weighted Galerkin 与 sampled-core restriction 变体均测试失败或不完整。
       没有一个变体同时通过 residual split、CPU multi-MPI、GPU single-card
       和 bottom robustness gate。

4. Stage 55:
       新增 runtime hard gate:
           eb_fvm_rz_galerkin_tail_vcycle_bottom = 0  # default off
       只有 production/direct/vcycle 三个 gate 同时打开，tail bottom 才能接管 V-cycle。

5. Stage 56:
       prepareForSolve()、tail cache build、getDefaultBottomSolver() 三处 gate 对齐。
       移除 production source 临时诊断 tag。
       移除 buildEBFVMGalerkinTailBottom() 中 unreachable old builder block。
```

Stage 56 验收测试：

| Case | Backend | MPI | Mode | MG levels | Outer iter | Solve(s) | Bottom(s) | Final residual | Result |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 512^2 | CPU | 2 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 5 | 18 | 0.629187005 | 0.227768641 | 5.983861630e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 512^2 | CPU | 2 | safe fallback, tail off | 5 | 12 | 0.427910251 | 0.150620912 | 8.370139178e-06 | pass, NaN/Inf=0 |
| 512^2 | CPU | 4 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 5 | 15 | 0.354176895 | 0.162585224 | 8.633503545e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 7 | 15 | 4.189572275 | 0.507396656 | 8.871928303e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | safe fallback, tail off | 7 | 13 | 3.763924266 | 0.438000878 | 8.510584228e-06 | pass, NaN/Inf=0 |

Stage 56 后的硬规则：

```text
1. 不允许把 `production=1` 或 `direct_bottom=1` 单独解释为 tail production ready。
2. 不允许把 strict/consistent Galerkin 之前的 fast direct-tail 结果用于性能宣传。
3. 不允许通过 bottom_max_iter、bottom_rel_tol、CG/BiCGStab 切换来掩盖 coarse-space 问题。
4. 不允许默认打开 tail vcycle bottom。
5. 后续如果继续 tail，应先解决 coarse-space/P 或 non-SPD bottom policy，
   再重新跑 CPU np=2/np=4 与 GPU single-card np=2 gate。
```

## 19. Production 接入边界

当前 AMReX production accepted path 是 safe aggregation fallback。Harmonic/Galerkin tail
只保留 gated experimental path，不默认进入 solve。后续若继续接 production，需要重新设计并验证：

```text
1. solver 侧 harmonic/Galerkin tail metadata/cache ownership；
2. tail bottom apply:
       y_C = S x_C
   和 RHS:
       rhs_C_eff = P^T (r_L - A g)
3. non-SPD bottom Krylov policy，不能默认 CG；
4. scratch/cache 生命周期，避免每个 V-cycle 重建 local-stencil cache；
5. runtime gate：
       default off
       fallback to current safe geometric path
6. production correctness gates：
       CPU np=2/np=4
       GPU single-card np=2
       safe fallback
       q_EB_diff_RZ / NaN / Inf
```

正式接入前必须先完成：

```text
1. 证明新的 P/coarse space 不再产生 residual injection；
2. 明确 tail cache 是每 solve/regrid/geometry-change 构建一次，还是可跨 PIC step 缓存；
3. 明确 tail bottom 初版使用 matrix-free non-SPD Krylov 还是 assembled sparse tail matrix；
4. 保持 AMReX solver 内部 private helper，不改 MLMG public contract；
5. 保持 vcycle_bottom default off，直到完整 gate 通过。
```

## 20. 测试约束

```text
CPU MPI ranks <= 4
GPU: single-card multi-MPI, normally CUDA_VISIBLE_DEVICES=0 mpiexec -n 2
No production-length PIC runs in this AMReX diagnostic stage.
No git commit/push from Codex unless explicitly requested.
```

## 21. 文档规则

当前只维护：

```text
EB_FVM_RZ_HARMONIC_TAIL_CODE_PLAN_CN.md      # 活计划
EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md       # 合并进展报告
```

不要再新增 `EB_FVM_RZ_HARMONIC_TAIL_STAGE<N>_REPORT_CN.md`。
阶段结果追加到合并进展报告的“阶段流水摘要”和“最新测试表”。

## 22. 冻结与诊断标记清理状态

2026-06-13 本版本暂时冻结。

冻结状态：

```text
1. 当前可冻结的 production 候选优化是 safe aggregation fallback。
2. harmonic/Galerkin tail bottom 仍是 gated experimental path，默认关闭。
3. 临时 Codex 诊断 tag 已从 production source、MyTest.cpp 和本文档中清理。
4. MyTest.cpp 保留普通 diagnostic id：
       eb_fvm_rap_probe
       eb_fvm_tail_exact_correction
   以及 harmonic tail diagnostic 输出字段。
5. 后续恢复开发时，先读：
       EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
       本文件
       EB_FVM_RZ_HYBRID_GMG_GALERKIN_TAIL_PLAN_CN.md
```

未来工作边界：

```text
1. 不要继续调 bottom tolerance/max_iter 来掩盖 tail coarse-space 问题。
2. 不要默认打开 eb_fvm_rz_galerkin_tail_vcycle_bottom。
3. 重新接入 tail 前，必须先解决 residual injection / singular / non-SPD bottom policy。
4. safe fallback 是当前 WarpX 侧可依赖的 AMReX 优化路径。
```
