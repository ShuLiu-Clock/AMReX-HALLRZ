# EB-FVM/RZ Harmonic Tail 合并进展报告

日期：2026-06-12

本文合并原先分散的 Stage 报告，只保留当前有效结论。旧的逐 Stage 报告已删除，避免后续开发误读过时方案。

## 1. 背景

HallRZ EB-FVM/RZ solver 在深层 geometric MG 上遇到小 cut-cell volume ratio 问题。`mglev7` 的 rediscretized geometric operator 会导致 residual blow-up 或 coarse correction 向 sliver-neighborhood 注入 residual。因此不能简单降低 `tau` 或强开更深 geometric MG。

当前安全 fallback 是：

```text
geometric MG 到最后健康 level
mglev6 all-level aggregation
mglev7 guard reject
```

目标是用 inherited / Galerkin tail 替代 rejected geometric coarse tail：

```text
A_tail = R A_L^eff P
```

其中 `L` 是最后一个 admissible geometric level。

## 2. 已排除方案

### naive 2x2 piecewise-constant tail

基础代数合同可以成立：

```text
P1 preservation
R/P adjoint
RAP energy identity
RAP symmetry
```

但不能作为 production coarse space：

```text
512^2 CPU np=2/4:
    A_T e_T = r_T singular / RHS inconsistent

2048^2 GPU np=2:
    dense exact solve residual ~2.5e-15
    global residual decreases
    sliver/regular residual is injected from zero to O(1)
```

结论：问题不是 bottom solver 参数，也不是简单 Krylov 不够强，而是 coarse space 不合格。

### tail DOF 内部 nested harmonic 修补

在 naive tail DOF space 内再做 nested Schur/harmonic 修补不可行。它没有真正保护 level-L EB/sliver/boundary layer，仍会出现 singular/inconsistent 或 residual injection。

### homogeneous-only harmonic prolongation

只构造：

```text
P_harm = [-A_FF^{-1} A_FC; I]
```

不够。standalone correction 必须包含 protected layer particular solve：

```text
g_F = A_FF^{-1} r_F
e_F = g_F - A_FF^{-1} A_FC e_C
```

### row-normalization 修 P1

row-normalization 可以人为改善 P1，但会重新注入 residual，不允许作为 production 修复。

## 3. 当前有效数学路线

在最后健康 level `L` 上分裂：

```text
F = protected EB/sliver/boundary layer
C = regular core unknown
```

构造：

```text
H = -A_FF^{-1} A_FC
g_F = A_FF^{-1} r_F

P = [H; I]
S = P^T A_L^eff P
rhs_C_eff = P^T (r_L - A_L^eff g)
```

其中 `A_L^eff` 包含：

```text
EB-FVM/RZ operator
RZ alpha diagonal
domain Robin diagonal
EB Robin/Dirichlet/Neumann flux closure
all-level aggregation fold/expand 语义
```

重要结论：

```text
S 不是 roundoff symmetric，production bottom 不能默认 SPD CG。
当前 strict BiCGStab diagnostic 可达到 <= 1e-10 relative residual。
```

## 4. 关键阶段摘要

| 阶段 | 结论 |
|---|---|
| Stage 1 | naive tail nullspace/compatibility 诊断确认 512^2 singular/RHS inconsistent，2048^2 exact correction 注入 sliver residual。 |
| Stage 3 | tail DOF 内部 nested Schur/harmonic 修补不可行。 |
| Stage 4 | level-L F/C Schur + particular `g_F` 通过 residual split；homogeneous-only 不够。 |
| Stage 5 | dense BiCGStab 通过；`S` 非 SPD，不能用 SPD-only CG。 |
| Stage 6 | matrix-free Schur apply 与 dense reference 到 roundoff 一致。 |
| Stage 7 | 初版 matrix-free object 正确但 host scatter/gather 和 dense P 开销大。 |
| Stage 8 | indexed scatter/gather 不是主瓶颈，dense `P/P^T` 是主瓶颈。 |
| Stage 9 | sparse `P/P^T` 把 apply 明显降到 sub-ms 量级。 |
| Stage 10 | sparse block mirror 表达 Schur algebra 可行，但仍从 dense `A_L` 抽取。 |
| Stage 11 | 用 Fapply basis construction 可构造 blocks，但太慢。 |
| Stage 12 | expensive block construction 加 explicit gate，默认不触发。 |
| Stage 13 | block sparsity pattern 稳定。 |
| Stage 14 | pattern-driven value fill 正确，比 full construction 快。 |
| Stage 15 | coordinate-only 5-point pattern 对 AFF 缺 4 条 coupling。 |
| Stage 16 | expanded-support 5-point pattern 解释并修复 AFF missing coupling。 |
| Stage 17 | aggregation class/master metadata 足以直接恢复 effective DOF full support。 |
| Stage 18 | full-row cached-column fill 数值正确但性能不合格。 |
| Stage 19 | touched-row cached fill 正确；GPU 仍不优于 pattern fill。 |
| Stage 20 | local-stencil value formula 正确并大幅提速。 |
| Stage 21 | local cache pipeline 计时显示 value/reduce 和 dense-to-sparse mirror 是主项。 |
| Stage 22 | `HarmonicLocalStencilCache` 可用 sparse rows 直接驱动 `Sx` 和 `rhs_C_eff`。 |
| Stage 23 | pattern-indexed sparse accumulation 与 dense local-stencil rows 完全一致，CPU/GPU/MPI gate 均通过；dense block intermediate 仍保留作 reference。 |
| Stage 24 | pattern-indexed sparse accumulation 成为 local cache 主路径，移除 local-stencil dense AFF/AFC/ACF/ACC block buffer；CPU/GPU/MPI gate 均通过。 |
| Stage 25 | 加入 ownership/fold 统计，并把 sparse accumulation 收敛成局部小结构；CPU/GPU/MPI gate 均通过。 |
| Stage 26 | 把 ownership/fold/fan-in 统计拆入 `HarmonicOwnershipStats` helper，map 与统计职责分离；CPU/GPU/MPI gate 均通过。 |
| Stage 27 | 把 `full_to_eff` 映射拆入 `HarmonicFullToEffMap`，并用 `HarmonicLocalStencilCache::defineFromRows` 收敛 local cache materialization；CPU/GPU/MPI gate 均通过。 |
| Stage 28 | 把 local-stencil value fill 收敛为独立 helper 并返回 `HarmonicLocalStencilValueFillStats`；CPU/GPU/MPI gate 均通过。 |
| Stage 29 | 增加 `HarmonicLocalStencilValueFillInput`，封装 flattened-data 访问、domain 检查、RZ metric、Robin/flux presence 和 full-to-effective 查询；CPU/GPU/MPI gate 均通过。 |
| Stage 30 | 给 `HarmonicLocalStencilValueFillInput` 增加 `define()`，把外层手动字段赋值收敛成一次初始化；CPU/GPU/MPI gate 均通过。 |
| Stage 31 | 把 local-stencil value-fill loop 本体移入 `HarmonicLocalStencilValueFillInput::fillValues()`，外层 cache builder 只保留 input 初始化和 helper 调用；CPU/GPU/MPI gate 均通过。 |
| Stage 32 | 增加 `HarmonicLocalStencilFlatData`，把 managed MultiFab copy 与 flatten setup 从外层 cache builder 移入 helper；CPU/GPU/MPI gate 均通过。 |
| Stage 33 | 增加 `HarmonicEffRoleMap`，把 effective DOF 到 F/C 局部 row 的 `eff_to_f/eff_to_c` bookkeeping 移入 helper；CPU/GPU/MPI gate 均通过。 |
| Stage 34 | `construct_blocks` gate 内的 pattern/cached-column/touched-column/local-stencil sparse block check 报告共用 `emit_sparse_block_check`，减少报告构造重复；CPU/GPU/MPI gate 均通过。 |
| Stage 35 | `construct_blocks` gate 内重复的 Fapply-column basis setup 收敛到 `apply_level_column_to_yb`，pattern/cached/touched 三条旧诊断路径共用同一列应用入口；CPU/GPU/MPI gate 均通过。 |
| Stage 36 | pattern/cached/touched 的 stats、Schur probe、rhs probe 和 check 调用收敛到 `emit_sparse_block_probe`，保持输出字段和数值合同不变；CPU/GPU/MPI gate 均通过。 |
| Stage 37 | cached-column 与 touched-column 的 request/materialization 分别收敛到 `CachedColumnFillResult` / `TouchedColumnFillResult` 局部 helper；CPU/GPU/MPI gate 均通过。 |
| Stage 38 | `CachedColumnFillResult`、`TouchedColumnRequest`、`TouchedColumnFillResult` 移入 SparseRow 共享局部 helper 区域，减少 construct_blocks 下游主体噪声；CPU/GPU/MPI gate 均通过。 |
| Stage 39 | `row_pattern_summary` 内部匿名 Summary 改为 `HarmonicSparseRowPatternSummary` 共享局部结构；CPU/GPU/MPI gate 均通过。 |
| Stage 40 | 新增 `HarmonicSparseRowOps`，集中 SparseRow 的 add/count/apply/norm/diff/pattern 工具，删除对应分散 lambda；CPU/GPU/MPI gate 均通过。 |
| Stage 41 | `HarmonicLocalStencilCache` 移入 SparseRow 共享局部 helper 区域，local cache 的 applyS/makeRhs 语义未改变；CPU/GPU/MPI gate 均通过。 |
| Stage 42 | `HarmonicLocalStencilCache` 增加共享 Schur `applySFromRows/makeRhsFromRows`，member path、constructed reference、sparse probe 和 local stencil reference 共用同一份 Sx/rhs 公式；CPU/GPU/MPI gate 均通过。 |
| Stage 43 | `HarmonicLocalStencilCache` 增加 statsLine/pipelineLine，local sparse cache 的 stats/pipeline 报告从诊断主体收敛到 cache helper；CPU/GPU/MPI gate 均通过。 |
| Stage 44 | `SparseRow`、`HarmonicSparseRowPatternSummary`、`HarmonicSparseRowOps` 提升到文件级 anonymous namespace，`HarmonicLocalStencilCache` 暂留诊断局部；CPU/GPU/MPI gate 均通过。 |
| Stage 45 | `HarmonicLocalStencilCache` 提升到文件级 anonymous namespace，删除局部 duplicate cache 类型；CPU/GPU/MPI gate 均通过。 |
| Stage 46 | `HarmonicSparseBlockAccumulator` 提升到文件级 anonymous namespace，cached/touched column helpers 保持 reference-only 局部；CPU/GPU/MPI gate 均通过。 |
| Stage 47 | `HarmonicOwnershipStats`、`HarmonicFullToEffMap`、`HarmonicEffRoleMap` 提升到文件级 anonymous namespace；移除未使用的 `HarmonicFullToEffMap::get`，保持 CUDA build warning-free；CPU/GPU/MPI gate 均通过。 |
| Stage 48 | `HarmonicLocalStencilValueFillStats`、`HarmonicLocalStencilFlatData`、`HarmonicLocalStencilValueFillInput` 提升到文件级 anonymous namespace；local-stencil formula、Sx/rhs 与 reference roundoff 一致；CPU/GPU/MPI gate 均通过。 |
| Stage 49 | 新增 `HarmonicLocalStencilCacheBuildResult` / `HarmonicLocalStencilCacheBuilder`，把 flat-data、full-to-eff、ownership、role map、sparse accumulation、value fill、cache materialization 收敛成一个 production-candidate builder；CPU/GPU/MPI gate 均通过。 |
| Stage 50 | solver 侧新增 `eb_fvm_rz_galerkin_tail_production` / `eb_fvm_rz_galerkin_tail_direct_bottom` runtime gate；RZ EB-FVM small-cell aggregation 默认打开且可显式关闭；dense production-tail CUDA 下显式不可用；GPU 2048² default safe aggregation 相比 no-aggregation 20->14 iter、4.81s->4.02s。 |
| Stage 51 | solver 侧新增 `eb_fvm_rz_galerkin_tail_backend` 与 sparse-local cache 统计壳层；tail stats/diagnostic 日志增加 backend、DOF、nnz、build time、bottom iteration/residual 字段；sparse-local 未接入 production apply 时明确 skip 并安全回退；CPU np=2/4、GPU single-card np=2 通过。 |
| Stage 52 | 尝试把 solver-side sparse-local/direct tail bottom 接入 bottom path；严格 CPU 512² 测试暴露 singular/stall/不稳定行为，不能作为 production 验收。 |
| Stage 53 | 增强 Galerkin tail 的 global reduction、representative read、owner-mask 语义后，`P/R/RAP` 代数合同更严格，但也确认旧 fast direct-tail 路径不一致，不能作为性能结果。 |
| Stage 54 | 测试 weighted Galerkin 与 sampled-core restriction 变体；两者都不能同时满足 residual split、CPU multi-MPI 和 bottom robustness，全部保留为 rejected diagnostic。 |
| Stage 55 | 新增 `eb_fvm_rz_galerkin_tail_vcycle_bottom` 硬 gate，默认关闭；只有 `production=1 && direct_bottom=1 && vcycle_bottom=1` 才允许 tail bottom 影响 MLMG V-cycle。 |
| Stage 56 | final hardening：`prepareForSolve()`、tail cache build、`getDefaultBottomSolver()` 三处 gate 对齐；移除 production source 临时诊断 tag 和 dead builder block；CPU np=2/np=4、GPU 单卡 np=2 验证 tail-requested-but-vcycle-off 会明确 skip 并回退 safe path。 |

## 5. 最新测试结果

### Stage 56 验收测试矩阵

| Case | Backend | MPI | Mode | MG levels | Outer iter | Solve(s) | Bottom(s) | Final residual | Result |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 512^2 | CPU | 2 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 5 | 18 | 0.629187005 | 0.227768641 | 5.983861630e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 512^2 | CPU | 2 | safe fallback, tail off | 5 | 12 | 0.427910251 | 0.150620912 | 8.370139178e-06 | pass, NaN/Inf=0 |
| 512^2 | CPU | 4 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 5 | 15 | 0.354176895 | 0.162585224 | 8.633503545e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | tail requested, `production=1`, `direct=1`, `vcycle_bottom=0` | 7 | 15 | 4.189572275 | 0.507396656 | 8.871928303e-06 | pass, `reason=vcycle_bottom_disabled`, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | safe fallback, tail off | 7 | 13 | 3.763924266 | 0.438000878 | 8.510584228e-06 | pass, NaN/Inf=0 |

Stage 56 结论：

```text
1. 当前 production/default accepted path 是：
       RZ EB-FVM geometric MG
       + all-level small-cell aggregation
       + mglev7 guard reject
       + existing BiCGStab bottom
2. Harmonic/Galerkin tail bottom 仍不是 production 性能路径；
   direct tail 只有在 vcycle_bottom 显式打开时才可能接管 bottom，
   而该选项默认关闭且尚未通过 production correctness gate。
3. tail 参数不会再因只设置 production/direct/backend 而误建 cache 或改变 bottom solver。
4. CPU 512^2 bottom BiCGStab 仍有 run-to-run iteration variability；
   这是现有 safe fallback 的 bottom 行为，需要后续单独治理，不能用来证明 tail 成功。
```

### Stage 51 测试矩阵

| Case | Backend | MPI | Mode | Outer iter | Solve(s) | Bottom(s) | Bottom Krylov | Result |
|---|---|---:|---|---:|---:|---:|---|---|
| 512^2 | CPU | 2 | default aggregation, tail off | 14 | 0.475366820 | 0.167341953 | 14 calls, iter 129..201, avg 195.86, 13 failed bottom solves | pass, NaN/Inf=0 |
| 512^2 | CPU | 4 | default aggregation, tail off | 9 | 0.209150884 | 0.090378445 | 9 calls, iter 132..201, avg 193.33, 8 failed bottom solves | pass, NaN/Inf=0 |
| 512^2 | CPU | 2 | production=1, backend=sparse_local, direct=0 | 17 | 0.567812991 | 0.204729745 | 17 calls, iter 129..201, avg 196.76, 16 failed bottom solves | pass, sparse_local skip + safe fallback |
| 2048^2 | GPU single-card | 2 | default aggregation, tail off | 14 | 4.006154717 | 0.449768485 | 14 calls, iter 127..160, avg 140.07, 0 failed | pass, NaN/Inf=0 |
| 2048^2 | GPU single-card | 2 | aggregation off, tail off | 20 | 4.808599896 | 0.429409782 | 20 calls, iter 124..163, avg 144.00, 0 failed | pass, NaN/Inf=0 |

Stage 51 结论：

```text
1. 默认 aggregation 的 GPU 性能收益保持：
       2048^2 GPU np=2:
           aggregation off: 20 iter, 4.808599896 s
           aggregation on : 14 iter, 4.006154717 s
           speedup ~= 16.7%
2. CPU 512^2 的 bottom BiCGStab 经常达到 201 iteration cap 并被 MLMG
   标记 Bottom solve failed，但外层 residual 仍能达到 1e-6 目标且 phi/E finite。
3. `eb_fvm_rz_galerkin_tail_backend=1` 目前只是 sparse-local production
   接入壳层；未接入 `Sx`/`rhs_C_eff` 前只允许 skip+fallback，不作为性能结果。
4. 新增测试日志字段已经能报告 cache_backend、nlev/nf/nc、nnz、cache build time、
   bottom iterations 和 bottom relative residual。
```

### Stage 50 测试矩阵

| Case | Backend | MPI | Mode | Result |
|---|---|---:|---|---|
| 512^2 | CPU | 2 | aggregation on, tail=1, production off | pass, 16 iter, no tail cache |
| 512^2 | CPU | 2 | aggregation on, tail=1, production on, direct off | pass, cache build failed then safe fallback, 10 iter |
| 512^2 | CPU | 4 | default aggregation on | pass, 11 iter, solve 0.382993822 s |
| 2048^2 | GPU single-card | 2 | default aggregation on | pass, 14 iter, solve 4.022319901 s |
| 2048^2 | GPU single-card | 2 | aggregation off, tail off | pass, 20 iter, solve 4.812502234 s |
| 2048^2 | GPU single-card | 2 | aggregation on, tail off | pass, 14 iter, solve 3.938436371 s |
| 2048^2 | GPU single-card | 2 | aggregation on, tail=1, production off | pass, 14 iter, solve 3.892564924 s |

Stage 50 结论：

```text
1. 首轮明确性能收益来自已验收且现在默认开启的 all-level aggregation safe fallback：
       2048^2 GPU np=2: 20 iter -> 14 iter, solve 4.81 s -> 4.02 s,
       speedup ~= 16.4%.
2. solver-side dense Galerkin tail 不能作为 production 性能优化交付：
       它与 MyTest.cpp 中已通过的 sparse/local-stencil builder 不是同一套实现；
       在 512^2 aggregation case 中 dense cache 会 build_failed。
3. 新 runtime gate 防止 tail 诊断参数误伤正式 solve：
       production default off；
       direct_bottom default off；
       cache build failed 后回退 safe path。
4. CUDA build 已恢复；dense production-tail helper 在 CUDA 下显式不可用。
```

### Stage 49 测试矩阵

| Case | Backend | MPI | Mode | Result |
|---|---|---:|---|---|
| 512^2 | CPU | 2 | gate-off | pass |
| 512^2 | CPU | 4 | gate-on | pass |
| 2048^2 | GPU single-card | 2 | gate-on | pass |
| 2048^2 | GPU single-card | 2 | tail-off safe fallback | pass |

### 512^2 CPU np=4 gate-on

```text
pattern_fill          = 0.0256958 s
cached_column_fill    = 0.0526529 s
touched_column_fill   = 0.0207064 s
local_stencil_fill    = 2.5782e-05 s
local_cache_pipeline  = 0.00106209 s

ownership/fold:
    ranks = 4
    local_owner_min/max = 256 / 289
    owner_sum / mapped_sum / unmapped_sum = 1089 / 911 / 178
    effective fan-in min/p50/p95/max = 1 / 1 / 1 / 2
    agg master/sliver/folded/orphan owner = 884 / 27 / 27 / 0
    stats helper = HarmonicOwnershipStats
    mapping helper = HarmonicFullToEffMap
    value-fill helper = HarmonicLocalStencilValueFillStats
    value-fill input = HarmonicLocalStencilValueFillInput
    value-fill input init = HarmonicLocalStencilValueFillInput::define()
    value-fill loop = HarmonicLocalStencilValueFillInput::fillValues()
    flat-data helper = HarmonicLocalStencilFlatData
    F/C role-map helper = HarmonicEffRoleMap
    sparse block check report helper = emit_sparse_block_check
    Fapply-column helper = apply_level_column_to_yb
    sparse block probe helper = emit_sparse_block_probe
    cached fill result helper = reference-only CachedColumnFillResult
    touched request helper = reference-only TouchedColumnRequest
    touched fill result helper = reference-only TouchedColumnFillResult
    cached/touched helper structs remain local to construct_blocks diagnostics
    row pattern summary helper = HarmonicSparseRowPatternSummary
    sparse row ops helper = HarmonicSparseRowOps
    sparse block accumulator helper = HarmonicSparseBlockAccumulator
    local sparse cache helper = HarmonicLocalStencilCache
    shared Schur helper = HarmonicLocalStencilCache::applySFromRows/makeRhsFromRows
    local cache report helper = HarmonicLocalStencilCache::statsLine/pipelineLine
    file-scope row ops = SparseRow / HarmonicSparseRowPatternSummary / HarmonicSparseRowOps
    file-scope local cache = HarmonicLocalStencilCache
    file-scope metadata helpers = HarmonicOwnershipStats / HarmonicFullToEffMap / HarmonicEffRoleMap
    file-scope local-stencil builder helpers = HarmonicLocalStencilValueFillStats / HarmonicLocalStencilFlatData / HarmonicLocalStencilValueFillInput
    file-scope local cache builder = HarmonicLocalStencilCacheBuildResult / HarmonicLocalStencilCacheBuilder

local sparse cache:
    nnz = 4294
    estimated_bytes = 68704
    AFF/AFC/ACF/ACC nnz = 798 / 116 / 116 / 3264
    rhs_rel_diff_vs_lambda = 0
    sx_rel_diff_vs_lambda  = 0
    rhs_rel_diff_vs_reference = 1.40104e-16
    sx_rel_diff_vs_reference  = 1.30209e-16

pattern-indexed sparse accumulation:
    hits = 4505
    misses = 0
    nnz = 4294
    AFF/AFC/ACF/ACC nnz = 798 / 116 / 116 / 3264
    AFF/AFC/ACF/ACC row mismatch = 0
    AFF/AFC/ACF/ACC rel diff vs constructed = roundoff

matrix-free BiCGStab:
    iterations = 186
    relative_residual = 9.90131e-11
```

### 2048^2 GPU single-card np=2 gate-on

```text
pattern_fill          = 0.104239 s
cached_column_fill    = 0.413455 s
touched_column_fill   = 0.0938745 s
local_stencil_fill    = 0.000106832 s
local_cache_pipeline  = 0.00145824 s

ownership/fold:
    ranks = 2
    local_owner_min/max = 0 / 1089
    owner_sum / mapped_sum / unmapped_sum = 1089 / 911 / 178
    effective fan-in min/p50/p95/max = 1 / 1 / 1 / 2
    agg master/sliver/folded/orphan owner = 884 / 27 / 27 / 0
    stats helper = HarmonicOwnershipStats
    mapping helper = HarmonicFullToEffMap
    value-fill helper = HarmonicLocalStencilValueFillStats
    value-fill input = HarmonicLocalStencilValueFillInput
    value-fill input init = HarmonicLocalStencilValueFillInput::define()
    value-fill loop = HarmonicLocalStencilValueFillInput::fillValues()
    flat-data helper = HarmonicLocalStencilFlatData
    F/C role-map helper = HarmonicEffRoleMap
    sparse block check report helper = emit_sparse_block_check
    Fapply-column helper = apply_level_column_to_yb
    sparse block probe helper = emit_sparse_block_probe
    cached fill result helper = reference-only CachedColumnFillResult
    touched request helper = reference-only TouchedColumnRequest
    touched fill result helper = reference-only TouchedColumnFillResult
    cached/touched helper structs remain local to construct_blocks diagnostics
    row pattern summary helper = HarmonicSparseRowPatternSummary
    sparse row ops helper = HarmonicSparseRowOps
    sparse block accumulator helper = HarmonicSparseBlockAccumulator
    local sparse cache helper = HarmonicLocalStencilCache
    shared Schur helper = HarmonicLocalStencilCache::applySFromRows/makeRhsFromRows
    local cache report helper = HarmonicLocalStencilCache::statsLine/pipelineLine
    file-scope row ops = SparseRow / HarmonicSparseRowPatternSummary / HarmonicSparseRowOps
    file-scope local cache = HarmonicLocalStencilCache
    file-scope metadata helpers = HarmonicOwnershipStats / HarmonicFullToEffMap / HarmonicEffRoleMap
    file-scope local-stencil builder helpers = HarmonicLocalStencilValueFillStats / HarmonicLocalStencilFlatData / HarmonicLocalStencilValueFillInput
    file-scope local cache builder = HarmonicLocalStencilCacheBuildResult / HarmonicLocalStencilCacheBuilder

local sparse cache:
    nnz = 4294
    estimated_bytes = 68704
    AFF/AFC/ACF/ACC nnz = 798 / 116 / 116 / 3264
    rhs_rel_diff_vs_lambda = 0
    sx_rel_diff_vs_lambda  = 0
    rhs_rel_diff_vs_reference = 8.03129e-18
    sx_rel_diff_vs_reference  = 1.15199e-16

pattern-indexed sparse accumulation:
    hits = 4505
    misses = 0
    nnz = 4294
    AFF/AFC/ACF/ACC nnz = 798 / 116 / 116 / 3264
    AFF/AFC/ACF/ACC row mismatch = 0
    AFF/AFC/ACF/ACC rel diff vs constructed = roundoff

matrix-free BiCGStab:
    iterations = 184
    relative_residual = 8.51709e-11
```

### 2048^2 GPU tail-off safe fallback

```text
mglev6 aggregation accepted
mglev7 rejected by geom_vratio_below_guard
MLMG final iteration = 14
MLMG final residual = 8.409716163e-06
MLMG final residual/resid0 = 9.359728618e-07
phi/E finite
nan_count = 0
inf_count = 0
```

### 512^2 CPU np=2 gate-off

```text
construct_blocks = 0
sparse/local cache path correctly skipped
matrix-free BiCGStab:
    iterations = 186
    relative_residual = 9.90131e-11
naive exact tail:
    singular / RHS inconsistent, expected old failure mode
```

## 6. 当前代码结构

主要诊断代码位于：

```text
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.cpp
```

新增/使用的只读 solver diagnostic accessors 位于：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
```

包括：

```text
diagnosticGetEBFVMNodalGeometry
diagnosticGetEBFVMOpRecords
diagnosticGetEBFVMFluxRecords
diagnosticGetRobinBCDataMG
diagnosticGetRobinActiveMask
diagnosticGetSigma
diagnosticGetRZAlpha
diagnosticIsRZ
diagnosticGetEBFVMAggregationClass
diagnosticGetEBFVMAggregationMaster
```

这些 accessor 只读现有 cache，不改变 solver 状态。

## 7. 当前限制

```text
1. production MLMG bottom hookup 仍未验收；tail bottom 默认关闭。
2. HarmonicLocalStencilCache 已提升到文件级 helper，并有 solver-side gate/cache 壳层；
   但 strict sparse-local/direct tail bottom 未通过 CPU/GPU/MPI production correctness gate。
3. HarmonicSparseBlockAccumulator、metadata helpers、local-stencil builder helpers
   已提升到文件级 helper；local cache builder 已收敛为文件级 helper。
4. local-stencil cache build 已不再维护 dense AFF/AFC/ACF/ACC block buffer；constructed/dense reference diagnostics 仍存在。
5. 当前没有真正压缩 tail vector storage。
6. 还未实现 production-grade nonsymmetric bottom Krylov wrapper；不能默认 CG。
7. 临时 Codex 诊断 tag 已清理；MyTest.cpp 中仍保留
   RAP/exact/harmonic diagnostic 入口和普通 diagnostic id。
```

## 8. 下一步

Production 接入边界：

```text
1. 当前可冻结为 production 的优化是 safe aggregation fallback，而不是 Galerkin tail。
2. 若继续推进 tail，需要先重新设计 coarse space / P 或 bottom policy，
   解决 CPU 512^2 singular/stall 与 residual injection。
3. tail bottom 必须保持 runtime-gated default off，直到：
       CPU np=2/np=4
       GPU single-card np=2
       residual split
       q_EB_diff_RZ / NaN / Inf
   全部通过。
4. 后续若实现 production tail，应优先走 strict non-SPD Krylov 或 assembled sparse tail，
   并复用现有 gate/fallback 机制。
```

## 9. 必须保留的判断

```text
Do not tune bottom_max_iter/bottom_rel_tol to hide coarse-space failure.
Do not use rejected A_geom(mglev7).
Do not use naive 2x2 piecewise-constant tail in production.
Do not assume S is SPD.
Do not remove safe fallback.
Do not call production complete until CPU multi-MPI and GPU single-card multi-MPI both pass.
```

## 10. 冻结记录：2026-06-13

本版本暂时冻结。冻结含义：

```text
1. 当前可作为 AMReX production 候选的性能优化：
       all-level small-cell aggregation safe fallback
2. 当前不作为 production 的路径：
       harmonic/Galerkin tail bottom
3. 默认行为：
       tail bottom off
       vcycle_bottom off
       safe fallback on
4. 对外性能结论：
       2048^2 GPU np=2
       aggregation off: 20 iter / 4.808599896 s
       safe fallback : 14 iter / 4.006154717 s
       speedup ~= 16-17%
```

冻结前已完成清理：

```text
1. production solver source 中无临时 Codex 诊断 tag。
2. MyTest.cpp 中原临时 tag 已改为普通 diagnostic id：
       eb_fvm_rap_probe
       eb_fvm_tail_exact_correction
3. 测试目录临时 Backtrace/log/plot/checkpoint 残留已清理。
4. Stage 52-56 的失败路径、gate 规则和测试结果已写入本报告。
```

冻结时仍存在的问题：

```text
1. deep geometric mglev7 的 rediscretized EB-FVM operator 仍不可用；
   不能通过降低 tau 或强开 mglev7 解决。
2. naive 2x2 Galerkin tail coarse space 会产生 singular/RHS inconsistent
   或 residual injection，不能进入 production。
3. harmonic/Galerkin tail 的 P/R/RAP 代数合同在诊断中基本成立，
   但 strict sparse-local/direct tail bottom 尚未通过 CPU/GPU/MPI production gate。
4. tail Schur operator S 非 SPD；production bottom 不能默认 CG。
5. CPU 512^2 safe fallback bottom BiCGStab 有 iteration variability，
   有时会 hit bottom iteration cap，但外层 solve 仍可收敛且 phi/E finite。
6. 目前没有真正压缩 tail vector storage，也没有 production-grade
   nonsymmetric bottom Krylov wrapper。
```

留给未来的工作：

```text
1. 重新设计 tail coarse space / prolongation P，目标是 exact correction
   不向 sliver-neighborhood 或 regular zero-residual 区域注入 residual。
2. 明确 non-SPD tail bottom policy：
       matrix-free BiCGStab
       assembled sparse tail matrix
       或其他 robust nonsymmetric solver
   不能通过放宽 bottom tolerance 或增加 max_iter 作为修复。
3. 设计 tail cache 生命周期：
       geometry/regrid/change-BC 时重建；
       固定几何下尽量跨 solve/PIC step 复用。
4. 若重新接入 tail，必须保持 runtime gate default off，并重新通过：
       CPU np=2
       CPU np=4
       GPU single-card np=2
       residual split
       q_EB_diff_RZ / NaN / Inf
5. WarpX 侧若使用本版本，应把它看作 safe aggregation 优化版本，
   不要依赖 Galerkin tail 提供性能收益。
```
