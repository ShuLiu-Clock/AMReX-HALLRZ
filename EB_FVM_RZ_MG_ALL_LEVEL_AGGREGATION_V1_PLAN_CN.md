# EB-FVM/RZ small-cell-aware all-level MG aggregation v1 代码计划

版本：2026-06-10  
目标读者：后续 Codex / AMReX EB-FVM solver implementer  
适用目录：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX
```

## 0. Resume rule

每次 Codex context compact / continuation / 新会话恢复本任务时，必须先读取：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_ALL_LEVEL_AGGREGATION_V1_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_CODE_PLAN_CN.md
```

其中：

```text
EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md 是数学合同。
EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_CODE_PLAN_CN.md 记录已完成 bottom-only 版本。
本文件是当前 all-level aggregation v1 的实施计划。
```

注意术语变化：

```text
旧 CODE_PLAN_CN.md 里的 v1 = bottom-level aggregation。
本文件从当前任务开始采用的新命名：
  v0 = 已完成的 bottom-only aggregation correctness/performance baseline。
  v1 = 本文件设计的 all-level aggregation。
```

后续 compact 后如果看到两个文档对 v1 的定义不同，以本文件为当前任务准。

## 1. 总目标和硬门禁

目标是在 AMReX `MLEBNodeFVLaplacian` 内把已验证的 bottom-only aggregation 推广到所有合格 MG 层，让 HallRZ/RZ EB-FVM 在包含 small cut-cell volume ratio 的深层 MG hierarchy 中稳定工作，同时恢复或提升 solve 性能。

核心数学合同不变：

```text
e_H      = E ehat_H
Ahat_H  = E^T A_H E
rhat_H  = E^T r_H
P_eff    = P E
R_eff    = E^T R
```

v1 的硬决策：

```text
1. full-layout reduced semantics
   MLMG/MultiFab 的 box layout 和外部存储不压缩。
   聚合只在 MLEBNodeFVLaplacian 内部通过 E/E^T 约束 sliver DOF。

2. all-level aggregation
   开启 eb_fvm_rz_small_cell_aggregation=1 后，默认对所有合格 sliver MG 层启用 aggregation。

3. sliver-driven trigger
   每个 MG level 只要存在 theta < theta_target 的 active sliver，且 metadata 检查通过，就聚合该层。

4. diagnostics-only health metrics
   chi、diagonal dynamic range、graph health 在 v1 只打印诊断，不作为硬停层规则。

5. small-geometry trigger and admissibility guard
   aggregation 不是普通 cut-boundary smoothing。v1 必须先确认 candidate level 确实
   进入了 small-geometry regime，才允许把 `theta < theta_target` 的 active DOF 聚合。
   否则 MMS 中常见的半体积 EB/边界节点会被误分类为 sliver，破坏原本稳定的 full-space MG。

   ```text
   eb_fvm_rz_aggregation_geom_trigger_tau = 1e-2
   allow aggregation only if min_{V>0 active transfer geometry} V_planar/V_regular_planar
                           < trigger_tau
   ```

   trigger 只决定“是否需要 aggregation”；不触发时该层保留 full-space MG。

   实测证明：某些 coarse level 即使 active sliver relation 合格，只要全几何 active
   Vratio 已低于约 1e-3，full 或 aggregated bottom 都会 residual blow-up。因此 v1
   保留独立的粗层几何硬门禁：

   ```text
   eb_fvm_rz_aggregation_geom_guard_tau = 1e-3
   reject if min_{V>0 active transfer geometry} V_planar/V_regular_planar < guard
   ```

   该 guard 不是 sliver 聚合阈值，也不是 dmask transfer validity 的替代品；它只判断
   candidate MG level 本身是否 admissible。

6. tau 只保留为 last-resort safety guard
   不允许把 eb_fvm_rz_cut_coarsen_stop_tau 当作主要稳定策略。
```

阶段门禁：

```text
任何阶段未完成本文件列出的验收标准，不允许进入下一阶段。
不得为了通过阶段临时调大 tau、调低 MCL、增大 max_iter 或吞掉 diagnostics。
不得只用 finite/no-NaN/no-Inf 声称正确性通过。
必须有 MMS、解析解、冻结 RHS reference solve 或等价参考解证据。
必须做多 MPI 测试；单进程通过不等于阶段完成。
CPU MPI 默认最多 4 ranks。
GPU 测试必须包含单卡多 MPI smoke。
开启 aggregation 后必须给出相对安全 baseline 的性能收益或明确瓶颈报告。
```

## 2. 范围和不变量

允许修改的主要区域：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
Tests/LinearSolvers/NodeEB_HallRZ/*
```

除非有明确证据和单独审查，不修改：

```text
MLMG.H / MLMG.cpp
MLLinOp
MLNodeLinOp public storage/interface
WarpX caller
```

必须保持的数值和物理不变量：

```text
fine-level EB-FVM stencil 不变
EB Dirichlet / Neumann / Robin unified flux closure 不变
RZ integrated finite-volume residual 口径不变
RZ strict planar geometry convention 不变
domain face Robin 数据继续使用 coordinate-positive derivative convention
EB Robin/Neumann 数据继续使用 fluid-to-covered EB normal convention
single-AMR-level 限制不在本 v1 中解除
```

sliver 分类必须使用：

```text
theta = V_planar / V_regular_planar
```

禁止作为 sliver/停层主判据：

```text
RZ-weighted volume ratio
r metric
HallRZ alignment rule
三整数 coarsening rule
```

## 3. 当前 v0 状态和 v1 改造方向

当前 v0 已有的 bottom-only 能力：

```text
isAggregatedBottom(amrlev, mglev)
foldAggregatedBottom()
expandAggregatedBottom()
FapplyAggregatedBottom()
FsmoothAggregatedBottom()
prepareForSolve() 中只选择一个 aggregated bottom
restriction/interpolation 只在 bottom target/source 上 fold/expand
```

v1 的核心重构：

```text
isAggregatedBottom -> isAggregatedLevel
single aggregated bottom metadata -> per-level aggregation metadata
fold/expand/Fapply/Fsmooth bottom helper -> generic per-level helper
prepareForSolve() 成功聚合某层后继续扫描更粗层
只在 metadata 失败、orphan、cap 超限或 tau safety 触发时截断 MG hierarchy
```

full-layout 语义要求：

```text
聚合层 MultiFab 仍然有 full nodal entries。
sliver entries 不是独立 DOF。
输入到聚合层 operator/smoother 前必须等价于 E ehat。
聚合层 operator 输出必须等价于 E^T A E，并清零 sliver residual entries。
restriction 到聚合层后必须执行 E^T fold。
从聚合层 interpolation 前必须执行 E expand。
```

## 4. 数据结构设计

建议在 `MLEBNodeFVLaplacian` 内引入 per-level aggregation state。命名可按 AMReX 风格调整，但语义必须完整。

每个 level state 至少包含：

```text
valid
amrlev
mglev
sliver_count
healthy_count
active_count
orphan_count
max_hop_used
min_theta
min_chi diagnostic
max_diag_ratio diagnostic
class iMultiFab
master relation iMultiFab/MultiFab
scratch MultiFab for expand input full-space
scratch MultiFab for full-space apply output
scratch MultiFab for fold accumulation
```

node class 语义：

```text
-1 inactive / covered / V<=0 / dmask<0
 0 healthy active independent DOF / master candidate
 1 sliver active node, theta < theta_target
 2 Dirichlet correction boundary, dmask==1
```

single-master embedding：

```text
每个 sliver s 选择一个 healthy master m。
e_s = e_m。
weight = 1。
E * 1 = 1。
Dirichlet / covered / inactive node 不得作为 master。
```

master search：

```text
使用 open-face conductance graph。
允许边必须有正 open conductance / aperture，并且 neighbor 是 active connected node。
禁止跨 covered node、inactive node、zero-aperture face、EB wall、operator-disconnected component。
默认 max_hops = 4。
多个候选 master 优先选 strongest open-conductance path，再按确定性 tie-break 排序。
```

MPI/GPU 安全要求：

```text
fold sliver contribution 到 master 时，master 可能在 ghost/shared node。
必须使用 ghost accumulation + SumBoundary() 或等价 MPI-safe 机制。
不得依赖单 box 或单 rank 假设。
GPU kernel 内如需要 sliver->master 累加，必须使用 atomic add 或先做 per-box accumulation 后同步。
```

## 5. 参数接口

保留：

```text
eb_fvm_rz_small_cell_aggregation
eb_fvm_rz_aggregation_theta_target
eb_fvm_rz_aggregation_max_hops
eb_fvm_rz_aggregation_verbose
eb_fvm_rz_aggregation_max_sliver_count
eb_fvm_rz_cut_coarsen_stop_tau
```

新增：

```text
eb_fvm_rz_aggregation_mode = all | bottom
eb_fvm_rz_aggregation_geom_trigger_tau = 1e-2
eb_fvm_rz_aggregation_geom_guard_tau = 1e-3
eb_fvm_rz_aggregation_max_level_active_count = 5000
```

默认：

```text
eb_fvm_rz_small_cell_aggregation = 0
eb_fvm_rz_aggregation_mode = all
eb_fvm_rz_aggregation_theta_target = 0.57
eb_fvm_rz_aggregation_geom_trigger_tau = 1e-2
eb_fvm_rz_aggregation_geom_guard_tau = 1e-3
eb_fvm_rz_aggregation_max_hops = 4
eb_fvm_rz_aggregation_verbose = 0
```

active-count cap 兼容策略：

```text
新增 eb_fvm_rz_aggregation_max_level_active_count。
兼容读取旧 eb_fvm_rz_aggregation_max_bottom_active_count。
如果两个参数都存在，新参数优先。
```

geometry trigger / guard 策略：

```text
eb_fvm_rz_aggregation_geom_trigger_tau 默认 1e-2。
eb_fvm_rz_aggregation_geom_guard_tau 默认 1e-3。
两者都使用 planar V/V_regular，不使用 RZ-weighted volume，不使用 r metric。
两者都扫描 active transfer geometry 的正体积节点。

trigger_tau:
  若 geom_min_Vratio >= trigger_tau，则认为该层不是 small-geometry aggregation
  目标，即使存在 theta < theta_target 的普通 cut-boundary 半体积节点，也跳过聚合。

guard_tau:
  若 geom_min_Vratio < guard_tau，则认为 candidate MG level 不 admissible，必须
  reject 并在该层前截断。

512^2 HallRZ PIC-like reproducer 的 RED/GREEN 证据：
  mglev=4: geom_min_Vratio=0.001953125，可聚合并通过。
  mglev=5: geom_min_Vratio=0.00048828125，full bottom、bottom aggregation、
           all-level aggregation 都 residual blow-up。

64^2 MMS 证据：
  mglev=1..4: geom_min_Vratio=0.5，原 full-space MG 稳定且误差正常。
  若只按 theta_target=0.57 聚合，会把普通半体积节点误当 sliver 并 residual blow-up。
  因此必须先过 small-geometry trigger。

因此 v1 必须在 mglev=5 前截断，而不是把该层继续保留为 full 或 aggregated level。
这说明当前 all-level aggregation 只解决 active sliver correction-space 病态；
它不承诺修复全几何极小正体积导致的 coarse operator admissibility 问题。
```

sliver-count cap 策略：

```text
v0 的 max_sliver_count=64 是 bottom-only 安全限制。
v1 all-level 可以继续把它作为 per-level 保护，但不得因为某层 sliver_count > cap 就静默忽略。
正确行为是：
  1. 打印 reject reason。
  2. 在该层前截断，或进入明确 fallback。
  3. 不允许继续保留未聚合的危险 sliver level。
```

## 6. 调用路径设计

### 6.1 prepareForSolve()

推荐顺序：

```text
MLNodeLinOp::prepareForSolve()
buildMasks()
EB-FVM mask adjustment
refreshEBFVMData()
build candidate MG geometry / EB records
for each mglev:
    compute theta and health diagnostics
    compute geometric admissibility min Vratio
    if geom_min_Vratio < eb_fvm_rz_aggregation_geom_guard_tau:
        reject and truncate before this level
    if geom_min_Vratio >= eb_fvm_rz_aggregation_geom_trigger_tau:
        mark non-aggregated and continue
    if no sliver:
        mark non-aggregated and continue
    else:
        build per-level aggregation metadata
        if metadata valid and within caps:
            mark this level aggregated
            continue scanning deeper levels
        else:
            truncate before this level with explicit reason
            break
apply bottom dot-mask adjustment if final bottom is aggregated
allocate/reuse per-level scratch caches
```

不得在某层成功聚合后停止扫描。只有失败层才允许截断 hierarchy。

### 6.2 Restriction

语义：

```text
R_eff = E_l^T R
```

实现：

```text
先调用现有 RZ integral restriction，得到 full coarse residual。
如果 coarse target level aggregated：
    foldAggregatedLevel(coarse, coarse, level_state)
    sliver residual 加到 master。
    sliver entry 清零。
```

禁止：

```text
直接丢弃 sliver residual。
只改 transfer_valid 而不 fold residual。
```

### 6.3 Interpolation

语义：

```text
P_eff = P E_l
```

实现：

```text
如果 coarse source level aggregated：
    expandAggregatedLevel(temp_full, coarse, level_state)
    调用现有 interpolation(temp_full -> fine)
否则：
    走现有 interpolation
```

禁止：

```text
让 interpolation 直接读取 sliver independent correction。
```

### 6.4 Fapply

语义：

```text
Ahat_l = E_l^T A_l E_l
```

实现：

```text
public Fapply()
    if isAggregatedLevel(amrlev, mglev):
        FapplyAggregatedLevel()
    else:
        FapplyFullSpace()

FapplyAggregatedLevel()
    x_full = E xhat
    y_full = A x_full
    yhat   = E^T y_full
```

要求：

```text
FapplyFullSpace() 必须保持原行为。
scratch MultiFab 必须复用，不能在每次 apply 内频繁分配。
聚合层输出 sliver entry 必须清零或保持 reduced-space 约束。
```

### 6.5 Fsmooth

语义：

```text
聚合层 smoother 只能在 reduced space 内更新。
```

实现：

```text
Fsmooth()
    if isAggregatedLevel(amrlev, mglev):
        FsmoothAggregatedLevel()
    else:
        原 full smoother
```

首版 v1 采用 matrix-free reduced minimal-residual smoother：

```text
res  = rhs - Ahat sol
ares = Ahat res
alpha = <res, ares> / <ares, ares>
sol += alpha * res
```

要求：

```text
dot product 只统计 valid reduced DOF。
sliver entries 不得作为 independent smoother unknown。
bottom 和 intermediate 聚合层使用同一个 reduced semantics。
若某路径无法保证 reduced semantics，必须明确 abort，不允许静默退回 full-space smoother。
```

## 7. Diagnostics

production diagnostics 必须可读、可 grep，并且不要依赖临时 tag。

每个 MG level 至少输出：

```text
mglev
aggregated = 0/1
theta_target
min_theta
count(theta < theta_target)
count(theta < 1e-2)
count(theta < 1e-3)
active_count
healthy_count
sliver_count
orphan_count
max_hop_used
min_chi diagnostic
max_diag_ratio diagnostic
reject_reason if any
```

recommended log tags：

```text
eb_fvm_rz_aggregation_check
eb_fvm_rz_aggregation_accept
eb_fvm_rz_aggregation_reject
eb_fvm_rz_aggregation_stop
eb_fvm_rz_aggregation_summary
```

temporary diagnostics 如需加入源码，必须带：

```text
[SHULIU-CODEX-DIAG:eb-fvm-alllevel-agg:20260610]
```

最终验收前必须清除所有 temporary diagnostics。

## 8. 分阶段实施和验收

### Stage A: freeze v0 baseline

目标：确保当前 bottom-only v0 正确性和速度作为对照组冻结。

必须记录：

```text
代码 commit/hash 或 git diff 状态
输入文件
grid size
MCL
tau
aggregation 参数
actual MG levels
MLMG iteration count
solve time
Fapply/Fsmooth/bottom timer if available
MMS error or reference error
MPI ranks
GPU device count
```

最小测试：

```text
512^2 HallRZ PIC-like reproducer:
  aggregation off, tau=1e-3
  aggregation off, tau=1e-4 expected RED/failure or clear bad behavior
  v0 bottom-only aggregation on, tau=1e-4

MMS:
  inputs.hall_rz_eb_robin_mms
  inputs.hall_rz_eb_dirichlet_mms
  remaining HallRZ Robin face cases if available
```

验收：

```text
CPU single-rank 通过
CPU MPI np=2/4 通过
GPU single-rank 通过
GPU single-card MPI np=2 通过
512^2 v0 aggregation correctness 通过
MMS 误差无退化
记录 baseline 表格
```

未通过不得进入 Stage B。

### Stage B: per-level metadata refactor

目标：把 bottom-only metadata 重构成 per-level metadata，但暂时保持 `aggregation_mode=bottom` 与 v0 行为一致。

实现：

```text
新增 per-level state 容器。
isAggregatedLevel() 支持任意 mglev。
isAggregatedBottom() 只作为 compatibility wrapper。
buildAggregationMetadata(amrlev, mglev) 不再假设 bottom。
fold/expand helper 接受 level state。
```

验收：

```text
aggregation off 结果与 Stage A baseline 一致。
aggregation_mode=bottom 结果与 Stage A v0 一致。
all-level mode 暂不启用 numerical path，只允许 diagnostic dry-run。
CPU single-rank 通过。
CPU MPI np=2/4 通过。
GPU single-card MPI np=2 smoke 通过。
无新增临时 diagnostics 残留。
```

未通过不得进入 Stage C。

### Stage C: all-level metadata and stop policy

目标：prepareForSolve() 能扫描所有 MG 层，对每层独立 accept/reject aggregation。

实现：

```text
成功聚合某层后继续扫描更粗层。
失败层必须给出 reject reason。
只有 geometry guard/reject/tau/orphan/cap 才截断 hierarchy。
chi/diagonal 只打印，不截断。
```

验收：

```text
512^2 reproducer 能看到多个 candidate level 的 per-level summary。
2048^2 reproducer 能复现 min_theta 小层，并给出 accept/reject 链路。
aggregation off 的 tau 行为不变。
aggregation on 不允许 silent keep unsafe unaggregated sliver level。
CPU single-rank 通过。
CPU MPI np=2/4 通过。
GPU single-card MPI np=2 smoke 通过。
```

未通过不得进入 Stage D。

### Stage D: all-level transfer semantics

目标：实现 intermediate level 的 `E^T R` 和 `P E`。

必须测试代数性质：

```text
random residual r:
  sum(E^T r) == sum(r) within reduction roundoff

random ehat:
  expand 后所有 sliver value == master value
  E*1 == 1

transfer adjointness:
  <E^T R r, ehat> == <R r, E ehat>
```

验收：

```text
single-box relative error <= 1e-13 where applicable。
MPI/multibox error 接近 reduction roundoff。
restriction 不丢 sliver residual。
interpolation 不读取 independent sliver correction。
CPU single-rank 通过。
CPU MPI np=2/4 通过。
GPU single-card MPI np=2 通过。
```

未通过不得进入 Stage E。

### Stage E: all-level Fapply/Fsmooth reduced semantics

目标：任意聚合 MG 层都使用 `E^T A E` 和 reduced smoother。

实现：

```text
FapplyAggregatedLevel 泛化 bottom wrapper。
FsmoothAggregatedLevel 使用 matrix-free reduced minimal-residual smoother。
bottom 和 intermediate 聚合层走同一 reduced semantics。
scratch cache per-level 复用。
```

验收：

```text
512^2 HallRZ PIC-like reproducer tau=1e-4 不再 residual blow-up。
mglev=5 这类 geom_min_Vratio < 1e-3 的 coarse level 必须被 guard 拒绝。
64^2 MMS 中 geom_min_Vratio=0.5 的普通 cut-boundary levels 必须被 trigger 跳过，
不得强行 aggregation。
iteration count <= v0 bottom-only。
solve time <= v0 bottom-only；若不满足，必须给出 timer 拆分并继续优化，不能宣布性能阶段完成。
CPU single-rank 通过。
CPU MPI np=2/4 通过。
GPU single-rank 通过。
GPU single-card MPI np=2 通过。
```

未通过不得进入 Stage F。

### Stage F: MMS correctness and boundary coverage

目标：确认 all-level aggregation 不破坏 EB/face boundary physics。

必须测试：

```text
inputs.hall_rz_eb_robin_mms
inputs.hall_rz_eb_dirichlet_mms
inputs.hall_rz_changing_eb_robin_control
remaining HallRZ Robin face cases
```

对照：

```text
aggregation off safe tau baseline
v0 bottom-only aggregation
v1 all-level aggregation
```

验收：

```text
MMS relLinf / relL2 不比 v0 明显退化。
EB Robin/Dirichlet 边界误差分布无异常局部 spike。
changing EB Robin 多次 solve 误差保持稳定。
q_EB_diff_RZ 或等价 flux balance 在 roundoff/既有容差内。
CPU MPI np=2/4 通过。
GPU single-card MPI np=2 通过。
```

未通过不得进入 Stage G。

### Stage G: 2048^2 large reproducer and performance

目标：验证原始 WarpX/PIC 几何对应的大网格 small-Vratio failure 得到解决，且性能符合目标。

测试组：

```text
2048^2 HallRZ static/frozen RHS reproducer:
  aggregation off, tau=1e-3 safe baseline
  aggregation off, tau=1e-4 RED/failure baseline
  v0 bottom-only aggregation, tau=1e-4
  v1 all-level aggregation, tau=1e-4
```

必须记录：

```text
actual MG levels
每层 aggregation summary
MLMG iterations
initial/final residual
first failing iteration if RED
solve time
prepareForSolve time
Fapply/Fsmooth/bottom timers if available
GPU memory use if available
```

验收：

```text
v1 tau=1e-4 不 residual blow-up。
v1 actual MG levels 不得包含 geom guard 已判定 inadmissible 的 coarse level。
若 guard 与 tau=1e-3 在该几何上给出相同截断层数，必须明确记录这是 coarse geometry
admissibility 限制，不得伪装成 all-level aggregation 已经恢复更深 MG hierarchy。
v1 iteration count 低于或等于 v0 bottom-only。
v1 solve time 明显优于 v0 bottom-only 和 tau=1e-3 safe baseline。
如果 solve time 未提升，必须定位瓶颈到 Fapply/Fsmooth/transfer/bottom/setup 中至少一个明确项，不能冻结为完成版。
CPU MPI np=4 通过缩小版等价测试。
GPU single-card MPI np=2 通过。
```

未通过不得进入 Stage H。

### Stage H: hardening, cleanup, final acceptance

目标：把 v1 做成可交接、可维护、无临时痕迹的版本。

负向测试：

```text
orphan sliver case:
  必须 reject/stop，不能强行连到非法 master。

max_hops sweep:
  max_hops=2/4/8 的 orphan/iteration/solve_time 行为可解释。

cap sweep:
  max_sliver_count 触发时必须有明确 reject reason。

aggregation_mode=bottom:
  必须仍能回退 v0 行为。

aggregation off:
  必须保持原 tau stop 行为。
```

清理：

```text
删除临时日志、Backtrace、plotfile、profiler 大输出。
保留必要输入文件、测试脚本、最终报告。
grep -R "SHULIU-CODEX-DIAG" Src/LinearSolvers/MLMG Tests/LinearSolvers/NodeEB_HallRZ
必须无临时 tag。
```

最终验收：

```text
Stage A-G 全部通过。
CPU single-rank 通过。
CPU MPI np=2/4 通过。
GPU single-rank 通过。
GPU single-card MPI np=2 通过。
MMS correctness 通过。
512^2 reproducer correctness/performance 通过。
2048^2 reproducer correctness/performance 通过。
无临时 diagnostics。
文档更新，明确功能范围、限制、调用路径、参数和测试结果。
```

## 9. 测试命令模板

环境：

```bash
source /home/shuliu/work/gpu_warpx2026/bin/activate
cd /home/shuliu/work/cuda_warpx_202604/AMReX/Tests/LinearSolvers/NodeEB_HallRZ
```

构建：

```bash
make -j4
```

CPU 单进程：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_warpx_pic_repro_512 <runtime overrides>
```

CPU MPI，最多 4 ranks：

```bash
mpiexec -n 2 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_warpx_pic_repro_512 <runtime overrides>
mpiexec -n 4 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_warpx_pic_repro_512 <runtime overrides>
```

GPU 单卡：

```bash
CUDA_VISIBLE_DEVICES=0 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_warpx_pic_repro_512 <runtime overrides>
```

GPU 单卡多 MPI：

```bash
CUDA_VISIBLE_DEVICES=0 mpiexec -n 2 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_warpx_pic_repro_512 <runtime overrides>
```

如果当前 build 生成的 executable 名称不同，以 `ls main2d*.ex` 为准，但测试报告必须记录实际命令。

建议 runtime overrides：

```text
eb_fvm_rz_small_cell_aggregation=0/1
eb_fvm_rz_aggregation_mode=all/bottom
eb_fvm_rz_aggregation_theta_target=0.57
eb_fvm_rz_cut_coarsen_stop_tau=1.e-3/1.e-4
mlmg.verbose=1
```

压力测试：

```text
正常 PIC-like 对照使用 rel_tol=1.e-6。
MMS / frozen RHS 压力测试增加 rel_tol=1.e-10 或更严格。
压力测试必须记录准确度和时间，不能替代正常容差测试。
```

## 10. 结果记录模板

每个阶段必须把结果整理成表格，至少包含：

```text
case
grid
backend CPU/GPU
MPI ranks
aggregation off/bottom/all
theta_target
tau
requested MCL
actual MG levels
aggregated levels
MLMG iterations
solve time
prepare time
Fapply time if available
Fsmooth time if available
bottom time if available
error metric
flux/balance metric
pass/fail
notes
```

推荐表头：

```text
| Stage | Case | Grid | Backend | MPI | Agg | Tau | MG levels | Agg levels | Iter | Solve(s) | Error | Pass | Notes |
```

## 11. 当前实测结果（2026-06-10）

本节记录当前实现的 acceptance 数据。后续 compact / 新会话不得只看代码猜测行为。

核心参数：

```text
eb_fvm_rz_small_cell_aggregation = 1
eb_fvm_rz_aggregation_mode = all
eb_fvm_rz_aggregation_theta_target = 0.57
eb_fvm_rz_aggregation_geom_trigger_tau = 1.e-2
eb_fvm_rz_aggregation_geom_guard_tau = 1.e-3
eb_fvm_rz_cut_coarsen_stop_tau = 1.e-4
```

已通过测试：

```text
512^2 HallRZ PIC-like reproducer:
  CPU np=1: mglev=4 aggregated, mglev=5 guard reject, 12 iter, solve 0.645 s
  CPU np=4: mglev=4 aggregated, mglev=5 guard reject, 11 iter, solve 0.272 s
  GPU np=2 single-card: mglev=4 aggregated, mglev=5 guard reject, 12 iter, solve 1.020 s

512^2 safe baseline, aggregation off, tau=1.e-3:
  CPU np=1: 20 iter, solve 0.904 s

2048^2 HallRZ PIC-like reproducer:
  GPU np=2 single-card all-mode:
    mglev=6 aggregated, mglev=7 guard reject, 14 iter, solve 3.979 s
  GPU np=2 single-card safe baseline, aggregation off, tau=1.e-3:
    mglev=7 tau reject, 20 iter, solve 4.815 s

MMS / boundary coverage, CPU np=4:
  inputs.hall_rz_eb_robin_mms: pass, relLinf ~6.9005e-4
  inputs.hall_rz_eb_dirichlet_mms: pass, relLinf ~1.5761e-3
  inputs.hall_rz_changing_eb_robin_control: pass, 8 repeated solves stable
  inputs.hall_rz_robin_rhi: pass
  inputs.hall_rz_robin_zhi: pass
  inputs.hall_rz_robin_both: pass
  inputs.hall_rz_nonzero_inlet_dirichlet_mg: pass

MMS / boundary coverage, GPU np=2 single-card:
  inputs.hall_rz_eb_robin_mms: pass
  inputs.hall_rz_eb_dirichlet_mms: pass
  inputs.hall_rz_changing_eb_robin_control: pass
```

重要 RED/GREEN 结论：

```text
RED:
  如果只按 theta_target=0.57 触发 aggregation，64^2 MMS 中 geom_min_Vratio=0.5
  的普通半体积 EB/边界节点会被误聚合，CPU np=4 residual blow-up。

GREEN:
  加入 geom_trigger_tau=1.e-2 后，MMS 普通半体积层打印
  reason=geom_vratio_not_small 并保留 full-space MG，误差回到 aggregation-off baseline。
```

当前限制：

```text
本轮自然触发的 512^2 / 2048^2 HallRZ reproducer 都只聚合最终 retained bottom
level（512: mglev=4；2048: mglev=6）。代码已经实现 per-level fold/expand/apply/smooth
路径，但尚缺一个真实 small-geometry case 同时聚合 intermediate 和 bottom 多个 MG
levels 的 acceptance 测试。

因此当前版本可用于 HallRZ small-geometry bottom-level 聚合加速和 guard hardening；
若后续要宣称“多层同时 aggregation 已完全验收”，必须新增一个会自然触发多个
admissible aggregated MG levels 的 MMS/frozen-RHS case，并通过 CPU np=4 与 GPU
single-card np=2。
```

## 12. 风险清单

### 12.1 inconsistent reduced space

只做 transfer pruning 或只改 dot mask 是错误修复。必须同时保持：

```text
E^T R
P E
E^T A E
reduced smoother
reduced bottom dot behavior
```

### 12.2 intermediate smoother 退回 full-space

如果 intermediate aggregated level 的 smoother 仍把 sliver 当 independent unknown，V-cycle 仍可能被污染。该路径必须 abort 或走 reduced smoother。

### 12.3 MPI fold race

sliver residual fold 到 master 时必须 MPI/GPU 安全。单 rank 正确不代表多 rank 正确。

### 12.4 over-aggregation 性能风险

all-level 聚合可能增加每层 Fapply/Fsmooth wrapper 成本。必须通过 timer 确认：

```text
减少的 iteration / 更深 MG levels 收益 > fold/expand/apply wrapper 成本。
```

如果 wrapper 成本过高，优先优化 scratch reuse、fused fold/expand kernel、per-level aggregation selection，不要回退到不一致数学。

### 12.5 EB Robin 误归因

本 v1 不修改 EB Robin 数学。若出现边界误差，先检查：

```text
fold/expand 是否跨越 EB wall
master 是否非法选到 Dirichlet/covered node
restriction residual 是否守恒
domain face positive-coordinate derivative convention 是否被误改
```

不要先改 EB Robin flux closure。

## 13. v1 完成定义

v1 只有同时满足以下条件才算完成：

```text
Stage A-H 全部通过。
CPU 单进程、CPU MPI np=2/4、GPU 单进程、GPU 单卡 MPI np=2 全部通过。
MMS 正确性通过。
512^2 和 2048^2 reproducer RED/GREEN 对照完整。
all-level aggregation 相对 v0 bottom-only 或 tau=1e-3 safe baseline 有明确性能收益。
没有临时 diagnostic tag。
没有未清理测试垃圾。
文档中已记录最终功能范围、限制、调用路径、参数和实测结果。
```
