# EB-FVM/RZ small-cell-aware MG aggregation 代码实施计划

版本：2026-06-09  
目标读者：后续 Codex / AMReX EB-FVM solver implementer  
适用目录：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX
```

## 0. Resume rule

每次 Codex context compact / continuation / 新会话恢复本任务时，必须先读取：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_CODE_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md
```

然后按需要再读取：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_REFACTOR_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_EB_BC_UNIFIED_THEORY_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_HARMONIC_TAIL_CODE_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
```

本文件是代码实施计划；数学合同以
`EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md` 为准。

## 1. 总目标和阶段门禁

目标是在 AMReX `MLEBNodeFVLaplacian` 内实现 small-cell-aware MG coarse-space
aggregation，用一致的 reduced correction space 处理 HallRZ/RZ EB-FVM coarse level 的
small `Vratio` failure。

核心合同：

```text
e_H       = E ehat_H
Ahat_H   = E^T A_H E
rhat_H   = E^T r_H
P_eff     = P E
R_eff     = E^T R
```

阶段门禁：

```text
任何阶段未完成本文件列出的验收标准，不允许进入下一阶段。
不得为了进入下一阶段临时调松验收标准。
不得把 residual blow-up 通过单纯调大 tau、增大 max_iter 或吞掉 diagnostics 来掩盖。
```

强制验收补充：

```text
任何 solver / aggregation 阶段必须通过多 MPI 测试后，才能宣布阶段完成。
单进程通过只能说明 basic smoke 通过，不等于阶段验收通过。
CPU MPI 测试默认不超过 4 ranks；GPU 路径需要做单卡多 MPI smoke。
正确性必须有 MMS、解析解、冻结 RHS reference solve 或等价参考解证据。
只验证 finite / no-NaN / no-Inf 不足以证明正确性，只能作为 smoke signal。
开启 small-cell aggregation 后，不能只要求“能跑”；必须相对安全基线给出明确性能收益。
若聚合路径正确但性能没有明显提升，该阶段不得视为性能目标完成，必须继续定位 Fapply/Fsmooth/bottom/transfer 的瓶颈。
```

v1 明确定位：

```text
v1 = bottom-level aggregation correctness / mechanism validation
v1 不承诺最终最快
v2 才做 all-level aggregation 以保留更深 MG levels 并追求速度
```

## 2. 代码边界和不变量

### 2.1 允许修改的主要区域

首版应局限在：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
Tests/LinearSolvers/NodeEB_HallRZ/*
```

除非后续明确证明必须，不修改顶层 `MLMG` vector storage，不做 true compressed storage，
不改 `MLNodeLinOp::xdoty()` 的 final 接口。

### 2.2 必须保持的物理和数值不变量

不得修改：

```text
fine-level EB-FVM open-face flux formula
EB Neumann / Dirichlet / Robin unified boundary-flux closure
RZ strict planar geometry convention
RZ RHS / residual integrated finite-volume 口径
physical domain face positive-coordinate derivative convention
EB normal fluid-to-covered convention
```

RZ small-cell 分类必须使用：

```text
theta = V_planar / V_regular_planar
```

禁止使用：

```text
RZ-weighted volume ratio
r metric
HallRZ alignment rule
三整数 coarsening rule
```

### 2.3 v1 固定决策

v1 采用：

```text
full-layout reduced semantics
bottom-level aggregation only
single-master embedding
bounded BFS master search
theta < theta_target as the only sliver classifier
v1 sliver-count cap to avoid aggregating long cut-boundary chains
chi / diagonal dynamic range diagnostic-only
```

默认运行时参数：

```text
eb_fvm_rz_small_cell_aggregation = 0
eb_fvm_rz_aggregation_theta_target = 0.57
eb_fvm_rz_aggregation_max_hops = 4
eb_fvm_rz_aggregation_verbose = 0
eb_fvm_rz_aggregation_max_bottom_active_count = 5000
eb_fvm_rz_aggregation_max_sliver_count = 64
```

`eb_fvm_rz_cut_coarsen_stop_tau` 保留，但不再作为 aggregation enabled path 的主策略。

当前 v1 实现说明：

```text
theta_target=0.57 是为了覆盖 512^2 HallRZ PIC-like reproducer 中
min_theta=0.560546875 的孤立 sliver 集合。
max_sliver_count=64 是 v1 安全保护；若候选 bottom 的 sliver 数超过该值，
说明它更像 extended cut-boundary chain，不进入 v1 aggregation，而是在该候选层前安全截断。
这不是最终 all-level aggregation 策略；v2 需要重新设计并审查。
```

## 3. v1 数据结构设计

在 `MLEBNodeFVLaplacian` 内新增 private metadata，命名可按 AMReX 风格调整，但语义必须清楚。

### 3.1 Level 状态

需要记录：

```text
m_eb_fvm_rz_aggregation_enabled
m_eb_fvm_rz_aggregation_theta_target
m_eb_fvm_rz_aggregation_max_hops
m_eb_fvm_rz_aggregation_verbose
m_eb_fvm_rz_aggregated_bottom_amrlev
m_eb_fvm_rz_aggregated_bottom_mglev
m_eb_fvm_rz_aggregated_bottom_valid
```

v1 只允许：

```text
amrlev == 0
mglev == m_num_mg_levels[0]-1
```

成为 aggregated bottom。

### 3.2 Node 分类

建议一个 `iMultiFab`：

```text
m_eb_fvm_agg_class[amrlev][mglev]
```

分类值建议：

```text
-1 inactive / covered / V<=0 / dmask<0
 0 healthy active master candidate
 1 sliver active node
 2 homogeneous Dirichlet correction boundary
```

healthy 条件：

```text
dmask == 0
V_planar > 0
theta >= theta_target
```

sliver 条件：

```text
dmask == 0
V_planar > 0
theta < theta_target
```

Dirichlet correction boundary：

```text
dmask == 1
```

Dirichlet correction boundary 不得作为 ordinary master。

### 3.3 Single-master relation

建议一个 `iMultiFab` 或 `MultiFab` 存储 master offset：

```text
m_eb_fvm_agg_master[amrlev][mglev]
  comp 0: master_di
  comp 1: master_dj
  comp 2: valid_master
```

v1 只允许 bounded local offset；默认 `max_hops=4`。若未来需要跨更远距离或跨多个 tile，
再升级为稀疏 relation。

对于每个 sliver：

```text
e_s = e_m
weight = 1
```

必须满足：

```text
E * 1 = 1
weight >= 0
sum(weight) = 1
```

### 3.4 Reduced dot mask

必须在 `resizeMultiGrid()` 确定 bottom 后，更新 `m_bottom_dot_mask`：

```text
healthy active master DOF: keep original dot mask
sliver active DOF:        set dot mask to 0
covered / Dirichlet:      set dot mask to 0
```

只改 dot mask 不够；`restriction`、`interpolation`、`Fapply` 也必须使用同一个 `E`。

## 4. v1 调用路径设计

### 4.1 prepareForSolve

顺序要求：

```text
MLNodeLinOp::prepareForSolve()
buildMasks()
EB-FVM mask adjustment
refreshEBFVMData()
small-cell aggregation candidate analysis
resizeMultiGrid(new_size) if needed
build aggregation metadata for final bottom
apply reduced bottom dot mask
```

candidate policy：

```text
for mglev = 1..current_deepest:
    compute theta diagnostics
    if no theta < theta_target:
        accept level normally and continue
    else:
        attempt bounded-BFS aggregation for this mglev
        if active_count/sliver_count exceeds v1 caps:
            reject this level
            resizeMultiGrid(mglev)
        else if all slivers have legal master:
            keep this level as aggregated bottom
            resizeMultiGrid(mglev + 1)
        else:
            reject this level
            resizeMultiGrid(mglev)
        stop scanning deeper levels
```

不得在 v1 中继续 coarsen below an aggregated level。

### 4.2 Master search

使用 open-face conductance graph，不用几何距离。

允许边：

```text
open conductance > 0
open aperture > 0
neighbor not covered/inactive
```

禁止跨越：

```text
covered node
inactive node
zero aperture face
EB wall
operator-disconnected component
```

bounded BFS：

```text
default max_hops = 4
search frontier 每一跳需要 ghost fill / boundary synchronization
选择 reachable healthy master 中 strongest open-conductance path 的节点
```

如果找不到 master：

```text
orphan_sliver_count += 1
candidate level invalid
```

### 4.3 Restriction: R_eff = E^T R

实现方式：

```text
1. 先调用现有 FVM/RZ integral restriction，得到 full coarse residual r_H
2. 若目标 coarse level 是 aggregated bottom：
       rhat = E^T r_H
       sliver residual 加到 master
       sliver entry 清零
```

fold 需要 MPI/box 安全：

```text
使用 one-ghost temporary MultiFab
GPU kernel 内 atomic add 到 master offset
调用 SumBoundary() 汇总 shared-node / ghost contribution
最后写回 owned valid nodes
```

不得丢弃 sliver residual。

### 4.4 Interpolation: P_eff = P E

实现方式：

```text
1. 若 coarse source 是 aggregated bottom，先构造 full coarse correction e_H = E ehat_H
2. sliver entry 复制 master value
3. 调用现有 FVM/RZ interpolation
```

不得让现有 interpolation 直接读取 sliver independent correction。

### 4.5 Fapply: Ahat = E^T A E

需要先重构 `Fapply()`：

```text
public Fapply()
  if aggregated bottom:
      FapplyAggregatedBottom()
  else:
      FapplyFullSpace()
```

`FapplyFullSpace()` 是现有 `Fapply()` 主体迁移出来的 private helper，不改变行为。

aggregated bottom wrapper：

```text
x_full = E xhat
y_full = A x_full   // 调用 FapplyFullSpace
yhat   = E^T y_full
```

当前实现要求：

```text
FapplyAggregatedBottom() / foldAggregatedBottom() 必须复用 per-level scratch MultiFab。
不得在 bottom Krylov 的每次 apply 中反复分配 in_full/out_full/sliver_inc。
否则 small-cell aggregation 虽然可能减少 outer iteration，但会被 bottom apply 分配成本抵消。
```

输出中 sliver entry 必须为 0，master entry 包含 sliver row contribution。

### 4.6 Fsmooth policy

v1 不实现 reduced smoother。

如果 aggregated bottom 进入：

```text
Fsmooth()
bottom smoother
Krylov failure fallback smoothing
```

必须 abort，并说明：

```text
Aggregated bottom v1 supports only matrix-free Krylov bottom solve.
Reduced smoother is not implemented.
```

不得使用 full-space smoother 后再投影回 Range(E)。

## 5. 分阶段实施和验收

### Stage 0: diagnostic-only

目标：不改变任何 numerical result，只输出 coarse small-cell / graph health。

新增或整理 diagnostics：

```text
min_theta
count(theta < 0.5)
count(theta < 0.1)
count(theta < 1e-2)
count(theta < 1e-3)
min_chi diagnostic
count(chi < 0.5, 0.1, 1e-2) diagnostic
diagonal dynamic range diagnostic
healthy_active_count
sliver_active_count
orphan_sliver_count
```

验收：

```text
aggregation off 时所有 baseline 结果与修改前 roundoff-level 一致
能定位 512^2 failure 的 sliver level
能打印 2048^2 MCL=3/4/5 的 bottom health 信息
CPU 单进程通过
CPU MPI np=2/4 通过
GPU 单卡单 MPI smoke 通过
GPU 单卡多 MPI smoke 通过
```

未通过不得进入 Stage 1。

### Stage 1: build E metadata, no solve semantics

目标：构造 aggregation relation，但不让 solve 使用它。

实现：

```text
classify nodes
bounded BFS master search
record master offsets
record orphan count
diagnostic check E*1
```

验收：

```text
max_abs(E*1 - 1) <= roundoff
所有 sliver valid master 都是 healthy active dmask==0 node
所有 sliver weight sum = 1
所有 weight nonnegative
orphan_sliver_count 正确触发 reject-level logic
max_hops=2/4/8 sweep 输出稳定
不跨 covered/inactive/zero-aperture/EB wall
CPU 单进程、CPU MPI np=2/4、GPU 单卡多 MPI smoke 通过
```

未通过不得进入 Stage 2。

### Stage 2: algebraic fold/expand tests, no full solve

目标：验证 `E^T` fold、`E` expand 和 operator wrapper 的代数一致性。

测试内容：

```text
random residual r: sum(E^T r) == sum(r)
random ehat: E*1 preservation
random ehat: energy identity
transfer adjointness: <E^T R r, ehat> == <r, P E ehat>
```

验收：

```text
residual conservation relative error <= 1e-13 single-box double
MPI/multibox 误差接近 reduction roundoff
energy identity relative error <= 1e-12
transfer adjointness error 在现有 MLMG transfer convention 允许范围
q_EB_diff_RZ 不受影响
CPU 单进程、CPU MPI np=2/4、GPU 单卡多 MPI smoke 通过
```

未通过不得进入 Stage 3。

### Stage 3: v1 aggregated-bottom solve RED/GREEN

目标：验证 bottom-level `E^T A E` 能消除已知 blow-up。

必须启用：

```text
eb_fvm_rz_small_cell_aggregation = 1
eb_fvm_rz_aggregation_theta_target = 0.57
eb_fvm_rz_aggregation_max_hops = 4
eb_fvm_rz_aggregation_max_sliver_count = 64
```

必须测试：

```text
inputs.hall_rz_warpx_pic_repro_512, tau=1e-4
inputs.hall_rz_warpx_pic_repro, MCL=3/4/5
inputs.hall_rz_eb_robin_mms
inputs.hall_rz_eb_dirichlet_mms
inputs.hall_rz_changing_eb_robin_control
```

验收：

```text
512^2 deep MG 不再 residual geometric blow-up
2048^2 residual 不再先降后增到 O(1)
NaN count = 0
Inf count = 0
phi/E range 无非物理跳变
q_EB_diff_RZ = roundoff
MMS relLinf 不退化
changing-EB-Robin 每步误差保持 step0 量级
bottom Krylov 不进入 unsupported Fsmooth fallback
CPU 单进程通过
CPU MPI np=2/4 通过
GPU 单卡单 MPI 通过
GPU 单卡多 MPI 通过
```

v1 允许 wall time 不优于旧 `tau=1e-3` conservative stop。若正确性失败，不得进入 Stage 4。

### Stage 4: hardening and negative tests

目标：确认 fallback 和错误路径清楚可靠。

测试：

```text
构造 orphan sliver case，确认 stop before level
强制 bottom_solver=smoother 或触发 bottom Fsmooth，确认清晰 abort
aggregation off/on 对 non-sliver case 结果一致
max_hops sweep 记录 orphan/iteration/solve_time
```

验收：

```text
orphan 不会被强行连到 Dirichlet/covered/inactive node
unsupported smoother path 不会静默给出结果
diagnostics 无临时 tag 残留
CPU/GPU/MPI smoke 全通过
```

Stage 4 通过后，v1 才能作为 frozen correctness baseline。

### Stage 5: v2 all-level aggregation design review

只有 v1 frozen 后才允许进入 v2。

v2 目标：

```text
对每个含 theta<0.5 sliver 的 MG level 构造 E_l
允许 aggregation level 继续作为 intermediate MG level
实现 aggregated intermediate-level Fapply/Fsmooth/transfer semantics
保留更深 MG levels
追求 wall time 和 iteration 优于 tau-stop baseline
```

v2 开始前必须重新提交设计审查，不允许直接从 v1 bottom wrapper 扩散打补丁。

## 6. 测试权限和命令规则

用户已授权：

```text
CPU 测试最多 4 cores / MPI ranks
允许 GPU 测试
需要使用 GPU 单卡多 MPI 测试验证 MPI 正确性
```

环境：

```bash
source /home/shuliu/work/gpu_warpx2026/bin/activate
cd /home/shuliu/work/cuda_warpx_202604/AMReX
```

GNUmake 测试目录：

```text
Tests/LinearSolvers/NodeEB_HallRZ
```

建议构建：

```bash
cd /home/shuliu/work/cuda_warpx_202604/AMReX/Tests/LinearSolvers/NodeEB_HallRZ
make -j4
```

CPU/MPI 测试不得超过：

```bash
mpiexec -n 4 ...
```

GPU 单卡多 MPI 测试必须显式限制单卡，例如按当前环境可用方式使用：

```bash
CUDA_VISIBLE_DEVICES=0 mpiexec -n 2 ...
CUDA_VISIBLE_DEVICES=0 mpiexec -n 4 ...
```

若具体 MPI/GPU runtime 要求额外 bind/mapping 参数，必须在测试记录中写明。

禁止：

```text
未说明预期耗时就启动 production GPU job
MPI ranks > 4
git push
git reset --hard
git clean -f / -fd
rm -rf
```

## 7. 诊断和清理规则

临时诊断必须包含：

```text
[SHULIU-CODEX-DIAG:eb-fvm-aggregation:20260609]
```

进入阶段验收前必须确认：

```bash
grep -R "SHULIU-CODEX-DIAG" Src/LinearSolvers/MLMG Tests/LinearSolvers/NodeEB_HallRZ
```

允许保留 production diagnostics，但必须没有临时 tag。

测试产生的临时日志、plotfile、Backtrace、profiler 大输出应清理，只保留必要输入文件、测试脚本和明确要求保留的报告。

## 8. 风险清单

### 8.1 bottom smoother 风险

v1 已实现 aggregated bottom reduced minimal-residual smoother，用于 MLMG bottom fallback / final smoothing。
该 smoother 必须继续使用同一个 `E^T A E` reduced operator 和 bottom dot mask；不得退回 full-space sliver smoother。
若后续改动导致 aggregated bottom `Fsmooth()` 绕过 reduced semantics，应视为 correctness regression。

### 8.2 dot mask 假修复风险

只把 sliver 从 `m_bottom_dot_mask` 去掉不够。必须同时实现：

```text
E^T R
P E
E^T A E
E^T r
```

否则是 inconsistent coarse space。

### 8.3 MPI ghost fold 风险

sliver residual fold 到 master 时，master 可能位于 shared node / ghost node。必须使用 ghost accumulation + `SumBoundary()` 或等价 MPI-safe 机制。

### 8.4 RZ axis 误判风险

near-axis regular nodes 不得因 RZ absolute volume 小被标为 sliver。sliver 判断只看 planar cut volume ratio。

### 8.5 EB Robin 误归因风险

本任务不是修 EB Robin flux closure。若 residual 失败，先检查 aggregation metadata、`E^T A E` wrapper、bottom solver consistency，不要先改 EB Robin 公式。

## 9. v1 完成定义

v1 只有同时满足以下条件才算完成：

```text
Stage 0-4 全部通过
代码中没有临时 diagnostic tag
CPU 单进程通过
CPU MPI np=2/4 通过
GPU 单卡单 MPI 通过
GPU 单卡多 MPI 通过
已记录 512^2 / 2048^2 RED/GREEN 对照
已记录 aggregation off/on 正确性对照
已更新本文件中的实际测试结果或单独报告路径
```

v1 完成后才允许讨论 v2 all-level aggregation 的代码方案。
