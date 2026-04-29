# EB-FVM 当前能力与使用报告（最新）

本文档记录当前 AMReX nodal EB-FVM Poisson 求解链路已经验证成功的能力、推荐使用方式、回归输入和已知限制。本文档取代此前零散的 EB Neumann / Robin / RZ Stage 1 阶段报告。

## 1. 当前可用能力

当前已经验证的核心能力是：

```text
Nodal EB-FVM + MLMG
+ EB inhomogeneous Neumann
+ physical Dirichlet / Neumann / Robin
+ Cartesian 2D
+ RZ axisymmetric metric
```

具体包括：

- 2D Cartesian regular no-EB 路径。
- 2D Cartesian EB-FVM enabled 但 EB outside-domain 的 regular-limit。
- 2D Cartesian line cut EB，支持 EB homogeneous / inhomogeneous Neumann。
- 2D Cartesian cut EB + physical D/N/R mixed boundary。
- RZ regular no-EB，支持 no-axis 与 axis `r=0`。
- RZ EB-FVM enabled + EB outside-domain regular-limit。
- RZ line cut EB + EB homogeneous / inhomogeneous Neumann。
- RZ axis + cut EB Neumann。
- RZ + EB Neumann + physical Dirichlet / Neumann / Robin mixed。
- HallRZ grid-aligned geometry 的 EB Neumann + physical Robin + PIC-like source smoke。

当前主线已经可以作为霍尔推力器 RZ 静电 Poisson 求解基础：

```text
RZ + EB inhomogeneous Neumann + physical D/N/R
```

## 2. 数学与数据约定

### 2.1 求解方程

Cartesian 2D：

```text
div(sigma grad phi) = rhs
```

RZ：

```text
(1/r) d_r(r sigma d_r phi) + d_z(sigma d_z phi) = rhs
```

当前测试中 `sigma` 多数为常数，但算子接口按 `sigma` 路径保留。

### 2.2 EB Neumann 约定

EB 边界条件：

```text
d phi / d n = g_EB
```

EB 法向固定为：

```text
n_EB = n_fluid_to_covered
```

即从流体计算区域指向 covered 区域。

EB Neumann RHS 注入采用守恒通量口径：

```text
q_EB,total = - int_Gamma sigma g_EB dS              (Cartesian)
q_EB,total^RZ = - int_Gamma sigma g_EB r dS         (RZ)
```

注入后对账：

```text
q_EB,added = sum_i V_i Delta rhs_i                 (Cartesian)
q_EB,added^RZ = sum_i V_i^RZ Delta rhs_i           (RZ)
```

验收条件：

```text
q_EB,total ~= q_EB,added
q_EB,total^RZ ~= q_EB,added^RZ
```

该对账只统计 EB inhomogeneous Neumann 注入项，不混入 physical boundary Neumann / Robin 常数项。

### 2.3 physical Neumann / Robin 约定

physical boundary 是计算域矩形外边界，不是 EB。

当前约定：用户侧 physical Neumann / Robin 数据按坐标正方向导数传入。

例如 high-side：

```text
r = r_max: dphi/dr
z = z_max: dphi/dz
```

low/high side 的 outward-normal 符号由实现内部处理。

Robin 形式：

```text
a phi + b dphi/dn = f
```

测试驱动中构造 high-side Robin 数据时使用坐标正方向导数：

```text
r-hi: f = a phi_exact + b dphi_exact/dr
z-hi: f = a phi_exact + b dphi_exact/dz
```

`r=0` RZ axis 必须使用 regularity：

```text
dphi/dr = 0
```

不要在 RZ axis 上设置 Robin。

## 3. RZ metric 口径

当前推荐口径：

```text
eb_fvm_rz_metric_mode = 1
eb_fvm_rz_geom_weighted = 0
```

含义：

- 测试侧 / 用户侧传入 planar nodal EB geometry。
- solver 内部负责乘 RZ `r` metric。
- 不要传入已经乘了 `r` 的 nodal volume / area，避免 double counting。

RZ 体积加权误差：

```text
||e||^2_{L2,Vr} = sum_i V_i^RZ e_i^2
```

RZ 中主误差指标为：

```text
relL2_Vr
```

## 4. EB nodal geometry

EB-FVM 需要 nodal dual-control-volume geometry：

```text
V_i
A_{x-/r-}, A_{x+/r+}
A_{y-/z-}, A_{y+/z+}
A_EB
```

当前支持两种来源：

### 4.1 generic geometry coarsening

通用 cut EB 测试使用 fine-level geometry，然后通过内部：

```text
coarsenEBNodalGeometry
```

生成 coarse-level geometry。

这条路径对一般 line/slanted EB 已经可用，但 coarse-level cut EB correction 在某些 pathological 几何下可能低效。

### 4.2 user-provided geometry on all MG levels

现在支持用户对任意 MG level 显式传入 EB nodal geometry：

```text
setEBNodalGeometry(amrlev, mglev, mf)
```

如果某层提供了 user geometry，则 solver 使用该 geometry，不再用 generic coarsening 覆盖。

选择逻辑：

```text
G(amrlev,mglev) = user geometry, if provided
               = coarsenEBNodalGeometry(previous level), otherwise
```

HallRZ 当前默认使用该能力：每个 aligned MG level 重新生成 analytic Hall nodal geometry。

### 4.3 EB-FVM transfer coarse-node validity

EB-FVM transfer 不只用 coarse nodal volume 判断候选点是否可用。当前 full coarsening
和 semi-coarsening 的 interpolation / restriction 都使用：

```text
valid_H = (V_H > 0) && (dmask_H >= 0)
```

含义：

```text
dmask_H = 0   active correction unknown，参与 transfer
dmask_H = 1   physical Dirichlet correction node，保留为 homogeneous correction boundary
dmask_H < 0   covered / inactive node，不是 correction unknown，不能作为 transfer anchor
```

因此 covered coarse nodes 会从 transfer stencil 中排除，并对剩余 valid weights 重新归一化。
保留参数：

```text
amrex.eb_fvm_transfer_skip_coarse_covered = 1
```

这是默认语义；若显式设为 `0`，只应作为 debug fallback，不是推荐路径。

## 5. 已验证回归与推荐输入

### 5.1 通用 2D/RZ EB-FVM regression

目录：

```text
Tests/LinearSolvers/NodeEB_Neumann_Mix
```

推荐输入：

```text
inputs.2d
inputs.2d_eb_hom
inputs.2d_mix_dnr
inputs.2d_poly
inputs.2d_slanted_poly
inputs.rz_noaxis_cut_g1
inputs.rz_axis_cut_g1
inputs.rz_axis_cut_mixed_dnr
```

编译：

```bash
cd Tests/LinearSolvers/NodeEB_Neumann_Mix
make -j4
```

运行示例：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.2d_mix_dnr
./main2d.gnu.TEST.TPROF.MPI.ex inputs.rz_axis_cut_mixed_dnr
```

关键输出：

```text
Final Iter
relLinf
relL2_V 或 relL2_Vr
q_EB_total
q_EB_added
q_EB_diff
diag_axis_error   (RZ axis case)
```

### 5.2 HallRZ debug / regression

目录：

```text
Tests/LinearSolvers/NodeEB_HallRZ
```

推荐输入：

```text
inputs.hall_rz_geom
inputs.hall_rz_mms
inputs.hall_rz_spt100_mms
inputs.hall_rz_robin_zhi
inputs.hall_rz_robin_rhi
inputs.hall_rz_robin_both
inputs.hall_rz_pic_source_smoke
inputs.hall_rz_nonzero_inlet_dirichlet_mg
```

编译：

```bash
cd Tests/LinearSolvers/NodeEB_HallRZ
make -j4
```

运行示例：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_spt100_mms hall_mms_case=1
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_pic_source_smoke hall_source_mode=1 hall_vary_source=1 hall_repeat_solve=1
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_nonzero_inlet_dirichlet_mg
```

`inputs.hall_rz_nonzero_inlet_dirichlet_mg` 覆盖：

```text
rhs = 0
phi_inlet = 300
max_coarsening_level >= 1
g_EB = 0
```

### 5.3 HallRZ PIC smoke minimal

目录：

```text
Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke
```

推荐输入：

```text
inputs.hall_rz_pic_smoke_minimal
```

编译：

```bash
cd Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke
make -j4
```

运行：

```bash
./main2d.gnu.TEST.MPI.ex inputs.hall_rz_pic_smoke_minimal
```

默认输出为 summary-only：

```text
pic_smoke_summary: step=..., iter=..., residual=..., q_EB_diff_RZ=..., phi_min=..., phi_max=..., E_max=..., nan_count=..., inf_count=..., rel_delta_phi=..., rel_delta_E=...
```

## 6. 输出控制

新增：

```text
hall_verbosity
```

含义：

```text
0 = summary only
1 = basic diagnostics
2 = geometry / EB2 summary
3 = full debug maps, when combined with hall_print_geometry=1
```

推荐：

```text
NodeEB_HallRZ debug: hall_verbosity = 2
NodeEB_HallRZ_PICSmoke: hall_verbosity = 0
```

AMReX MLMG 自身输出由：

```text
verbose
bottom_verbose
```

控制。

PIC smoke minimal 默认：

```text
verbose = 0
bottom_verbose = 0
hall_verbosity = 0
```

## 7. 推荐容差

当前验证结果支持以下建议：

```text
MMS / regression: rel_tol = 1e-10
保守 PIC 首跑:    rel_tol = 1e-8
PIC smoke 候选:   rel_tol = 1e-6
```

`tolerance-to-reference` 已显示，在当前 HallRZ PIC-like static source 中，`rel_tol=1e-6` 相对于 `1e-10` reference 的电场差异远小于 `1e-3`。

## 8. 当前已知限制

当前不支持或不建议作为 Stage 1 主线使用：

- EB Robin。
- 3D EB-FVM。
- periodic FV production path。
- curved EB geometry generator。
- high-order cut-cell geometry。
- generic cut EB coarse operator / transfer 高性能优化。

说明：

- EB Robin 需要将 `-(a/b) phi_Gamma` 加入 operator / smoother / coarse operator，当前未做。
- periodic FV path 已有 experimental 诊断，但 bottom quotient-space 问题未作为 Stage 1 目标解决。
- 通用 2D cut EB mixed boundary 中，coarse-level EB correction 可能低效；这不影响 fine-level conservation 或 solution correctness，但会增加 MLMG 迭代数。
- HallRZ grid-aligned geometry 已通过 analytic MG geometry 避免 generic coarse geometry mismatch。

## 9. 推荐最小验收

对任意新输入，至少检查：

```text
q_EB_diff ~= 0
Final Iter 不明显退化
relL2_V 或 relL2_Vr 合理
N_NaN = 0
N_Inf = 0
phi/E range 无非物理跳变
```

PIC-like repeat solve 额外检查：

```text
iter_k 不系统性漂移到 25+
phi_min/phi_max/E_max 不随步数非物理漂移
rel_delta_phi, rel_delta_E 平滑变化
```
