# HallRZ 当前结果与使用报告（最新）

本文档专门总结 SPT-100-like HallRZ grid-aligned EB 几何的当前结果、使用方式和 PIC smoke 推荐配置。本文档是 HallRZ 当前唯一推荐报告。

## 1. 当前目标

当前 HallRZ 路径服务于霍尔推力器 RZ 静电场 Poisson solve smoke / regression：

```text
SPT-100-like RZ geometry
+ grid-aligned EB channel/plume geometry
+ EB inhomogeneous Neumann
+ axis Neumann
+ inlet Dirichlet
+ r-hi / z-hi physical Robin
+ PIC-like source smoke
```

当前不包含：

```text
particle push / collision / ionization / magnetic field / electron transport model
```

## 2. 几何定义

RZ 坐标：

```text
x = r
y = z
```

SPT-100-like 默认几何：

```text
r_min = 0
r_max = 0.070 m
z_min = 0
z_max = 0.080 m
lob   = 0.035 m
hib   = 0.050 m
out   = 0.040 m
```

流体区域：

```text
channel: 0 < z < out, lob < r < hib
plume:   out < z < z_max, 0 < r < r_max
```

covered 区域：

```text
low block:  0 < r < lob, z < out
high block: hib < r < r_max, z < out
```

EB 四段：

```text
Gamma1: r = lob, 0 < z < out       normal = -e_r
Gamma2: r = hib, 0 < z < out       normal = +e_r
Gamma3: z = out, 0 < r < lob       normal = -e_z
Gamma4: z = out, hib < r < r_max   normal = -e_z
```

通道出口开口：

```text
z = out, lob < r < hib
```

不是 EB，因为 channel fluid 与 plume fluid 连通。

## 3. 网格对齐要求

HallRZ 当前第一版要求：

```text
lob, hib, out 必须落在 cell face 上
```

即：

```text
i_lob = (lob-r_min)/dr  为整数
i_hib = (hib-r_min)/dr  为整数
j_out = (out-z_min)/dz  为整数
```

SPT-100-like 推荐网格：

```text
70 x 80
140 x 160
280 x 320
```

不要使用 `128 x 128` 这类不对齐网格。

## 4. EB2 与 geometry 策略

HallRZ 使用 AMReX EB2 构造两个 covered boxes，并已验证 AMReX EB2 对 grid-aligned EB 能给出有效 cut-cell 面数据：

```text
singleValued cell
volfrac ~= 1
bndryArea > 0
bndryNormal 与 n_fluid_to_covered 一致
```

EB Neumann 默认路径：

```text
EB2 singleValued cell
-> cell-centered g_EB
-> setEBInhomogNeumann
-> Stage 1 EB flux redistribution
-> nodal RHS
```

没有使用 analytic nodal RHS fallback。

## 5. analytic MG geometry

HallRZ coarse-level correction 使用 user-provided analytic nodal geometry on all aligned MG levels：

```text
hall_use_analytic_coarse_geom = 1
```

原因：Hall geometry 由 `lob/hib/out` 解析确定，每个 aligned MG level 都可以精确重建 nodal geometry。该策略修复了 generic coarse geometry 在 Hall grid-aligned case 中导致的 coarse correction mismatch。

对每个 MG level 检查：

```text
lob, hib, out 在该 coarse level 仍保持 grid-aligned
```

如果某候选 coarse level 不再 aligned，则停止继续 coarse。

HallRZ EB-FVM transfer 同时使用 coarse nodal volume 和 coarse dmask 判断 transfer
候选点：

```text
valid_H = (V_H > 0) && (dmask_H >= 0)
```

其中 `dmask_H=0` 是 active correction unknown，`dmask_H=1` 是 physical
Dirichlet homogeneous correction boundary，`dmask_H<0` 是 covered / inactive node。
covered coarse node 不是 correction unknown，不能作为 interpolation / restriction 的
transfer anchor；排除后对剩余 valid weights 重新归一化。

## 6. 边界条件

当前 HallRZ PIC smoke 默认：

```text
r = 0:      axis homogeneous Neumann, dphi/dr = 0
z = 0:      inlet Dirichlet, phi = 0 in PIC smoke
r = r_max:  Robin, a=1, b=1, f=0 in PIC smoke
z = z_max:  Robin, a=1, b=1, f=0 in PIC smoke
EB:         g_EB = 0 in first PIC-like source smoke
```

MMS / regression 中 EB 使用：

```text
g_EB = grad(phi_exact) dot n_EB
n_EB = n_fluid_to_covered
```

PIC-like source smoke 第一版先用 `g_EB=0`，后续如需 wall flux 可再加常数或分段常数 EB Neumann。

## 7. 已通过测试矩阵

### 7.1 Geometry-only

验证：

```text
sum V2D = exact fluid area
sum VRZ = exact RZ fluid volume
sum AEB2D = exact EB length
sum AEBRZ = exact int_Gamma r dS
EB2 normal dot expected = 1
physical boundary EB contamination = 0
multiValued = 0
```

### 7.2 Phase B: MMS without physical Robin

已通过：

```text
EB2 cut-cell g_EB
+ setEBInhomogNeumann
+ default EB redistribution
+ analytic MG geometry
```

结果特征：

```text
q_EB_diff^RZ ~ 1e-17
relL2_Vr 收敛
Final Iter <= 20
single-box / multi-box / MPI 一致
```

### 7.3 Phase C: physical Robin

已通过：

```text
C1: z-hi Robin only
C2: r-hi Robin only
C3: z-hi + r-hi Robin
```

C3 correctness 已通过，且 efficiency 满足当前 smoke 需求。

### 7.4 SPT-100-like MMS matrix

输入：

```text
Tests/LinearSolvers/NodeEB_HallRZ/inputs.hall_rz_spt100_mms
```

测试：

```text
mms_case = 0,1,2,3
grid = 70x80, 140x160, 280x320
```

MMS case：

```text
0: smooth polynomial-trigonometric baseline
1: exit-layer stress
2: plume localized source
3: EB-corner stress
```

通过标准已满足：

```text
q_EB_diff^RZ ~ 1e-15
relL2_Vr(phi) 稳定下降，约二阶
Final Iter <= 10
E_r/E_z 误差随网格下降
```

### 7.5 PIC-like static source smoke

输入：

```text
Tests/LinearSolvers/NodeEB_HallRZ/inputs.hall_rz_pic_source_smoke
```

已测试 source modes：

```text
0: channel Gaussian
1: exit-layer source
2: plume Gaussian
3: deterministic pseudo-noise source
```

通过结果：

```text
Final Iter = 11~12
q_EB_diff^RZ = 0
N_NaN = 0
N_Inf = 0
fixed-RHS repeat solve 无场漂移
```

### 7.6 tolerance-to-reference

reference：

```text
rel_tol = 1e-10
```

测试：

```text
rel_tol = 1e-6, 1e-7, 1e-8, 1e-9, 1e-10
source modes = 1, 3
```

关键结论：

```text
rel_tol = 1e-6 对当前静态源项不会明显污染电场
```

示例：

```text
mode 1, rel_tol=1e-6:
||delta E_r||/||E_r_ref|| ~= 3.79e-8
||delta E_z||/||E_z_ref|| ~= 2.03e-8

mode 3, rel_tol=1e-6:
||delta E_r||/||E_r_ref|| ~= 7.80e-7
||delta E_z||/||E_z_ref|| ~= 1.37e-7
```

### 7.7 slowly varying source repeat

已测试：

```text
source mode = 1, 3
rel_tol = 1e-8, 1e-6
repeat_count = 50
```

结果：

```text
mode 1, 1e-8: iter 5~10, q_EB_diff=0, NaN/Inf=0
mode 1, 1e-6: iter 4~8,  q_EB_diff=0, NaN/Inf=0
mode 3, 1e-8: iter 6~10, q_EB_diff=0, NaN/Inf=0
mode 3, 1e-6: iter 4~7,  q_EB_diff=0, NaN/Inf=0
```

场范围平滑变化，无非物理跳变。

### 7.8 nonzero inlet Dirichlet MG regression

输入：

```text
Tests/LinearSolvers/NodeEB_HallRZ/inputs.hall_rz_nonzero_inlet_dirichlet_mg
```

覆盖：

```text
rhs = 0
phi_inlet = 300
max_coarsening_level >= 1
g_EB = 0
```

该 regression 覆盖 nonzero z-lo physical Dirichlet 与 EB-FVM coarse transfer 的组合，
防止 covered coarse nodes 以 `e_H=0` 形式错误参与 coarse correction interpolation。

## 8. 推荐运行方式

### 8.1 Debug / regression 版本

```bash
cd Tests/LinearSolvers/NodeEB_HallRZ
make -j4
```

Geometry-only：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_geom do_solve=0 hall_print_geometry=0 hall_check_eb2=1
```

SPT MMS：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_spt100_mms hall_mms_case=1
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_spt100_mms hall_mms_case=3
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_nonzero_inlet_dirichlet_mg
```

PIC-like source smoke debug：

```bash
./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_pic_source_smoke \
  hall_source_mode=1 hall_vary_source=1 hall_repeat_solve=1 hall_repeat_count=50 rel_tol=1.e-8
```

### 8.2 Minimal PIC smoke 版本

```bash
cd Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke
make -j4
./main2d.gnu.TEST.MPI.ex inputs.hall_rz_pic_smoke_minimal
```

默认只输出一行 summary per step：

```text
pic_smoke_summary: step=..., iter=..., residual=..., q_EB_diff_RZ=..., phi_min=..., phi_max=..., E_max=..., nan_count=..., inf_count=..., rel_delta_phi=..., rel_delta_E=...
```

## 9. 推荐默认配置

### 9.1 Regression / MMS

```text
rel_tol = 1e-10
hall_use_analytic_coarse_geom = 1
eb_fvm_rz_metric_mode = 1
eb_fvm_rz_geom_weighted = 0
```

### 9.2 Conservative PIC first run

```text
rel_tol = 1e-8
hall_verbosity = 0
verbose = 0
bottom_verbose = 0
```

### 9.3 Faster PIC smoke candidate

```text
rel_tol = 1e-6
```

当前 tolerance-to-reference 与 slowly-varying repeat 都支持 `1e-6` 作为 PIC smoke 候选。

## 10. Minimal input 参数说明

文件：

```text
Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal
```

核心参数：

```text
n_cell_r, n_cell_z              grid size, must align lob/hib/out
hall_lob, hall_hib, hall_out    Hall geometry
hall_source_mode                0/1/2/3 source type
hall_vary_source                1 enables slowly varying source
hall_source_alpha               source modulation amplitude
hall_source_period              source modulation period in steps
hall_repeat_solve               1 enables repeated solves
hall_repeat_count               number of smoke steps
rel_tol                         MLMG relative tolerance
hall_verbosity                  0 summary-only
```

source mode：

```text
0 = channel Gaussian
1 = exit-layer source
2 = plume Gaussian
3 = deterministic pseudo-noise source
```

## 11. 当前 PIC coupling 前验收口径

进入真实 PIC coupling 前，建议至少满足：

```text
q_EB_diff_RZ = 0 or roundoff
N_NaN = 0
N_Inf = 0
Final Iter normally <= 20
phi_min / phi_max / E_max no nonphysical jumps
repeat solve no monotonic drift
slowly varying source rel_delta_phi/E smooth
```

对第一版 PIC smoke：

```text
start with rel_tol = 1e-8
if stable, test rel_tol = 1e-6
```

## 12. 当前不做的内容

当前 HallRZ 路径不包含：

- 粒子推进。
- 碰撞。
- 磁场耦合。
- 电离 / 真实电子输运模型。
- EB Robin。
- 3D。
- periodic。
- curved EB geometry。

这些属于后续阶段，不应混入当前 Poisson smoke baseline。
