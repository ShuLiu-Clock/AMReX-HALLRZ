# AMReX MLEBNodeFVLaplacian EB-FVM 重构计划与当前实现交接

## Resume rule

每次 Codex context compact / continuation / 新会话恢复本任务时，第一步必须读取本文件：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_REFACTOR_PLAN_CN.md
```

然后再读取数学 contract：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_EB_BC_UNIFIED_THEORY_CN.md
```

若继续当前 HallRZ/RZ harmonic Galerkin tail 性能与稳定性任务，还必须读取：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_HARMONIC_TAIL_CODE_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
```

若继续 HallRZ/RZ EB-FVM small-cell MG aggregation 任务，还必须读取：

```text
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_CODE_PLAN_CN.md
/home/shuliu/work/cuda_warpx_202604/AMReX/EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md
```

本文件是代码重构执行计划；数学 contract 以 `EB_FVM_EB_BC_UNIFIED_THEORY_CN.md` 为准。

本文件只负责 EB-FVM Robin/FVM 重构的工程 handoff。当前 harmonic tail / small-cell MG
方向有独立计划和进展文档，不应把旧 performance 日记作为当前事实依据。

本重构主题下的核心中文任务文档是：

```text
EB_FVM_REFACTOR_PLAN_CN.md              # 工程 handoff / 当前代码结构 / 测试状态
EB_FVM_EB_BC_UNIFIED_THEORY_CN.md       # 数学 contract
```

旧文档 `EB_FVM_CURRENT_USAGE_CN.md`、`EB_FVM_PORTING_GUIDE_CN.md`、`HALLRZ_CURRENT_USAGE_CN.md` 的有效信息已经合并到本文件；旧文档中关于 RZ experimental switches、HallRZ 三整数 MG stop、旧 Neumann-only 能力范围的描述不再作为当前事实依据。

## 当前 solver 功能状态（2026-06-05）

本节记录当前 AMReX `MLEBNodeFVLaplacian` EB-FVM solver 的实际功能、使用入口、生产限制和验收状态。后续接入 WarpX 或继续优化时，应先以本节为工程边界，再参考后续 phase 记录。

### 已实现功能

当前 solver 已实现：

- 2D Cartesian nodal EB-FVM。
- 2D RZ nodal EB-FVM，使用 strict planar RZ convention。
- EB Neumann / Dirichlet / Robin 统一 boundary-flux closure。
- Physical domain face Neumann / Dirichlet / Robin 保持原有路径，并能与 EB-FVM closure 同时使用。
- Finest-level user-provided nodal EB geometry。
- AMReX 内部自动生成 MG levels 的 nodal EB geometry。
- AMReX 内部自动生成 MG levels 的 EB BC data。
- EB-FVM record 同时服务 RHS 常数项、`Fapply()` operator 项和 `Fsmooth()` diagonal/off-diagonal 项。
- 2D EB flux record 使用 1 层 ghost，并在 build 后 `FillBoundary()`，避免 FAB 边界上的 EB record 在 apply/smooth 中漏项。
- RZ cut-EB MG admissibility stop：`eb_fvm_rz_cut_coarsen_stop_tau`，默认 `1e-3`。
- AMReX semicoarsening 支持 HallRZ SPT-like `70 x 80` 等不能一路 full coarsen 的网格。

当前统一 EB BC API：

```cpp
void setEBInhomogNeumann(int amrlev, MultiFab const& eb_gn_cc);
void setEBFVMDirichlet(int amrlev, MultiFab const& phi_eb_cc);
void setEBFVMRobin(int amrlev, MultiFab const& a_cc,
                   MultiFab const& b_cc, MultiFab const& f_cc);
void clearEBFVMBC(int amrlev);
bool hasEBFVMBC() const noexcept;
```

API 语义：

- `setEBInhomogNeumann` 是兼容入口，内部写为 `a=0,b=1,f=gn`。
- `setEBFVMDirichlet` 写为 `a=1,b=0,f=phi_eb`。
- `setEBFVMRobin` 直接使用用户给定 `a,b,f`，表示 `a*phi+b*dphi/dn=f`。
- legacy `setEBDirichlet(Real)` 仍属于 covered-node Dirichlet path，不是新 EB-FVM Dirichlet 主接口。
- `clearEBFVMBC` 会同时清除 unified EB BC data、legacy EB Neumann flag 和 EB flux records。

### 边界数据方向约定（必须保持明确）

当前 `MLEBNodeFVLaplacian` 同时接收两类边界数据，它们的导数方向不同：

1. **Physical domain face Neumann / Robin**：通过继承的
   `MLNodeLinOp::setLevelBC(amrlev, &neumann_bc, &robin_a, &robin_b, &robin_f)`
   传入。当前 nodal implementation 使用 **positive coordinate derivative**：

   ```text
   xlo/xhi: dphi/dx
   ylo/yhi: dphi/dy
   zlo/zhi: dphi/dz
   ```

   低边界也不取 outward-normal 负号。也就是说 physical face Robin 数据必须满足：

   ```text
   a*phi + b*dphi/dx_i = f
   ```

   其中 `d/dx_i` 永远是对应坐标正方向导数。若上游物理模型写成 outward-normal Robin
   `a_out*phi + b_out*dphi/dn_out = f_out`，则在低边界需要转换：

   ```text
   lo face: a = a_out, b = -b_out, f = f_out
   hi face: a = a_out, b =  b_out, f = f_out
   ```

   inhomogeneous Neumann `levelbcdata` 也是同一 positive-coordinate 口径。

2. **EB-FVM cut-cell Neumann / Dirichlet / Robin**：通过
   `setEBInhomogNeumann` / `setEBFVMDirichlet` / `setEBFVMRobin`
   传入。这里的 `n` 是 EB 法向：

   ```text
   n = fluid/computational region -> covered region
   ```

   EB-FVM Robin 数据必须满足：

   ```text
   a*phi + b*dphi/dn_EB = f
   ```

   `setEBInhomogNeumann` 的 `gn` 也是 `dphi/dn_EB`，不是 coordinate-face derivative，
   也不是 physical domain outward-normal face convention。

这两套方向约定不能互相替换。HallRZ 物理边界测试中 `rhi/zhi` 是 high face，
positive-coordinate derivative 与 outward-normal derivative 符号刚好一致；这不能推广到
`rlo/zlo` 低边界。EB cut-cell 测试始终使用 fluid-to-covered normal。

### 当前数据模型

EB boundary condition data：

```text
m_eb_bc_cc[amrlev][mglev]
  comp 0: a
  comp 1: b
  comp 2: f
```

2D EB flux record：

```text
m_eb_flux_records[amrlev][mglev]
  comp 0: tau_0
  comp 1: tau_1
  comp 2: tau_2
  comp 3: tau_3
  comp 4: MJ0 = M * sigma * f / (b + a*d)
  comp 5: MG  = M * sigma * a / (b + a*d)
  comp 6: active_count
```

其中：

```text
d = 0.5 / sqrt(nx^2/dx^2 + ny^2/dy^2)
sum(tau_i) = 1
```

装配符号固定为：

```text
rhs_i -= tau_i * MJ0
A_ij  -= tau_i * tau_j * MG
```

RZ 下 `M` 使用 EB segment measure 乘以 EB segment 的 `r` average；closure 本身不引入额外 `1/r`。

### RZ 使用约定

RZ production path 只有一种：

```text
strict planar RZ EB-FVM
```

输入 nodal EB geometry 必须是平面 `(r,z)` 几何量：

```text
comp 0: V_planar
comp 1: A_r-
comp 2: A_r+
comp 3: A_z-
comp 4: A_z+
comp 5: A_EB
```

AMReX solver 内部负责：

- RHS scaling 时用 `V_planar * r_node_control`。
- open-face operator 中对 radial/axial face measure 乘合适的 `r` measure。
- EB face measure 中乘 EB segment 的 `r` average。

禁止在 RZ production path 中使用：

- preweighted nodal geometry。
- `metric_mode=0` Cartesian-like RZ fallback。
- 用 `r` 或 RZ-weighted volume 计算 MG admissibility `theta`。
- 把 `r=0` axis 当作 EB Robin 边界。

兼容 setter 当前语义：

- `setEBFVMRZMetricMode(1)` 可用。
- `setEBFVMRZMetricMode(0)` 会 assert。
- `setEBFVMRZGeomWeighted(false)` 可用。
- `setEBFVMRZGeomWeighted(true)` 会 assert。
- `setEBFVMAllowRZ`、`setEBFVMForce`、`setEBFVMRZDiagnostics` 是 backward-compatible no-op。

### MG 和 coarsening 状态

当前 AMReX 负责在 `prepareForSolve()` 中补齐 MG 数据：

- `mglev=0` 的 nodal EB geometry 必须由用户提供。
- 若 `mglev>0` 的 nodal EB geometry 未由用户显式提供，则由 `coarsenEBNodalGeometry()` 生成。
- 若 finest level 有 EB BC data，则 coarse EB BC data 由 `coarsenEBBoundaryData()` 生成。
- coarse EB BC coarsening 使用 EB surface measure 权重；RZ 下使用 EB surface measure 乘 `r`。
- 若 coarse cut cell 没有有效 EB measure，则默认写入 inactive Neumann zero：`a=0,b=1,f=0`。

HallRZ 不再使用“三整数原则”作为 MG stop rule。当前 stop rule 是：

```text
theta = min_{active V>0} V_planar / V_regular_planar
accept level if theta >= eb_fvm_rz_cut_coarsen_stop_tau
default tau = 1e-3
warn threshold = 1e-2
```

`theta` 不使用 RZ-weighted volume，不使用 `r` metric，不替代 dmask-based transfer validity。

### 当前限制

当前 solver 明确不支持或未验证：

- 3D EB-FVM Dirichlet / Robin production path。
- 3D EB-FVM unified record operator。
- high-order WLS closure。
- Bochkov-Gibou nonsymmetric / superconvergent Robin scheme。
- periodic FV production path。
- cell-centered sigma `MultiFab` on EB-FVM path。
- AMR multi-level EB-FVM solve。
- AMReX 通用 nodal control-volume geometry generator。
- WarpX production HallRZ 接入；本轮只完成 AMReX solver 和 tests。

当前限制的处理原则：

- 不用 covered-side neighbor flux 近似 EB Dirichlet / Robin。
- 不为 3D 或 periodic FV 临时打开未验证分支。
- 不恢复 `robin_rhs_scale`、RZ `metric_mode=0`、RZ preweighted geometry 等旧实验开关。
- 性能优化必须保持 RHS/apply/smooth 三条路径的 record 符号一致。

### 当前验收状态

截至 2026-06-05，当前 AMReX patch 已通过以下核心验证：

- `git diff --check` 通过。
- `NodeEB_HallRZ` GPU build 通过。
- `NodeEB_Neumann_Mix` GPU build 通过。
- HallRZ EB Robin MMS GPU：5 MG levels，7 iter，`relLinf=0.0006900498515`。
- Neumann_Mix RZ Robin constant smoke GPU：
  Dirichlet apply residual `1.776356839e-15`，
  Robin apply residual `6.938893904e-18`，
  solve 9 iter，EB flux balance roundoff。
- CPU-only `NodeEB_HallRZ` / `NodeEB_Neumann_Mix` build 通过。
- CPU HallRZ EB Dirichlet MMS、EB Robin MMS 通过。
- CPU `np=2` HallRZ EB Robin MMS 通过。
- PIC-style smoke 默认 `rel_tol=1e-6`，50 repeat solves 无 NaN/Inf。
- SPT-like MMS 使用 semicoarsening 保持 5 MG levels，tight `rel_tol=1e-10` 通过。

尚未完成的验收：

- 全 AMReX ctest matrix。
- WarpX production HallRZ 接入后的真实 PIC 性能和稳定性测试。
- 3D / periodic FV / AMR multi-level 等 out-of-scope 功能验证。

## 当前代码结构和调用路径（后续 AI 必读）

本节是当前代码实现的工程地图。后续 AI 若要继续优化、接入 WarpX 或扩展功能，应先读本节，再读源码。

### 主要源码文件

核心 solver 文件：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
```

职责划分：

- `AMReX_MLEBNodeFVLaplacian.H`
  - 对外 API：EB Neumann / Dirichlet / Robin setters。
  - EB-FVM cached data members：`m_eb_bc_cc`、`m_eb_flux_records`、`m_eb_node_geom`。
  - compatibility setter 声明：RZ metric / weighted geometry / diagnostics no-op or assert。
- `AMReX_MLEBNodeFVLaplacian.cpp`
  - API setter implementation。
  - EB BC data allocation / clear。
  - nodal EB geometry cache。
  - MG-level nodal geometry coarsening。
  - MG-level EB BC coarsening。
  - EB flux record build。
  - `prepareForSolve()` 数据准备。
  - `applyInhomogNeumannTerm()` RHS 常数项。
  - `scaleRHS()` volume / RZ-volume scaling。
  - `Fapply()` 和 `Fsmooth()` kernel dispatch。
- `AMReX_MLEBNodeFVLap_2D_K.H`
  - 2D EB-FVM transfer helpers。
  - EB segment interpolation weights `tau`。
  - EB normal distance `d`。
  - EB flux record builder。
  - EB record RHS / apply / GSRB low-level kernels。
  - legacy EB Neumann injection fallback。
- `AMReX_MLEBNodeFVLap_K.H`
  - 2D Cartesian EB-FVM apply / smooth kernels。
  - 2D RZ EB-FVM apply / smooth kernels。
  - physical Robin face operator terms。
  - EB flux record operator terms。

测试文件：

```text
Tests/LinearSolvers/NodeEB_Neumann_Mix/MyTest.H
Tests/LinearSolvers/NodeEB_Neumann_Mix/MyTest.cpp
Tests/LinearSolvers/NodeEB_Neumann_Mix/inputs.*

Tests/LinearSolvers/NodeEB_HallRZ/MyTest.H
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.cpp
Tests/LinearSolvers/NodeEB_HallRZ/inputs.*

Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke/*
```

### Driver 侧调用顺序

典型 test / future WarpX driver 调用顺序：

```cpp
MLEBNodeFVLaplacian linop(geom, grids, dmap, info, eb_factories);

linop.setDomainBC(lobc, hibc);
linop.setSigma({sigma_r, sigma_z});
linop.setRZ(true or false);
linop.setLevelBC(amrlev, &neumann_bc, &robin_a, &robin_b, &robin_f);

// Exactly one EB-FVM BC family for the AMR level:
linop.setEBInhomogNeumann(amrlev, eb_gn_cc);
// or
linop.setEBFVMDirichlet(amrlev, eb_phi_cc);
// or
linop.setEBFVMRobin(amrlev, eb_a_cc, eb_b_cc, eb_f_cc);

linop.setEBNodalGeometry(amrlev, 0, eb_node_geom_finest);

MLMG mlmg(linop);
mlmg.solve({&phi}, {&rhs}, rel_tol, abs_tol);
```

HallRZ test driver 还可以显式提供 aligned coarse geometry：

```cpp
setAnalyticCoarseGeometry(linop);
```

但当前 production 设计不要求 WarpX 提供所有 MG levels。WarpX 后续默认应只提供 finest-level EB BC 和 finest-level nodal geometry，由 AMReX 生成 MG-level data。

### `prepareForSolve()` 内部路径

`MLMG::solve()` 会触发 `MLEBNodeFVLaplacian::prepareForSolve()`。当前 EB-FVM 路径做以下工作：

1. 调用基类 `MLNodeLinOp::prepareForSolve()`。
2. 更新 constant sigma。
3. 对每个 AMR level：
   - 检查 EB factory。
   - 检查 finest `mglev=0` 已提供 nodal EB geometry。
   - 若 coarse nodal EB geometry 缺失，则调用 `coarsenEBNodalGeometry()`。
   - 若 finest EB BC data 存在，则调用 `coarsenEBBoundaryData()` 生成 coarse EB BC。
   - 对每个有 geometry 和 EB BC 的 MG level 调用 `buildEBFVMFluxRecords()`。
4. 2D / RZ 下计算 cut-cell admissibility：
   - RZ 默认 `eb_fvm_rz_cut_coarsen_stop_tau=1e-3`。
   - `theta=min(V_planar/V_regular_planar)`。
   - 若 candidate level 的 `theta < tau`，调用 `resizeMultiGrid(new_size)` 截断 MG hierarchy。

当前 `useEBFVM(amrlev,mglev)` 只依赖：

```text
EB factory exists
nodal EB geometry exists
amrlev / mglev valid
```

它不再依赖 force / experimental / RZ allow switches。

### EB flux record build 路径

`buildEBFVMFluxRecords()` 只在 2D 构建真实 record。核心输入：

```text
EB2 bndryArea
EB2 bndryCent
EB2 bndryNormal
MultiEBCellFlagFab
dirichlet_mask
nodal EB geometry
cell-centered EB BC data a,b,f
```

build rule：

```text
for each valid cut cell:
  compute EB segment measure M
  if RZ: M <- M * r_segment_average
  choose valid corner nodes by dmask and nodal geometry V
  compute tau[4] with constrained / masked corner interpolation
  d = 0.5 / sqrt(nx^2/dx^2 + ny^2/dy^2)
  MJ0 = M * sigma * f / (b + a*d)
  MG  = M * sigma * a / (b + a*d)
```

record lifecycle：

```text
defineEBFVMFluxRecords(): ngrow=1 in 2D
build only on valid cell box intersected with Domain
records.FillBoundary(periodicity)
clear records when EB BC / nodal geometry / length mode / flux scale / redistribution mode changes
```

`ngrow=1` 是 production fix：RHS 可以通过 ghost RHS + `SumBoundary()` 收集跨 FAB owner node contribution；apply/smooth 也必须能读取相邻 FAB 的 EB record。

### RHS 路径

RHS 常数项入口：

```text
MLEBNodeFVLaplacian::applyInhomogNeumannTerm(amrlev, rhs)
```

当前顺序包括：

- physical inhomogeneous Neumann RHS。
- physical Robin constant RHS。
- EB-FVM record RHS。
- legacy EB inhomogeneous Neumann fallback only when no unified records exist。

EB-FVM record RHS：

```text
for each EB record q:
  rhs_i += -(MJ0 * tau_i) / node_measure_i
```

随后 EB-FVM `scaleRHS()` 会把 nodal rhs 乘回控制体 measure：

```text
Cartesian: rhs_i *= V_planar
RZ:        rhs_i *= V_planar * r_node_control
```

因此 RZ EB-FVM apply/smooth 使用 integrated-operator 口径。RHS 和 operator 的 measure 口径必须保持一致。

### Operator 路径

`Fapply()` 在 EB-FVM 路径中按以下物理项组合：

```text
open aperture neighbor flux
physical domain Robin operator terms
EB boundary closure operator terms
RZ alpha reaction, if enabled
```

EB record operator contribution：

```text
out_i += -MG * tau_i * sum_j(tau_j * phi_j)
```

非 RZ divided-by-volume path 会再除以 node measure；RZ strict path保持 integrated-operator 口径。

### Smoother 路径

`Fsmooth()` 必须与 `Fapply()` 符号一致。EB record 对 GSRB 的贡献是：

```text
row_i = -MG * tau_i
gamma_i += row_i * tau_i
rho_i   += row_i * tau_j * phi_j, j != i
```

若修改 EB closure、`tau`、`MJ0/MG` 或 RZ measure，必须同时检查：

```text
RHS record injection
Fapply record operator
Fsmooth record gamma/rho
constant Dirichlet / Robin apply smoke
```

### MG transfer 和 semicoarsening 路径

EB-FVM interpolation / restriction 不允许使用 covered coarse nodes 作为 transfer anchor。当前 coarse-node validity：

```text
valid_H = (V_H > 0) && (dmask_H >= 0)
```

含义：

```text
dmask_H = 0   active correction unknown
dmask_H = 1   homogeneous physical Dirichlet correction boundary
dmask_H < 0   covered / inactive node
```

HallRZ SPT-like `70 x 80` 依赖 AMReX semicoarsening：

```text
do_semicoarsening = 1
max_semicoarsening_level = max_coarsening_level
semicoarsening_direction = -1
```

`semicoarsening_direction=-1` 是 driver input 语义；kernel 层必须使用实际 `mg_coarsen_ratio_vec` 推导出来的 semi direction，不能把 `-1` 直接传入 semi kernels。

### 后续开发边界

后续 AI 可以做：

- WarpX HallRZ production driver 接入。
- EB-FVM performance profiling。
- 减少 repeated record build 或优化 record memory access。
- 增加更多 MMS / convergence tests。
- 在数学 contract 不变的前提下优化 coarse geometry / coarse BC generation。

后续 AI 不应直接做：

- 恢复 `metric_mode=0` 或 preweighted RZ geometry。
- 用 HallRZ 三整数对齐恢复成 MG stop rule。
- 把 EB Dirichlet / Robin 当作 covered-side neighbor flux。
- 在未建立测试前打开 3D EB-FVM Robin production path。
- 在未解决 quotient/nullspace 语义前恢复 periodic FV production path。

## 0. 目标和边界

总目标是重构 `MLEBNodeFVLaplacian` 的 nodal EB-FVM 路径，使 EB Neumann / Dirichlet / Robin 全部通过同一个 EB boundary flux closure 进入有限体积方程，而不是继续在 RHS、apply、smooth、MG transfer 中打补丁。

核心数学形式：

```text
J_Gamma = sigma_Gamma * (f_Gamma - a_Gamma * phi_I) / (b_Gamma + a_Gamma * d_Gamma)
phi_I   = sum_j tau_Gamma_j * phi_j
```

当前 AMReX operator 口径是：

```text
div(sigma grad phi) = rhs
```

因此 EB contribution 的装配符号是：

```text
rhs_i  -= M_q * tau_i * sigma_q * f_q / (b_q + a_q*d_q)
A_ij   -= M_q * tau_i * tau_j * sigma_q * a_q / (b_q + a_q*d_q)
```

V1 范围：

- 只做 2D / RZ nodal EB-FVM。
- 不做 3D EB-FVM Robin。
- 不做 high-order WLS / nonsymmetric closure。
- 不做 periodic FV production path。
- 不做 AMReX 通用 nodal control-volume geometry generator。
- WarpX 只提供 finest-level EB BC 和 finest-level nodal geometry；AMReX 负责 MG 层数据生成。

RZ 约定：

- 重构后核心路径只保留 strict planar RZ。
- 输入 nodal geometry 是平面 `(r,z)` 几何量：`V, A_r-, A_r+, A_z-, A_z+, A_EB`。
- AMReX 内部在 volume、open face、EB face measure 上乘 `r`。
- Robin / Dirichlet / Neumann closure 本身不放 `1/r`。
- `r=0` axis 是 regularity boundary，不是 EB Robin。

`d_Gamma` 固定为：

```text
d_Gamma = 0.5 * h_n
h_n = 1 / sqrt(sum_l n_l^2 / dx_l^2)
```

禁止使用：

```text
d_Gamma = cut_fraction * h
d_Gamma = distance_to_nearest_active_node
d_Gamma = distance_to_EB_centroid_owner_node
d_Gamma = r-weighted distance in RZ
```

`d_Gamma` 不作为 production runtime switch 暴露。

## 1. 目标文件

主要修改文件：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
```

测试和输入文件：

```text
Tests/LinearSolvers/NodeEB_Neumann_Mix/MyTest.H
Tests/LinearSolvers/NodeEB_Neumann_Mix/MyTest.cpp
Tests/LinearSolvers/NodeEB_Neumann_Mix/inputs.*
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.H
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.cpp
Tests/LinearSolvers/NodeEB_HallRZ/inputs.*
Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke/*
```

后续 WarpX 接入时才修改：

```text
/home/shuliu/work/cuda_warpx_202604/WarpX/Source/FieldSolver/ElectrostaticSolvers/HallRZPoissonSolver.cpp
/home/shuliu/work/cuda_warpx_202604/WarpX/Source/FieldSolver/ElectrostaticSolvers/HallRZPoissonSolver.H
```

本轮 AMReX solver 重构期间默认不改 WarpX production driver，除非 AMReX tests 已经稳定通过。

## 2. 分阶段执行计划

### Phase 0: Baseline and guard

目的：

- 固定当前 dirty tree 状态。
- 确认现有 AMReX EB-FVM tests 的编译/运行基线。
- 不覆盖用户已有修改。

操作：

- 记录 `git status --short`。
- 检查已有 modified 文件，确认哪些是既有改动。
- 不做 destructive git 操作。

预期当前 modified 文件包括：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
```

测试：

```bash
source /home/shuliu/work/gpu_warpx2026/bin/activate
cd /home/shuliu/work/cuda_warpx_202604/AMReX/Tests/LinearSolvers/NodeEB_Neumann_Mix
make -j DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
```

```bash
source /home/shuliu/work/gpu_warpx2026/bin/activate
cd /home/shuliu/work/cuda_warpx_202604/AMReX/Tests/LinearSolvers/NodeEB_HallRZ
make -j DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
```

验收：

- 两个 test target 至少能编译。
- 如果 baseline 已失败，必须先记录失败点，不能把失败归因到重构。

### Phase 1: EB BC API and internal data model

目的：

- 对外保留直观 API。
- 对内统一成 `a,b,f`，后续所有 EB D/N/R 走同一 closure。

新增或调整 API：

```cpp
void setEBInhomogNeumann(int amrlev, MultiFab const& eb_gn_cc);
void setEBFVMRobin(int amrlev, MultiFab const& a_cc,
                   MultiFab const& b_cc, MultiFab const& f_cc);
void setEBFVMDirichlet(int amrlev, MultiFab const& phi_eb_cc);
void clearEBFVMBC(int amrlev);
bool hasEBFVMBC() const noexcept;
```

内部语义：

- `setEBInhomogNeumann` 保留兼容，内部写成 `a=0,b=1,f=gn`。
- `setEBFVMRobin` 写入用户给定 `a,b,f`。
- `setEBFVMDirichlet` 写成 `a=1,b=0,f=phi_eb`。
- legacy `setEBDirichlet(Real/F)` 不作为新 EB-FVM Dirichlet 主接口，避免和 covered-node legacy EB path 混淆。

新增成员建议：

```cpp
Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_bc_cc;      // comps: a,b,f
Vector<Vector<int>> m_eb_bc_user_provided;
Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_flux_record; // closure records
```

`m_eb_bc_cc[amrlev][0]` 是 finest-level authoritative data。MG levels 由 AMReX 自动生成。

测试：

- 不改现有 test 调用时，`setEBInhomogNeumann` 仍能正常编译。
- 新增最小 unit-style driver path：用 `setEBFVMRobin` / `setEBFVMDirichlet` 构造 linop，不要求 solve。

验收：

- 编译通过。
- 现有 EB Neumann 调用路径没有行为变化。

### Phase 2: MG geometry and BC generation

目的：

- WarpX/test 只传 finest-level geometry 和 BC。
- AMReX 在 `prepareForSolve()` 内生成 MG operator 所需数据。

Nodal geometry：

- 继续使用现有 `setEBNodalGeometry(amrlev,0,...)` 作为 finest-level输入。
- 如果 `mglev>0` 未由用户显式提供，则 `coarsenEBNodalGeometry(amrlev,mglev-1,mglev)` 自动生成。
- `coarsenEBNodalGeometry` 从 debug/fallback 角色升级为正式默认路径。

EB BC coarse data：

- 新增 `coarsenEBBoundaryData(amrlev,fmglev,cmglev)`。
- 输入 fine `a,b,f`，输出 coarse `a,b,f`。
- 建议权重用 EB surface measure：

```text
a_c = sum_q M_q a_q / sum_q M_q
b_c = sum_q M_q b_q / sum_q M_q
f_c = sum_q M_q f_q / sum_q M_q
```

- 若 coarse cut cell 无有效 EB measure，则写 `a=0,b=1,f=0` 或 inactive 标记，具体以 record builder 的 active check 为准。

注意：

- Coarse operator 可以低阶，但不能把 EB boundary flux 错当成 covered-side neighbor flux。
- HallRZ 后续可用 AMReX auto MG 作为默认；如果 iteration count 明显退化，优先修 AMReX coarsening，不回退到 WarpX 提供 MG 数据。

测试：

- `NodeEB_Neumann_Mix` 只传 finest geometry/BC，检查 AMReX 自动生成 MG 数据。
- `NodeEB_HallRZ` 对比 analytic coarse geometry 与 AMReX auto MG geometry 的 residual 和 iteration count。

验收：

- Fine-level EB Neumann flux balance 不变。
- Coarse-level solve 不出现 NaN/Inf 或 bad gamma。
- HallRZ auto MG 若慢，需要记录 iteration count 和 coarse geometry diagnostics。

### Phase 3: Unified EB boundary flux record builder

目的：

- 把 EB boundary closure 从 RHS-only injection 升级为统一 record。
- 每个 record 同时服务 RHS 常数项和 operator rank-one 项。

Record 来源：

- EB2 cut-cell data:

```text
bndryArea
bndryCent
bndryNormal
MultiEBCellFlagFab
```

- EB BC data:

```text
a,b,f
```

- Nodal data:

```text
dirichlet_mask
levelset
nodal EB geometry V/A/Aeb
```

2D record 最小内容：

```text
node_i[4], node_j[4]
tau[4]
MJ0 = M * sigma * f / (b + a*d)
MG  = M * sigma * a / (b + a*d)
active_count
```

其中：

```text
M_Cartesian = EB segment length
M_RZ        = EB segment length * r_q
```

`tau` 要满足：

```text
sum tau_i = 1
```

优先使用现有 constrained / masked corner interpolation helper，并重构命名为 EB closure 通用 helper。`W=tau`，保证 symmetric Stage-2A closure。

Neumann 退化：

```text
a=0,b=1,f=g
MJ0 = M * sigma * g
MG  = 0
```

在当前 `div` 口径下 RHS 注入为：

```text
rhs_i -= tau_i * MJ0
```

测试：

- 新增 diagnostic-only check：`a=0,b=1` 时新 record RHS 与旧 EB Neumann injection 对账一致。
- Cartesian 和 RZ 各跑一次。

验收：

- Neumann `MG=0`。
- `sum_i Delta rhs_i = -int sigma*g*dS`。
- RZ 下 `sum_i Delta rhs_i = -int sigma*g*r*dS`。

### Phase 4: RHS, Fapply and Fsmooth refactor

目的：

- 把 solver kernel 结构变清楚：

```text
open aperture neighbor flux
physical domain BC terms
EB boundary closure terms
RZ alpha reaction
```

RHS：

- `applyInhomogNeumannTerm()` 中 EB 部分改成统一 `applyEBBoundaryFluxRHS()`。
- Domain inhomogeneous Neumann / domain Robin RHS 可以暂时保留原路径，但要和 EB boundary flux 分开命名。

Fapply：

- open aperture neighbor flux 保留。
- EB boundary operator 通过 records 加入：

```text
out_i += -tau_i * MG * sum_j tau_j * x_j
```

注意这里 `out` 是 integrated operator 还是 divided-by-volume operator，要与当前 strict RZ EB-FVM path 保持一致。当前 strict RZ path 内部是 integrated operator，RHS 已被 `scaleRHS` 乘以 volume measure。

Fsmooth：

- diagonal：

```text
gamma_i += -MG * tau_i * tau_i
```

- off-diagonal：

```text
rho_i += -MG * tau_i * tau_j * x_j, j != i
```

符号必须和 Fapply 完全一致。

测试：

- EB Dirichlet 常数解：`a=1,b=0,f=C`。
- EB Robin 常数解：`f=a*C`。
- 法向线性解：检查 normal conductance closure 的一阶一致性。

验收：

- 常数解 EB flux 为零。
- Robin RHS 和 operator 符号抵消。
- `A(phi_exact)-rhs` diagnostic 在 EB 附近不出现系统性符号错误。

### Phase 5: RZ and switch cleanup

目的：

- 删除或隔离旧实验开关，让核心路径清晰。

保留生产路径：

```text
strict planar RZ EB-FVM
```

处理旧接口：

- `setEBFVMRZMetricMode(1)` 保留兼容。
- `setEBFVMRZMetricMode(0)` 不作为生产路径；可 assert、ignore 或只保留 debug fallback。
- `setEBFVMRZGeomWeighted(false)` 是唯一生产语义。
- `setEBFVMRZGeomWeighted(true)` 不作为生产路径；可 assert、warning 或 deprecated no-op。
- `setEBFVMAllowRZ` 保持 no-op 或移除影响。

清理对象：

- 多余 runtime `ParmParse` diagnostic branches。
- periodic apply/smooth production 入口。
- force/experimental flags 对核心 useEBFVM 判定的干扰。

测试：

- 推荐输入不再需要旧开关仍能跑。
- 旧 tests 设置 `metric_mode=1` 和 `rz_geom_weighted=0` 仍兼容。

验收：

- RZ EB-FVM apply/smooth 核心不再有 mode0/weighted 双主线。
- RZ measure 只在 volume/open-face/EB-face measure 中出现。

2026-06-05 Phase 5 清理记录：

- `setEBInhomogNeumannDiagnostics(bool)` 保留 public 兼容接口，但不再保存未使用的 solver runtime state；EB flux balance diagnostic 由 test driver 显式控制。
- 删除隐藏 runtime `robin_rhs_scale` ParmParse 开关；physical Robin RHS 使用原默认语义 `f/b`，不再保留额外全局缩放入口。
- 确认 `setEBFVMRZMetricMode(0)` 和 `setEBFVMRZGeomWeighted(true)` 仍会 assert，生产路径只接受 strict metric mode 和 planar geometry。
- 编译通过：
  `NodeEB_HallRZ make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE`，
  `NodeEB_Neumann_Mix make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE`。
- 数值回归通过：
  `NodeEB_HallRZ/inputs.hall_rz_robin_both` 保持 5 层、8 iter；
  `NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_robin` flux balance 为 roundoff、5 层、9 iter；
  `NodeEB_HallRZ/inputs.hall_rz_spt100_mms` 保持 5 层、12 iter。

### Phase 6: Regression matrix

`NodeEB_Neumann_Mix`：

```text
Cartesian EB Neumann regression
Cartesian EB Dirichlet constant
Cartesian EB Robin constant
Cartesian slanted EB cut
Cartesian coordinate-parallel EB cut-through
RZ no-axis EB Robin
RZ axis EB Neumann regression
```

`NodeEB_HallRZ`：

```text
current MMS
physical Robin existing cases
new EB Robin MMS
near-axis case
finest-only geometry/BC with AMReX MG generation
```

`NodeEB_HallRZ_PICSmoke`：

```text
minimal static source smoke
PIC-like source smoke
repeat solve stability
```

验收指标：

```text
no NaN/Inf
no MPI hang
final residual within existing tolerance
q_EB_diff_RZ small for Neumann regression
constant EB Dirichlet/Robin residual near roundoff
iteration count recorded before/after
```

若 iteration count 大幅上升：

- 先检查 `d_Gamma`、coarse geometry、coarse BC、record active stencil。
- 不直接放宽 tolerance。
- 不回退到 covered-side neighbor flux。

2026-06-05 tolerance pressure / PIC smoke 记录：

- 正常 PIC-like smoke 使用 production-style 容差 `rel_tol=1e-6`；tight tolerance 只通过命令行覆盖用于压力测试，不写入正常 PIC 输入。
- 已将以下正常 PIC-like 输入默认改为 `rel_tol=1e-6`：
  `NodeEB_HallRZ/inputs.hall_rz_pic_source_smoke`，
  `NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal`。
- deterministic pressure sweep 使用 `rel_tol = 1e-6, 1e-8, 1e-10, 1e-12`，`max_iter=1000`，单进程 GPU 串行运行。
- `NodeEB_HallRZ/inputs.hall_rz_mms`：
  iter = `4,5,7,8`，wall 约 `0.78,0.73,0.73,0.74 s`；
  `relLinf` 从 `7.7435e-4` 到 `7.7453e-4`，`1e-10` 后基本到离散误差平台。
- `NodeEB_HallRZ/inputs.hall_rz_robin_both`：
  iter = `4,6,7,9`，wall 约 `0.73,0.74,0.75,0.75 s`；
  `relLinf` 从 `7.7401e-4` 到 `7.7423e-4`，`1e-8` 后误差变化很小。
- `NodeEB_HallRZ/inputs.hall_rz_spt100_mms`：
  iter = `7,9,12,14`，wall 约 `0.86,0.89,0.96,1.00 s`；
  `old_mg_levels=5,new_mg_levels=5`，`relLinf` 从 `6.7002e-4` 到 `6.7028e-4`。
- `NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_robin`：
  iter = `4,6,8,9`，wall 约 `0.73,0.73,0.75,0.74 s`；
  EB flux balance 保持 roundoff，`relLinf` 从 `5.8386e-4` 到 `5.7834e-4`。
- 当前结论：
  `rel_tol=1e-10` 是有用的 tight pressure target；`1e-12` 继续增加迭代，但解误差基本不再改善。
  正常 PIC-like smoke 保持 `1e-6` 更合适。
- 正常 PIC-like 回归：
  `NodeEB_HallRZ/inputs.hall_rz_pic_source_smoke` 使用默认 `1e-6`，6 层，8 iter，`nan_count=0,inf_count=0`。
  `NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal` 使用默认 `1e-6`，6 层，50 step 全部 `nan_count=0,inf_count=0`；step 0 为 10 iter，后续通常 5-6 iter，重复 RHS 步为 0 iter。

### Phase 6A: RZ cut-EB MG admissibility threshold

目的：

- HallRZ 不再使用 lob / hib / out 在 coarse level 上同时对齐的“三整数原则”作为 MG stop rule。
- `eb_fvm_rz_cut_coarsen_stop_tau` 只表示 coarse-level admissibility threshold。
- 允许 AMReX 自动生成非 aligned coarse EB-FVM geometry / BC，避免 MG 层数过少导致求解效率下降。

定义：

```text
theta(mglev) = min_{active V>0} V_planar / V_regular_planar
```

其中：

- `V_planar` 是 nodal geometry comp 0 的平面 `(r,z)` 控制体面积。
- `V_regular_planar` 是同一 node 在当前 MG level 上的完整平面 regular dual volume。
- boundary node 使用 half-cell regular dual length。
- 不使用 RZ-weighted volume。
- 不使用 `r` metric。

Stage-2A 默认：

```text
eb_fvm_rz_cut_coarsen_stop_tau = 1e-3
warn threshold = 1e-2
```

规则：

- 对每个 candidate MG level 计算 `theta`。
- 如果 `theta >= tau`，接受该 MG level。
- 如果 `theta < tau`，停止继续 coarsen；这是 hard stop for MG coarsening，不是 `Abort()`。
- `theta < 1e-2` 的 active nodes 只作为诊断计数 / warning。
- 不允许用 `tau` 替代 dmask-based transfer validity。
- 不允许用 HallRZ analytic alignment 替代 `theta` stop rule。

实现要求：

- AMReX `MLEBNodeFVLaplacian::prepareForSolve()` 负责计算 `theta`、诊断计数和 `resizeMultiGrid()`。
- HallRZ test driver 不再用 `hallAlignedMaxCoarseningLevel()` 截断 `LPInfo::max_coarsening_level`。
- 若 `hall_use_analytic_coarse_geom=1`，只对仍然 aligned 的 coarse levels 显式提供 analytic geometry；之后的 coarse levels 交给 AMReX 自动 coarsen。
- 推荐输入不再显式写旧的 `eb_fvm_rz_cut_coarsen_stop_tau = 0.5`，使用 AMReX RZ 默认值 `1e-3`。

SPT-100-like 补充：

- `hall_rz_spt100_mms` 的 `70 x 80` 网格即使去掉三整数 stop，也会在 full coarsening 后遇到 `70 -> 35`，从而无法继续 `(2,2)` 粗化。
- 因此该类 case 需要使用 AMReX `LPInfo::setSemicoarsening(true)`，让 MG 在一个方向不能继续整除时仍沿另一个方向粗化。
- 默认建议：

```text
do_semicoarsening = 1
max_semicoarsening_level = max_coarsening_level
semicoarsening_direction = -1
```

其中 `semicoarsening_direction = -1` 表示 AMReX 自动选择不能继续 full coarsening 的方向设为 ratio 1。

- 这不是新的 HallRZ stop rule，也不替代 `theta` admissibility check。
- 对 `32 x 32` 等已经 full-coarsenable 的回归 case，默认保持 `do_semicoarsening = 0`，避免不必要地改变基线。
- 若 SPT-like case 仍只保留 2-3 层，应优先检查 `LPInfo` semicoarsening、agglomeration/coarsening ratio、`mg_coarsen_ratio_vec` 和 EB-FVM coarse geometry 是否支持 anisotropic ratio。

实现备注：

- `MLEBNodeFVLaplacian` 在 `LPInfo::do_semicoarsening=1` 时不使用 `EBFArrayBoxFactory::maxCoarseningLevel()` 预截断 `LPInfo::max_coarsening_level`。
- 原因是 EB2 的 `maxCoarseningLevel()` 只表达 isotropic 2x coarsening，不能表达 `70x80 -> 35x40 -> 35x20 -> ...` 这类 semicoarsening hierarchy。
- HallRZ 测试驱动在 `do_semicoarsening=1` 时用 `EB2::Build(gshop, Vector<Geometry>)` 显式提供与候选 MG hierarchy 一致的 anisotropic geometries，使 coarse EB factory 能找到对应 EB2 level。
- FVM restriction / interpolation 的 semi direction 必须从实际 `mg_coarsen_ratio_vec` 推导；当 `semicoarsening_direction=-1` 自动模式时，不能把 `-1` 直接传给 semi kernels。
- 当前 `hall_rz_spt100_mms` 结果：`old_mg_levels=5, new_mg_levels=5`，`min_Vratio=0.125`，`warn_count=0`，MLMG 12 iter 收敛。

测试：

```text
tau sweep: 0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 5e-1
```

快速 sweep cases：

```text
NodeEB_HallRZ: inputs.hall_rz_mms, inputs.hall_rz_robin_both, inputs.hall_rz_spt100_mms
NodeEB_Neumann_Mix: inputs.rz_axis_cut_g1, inputs.rz_noaxis_cut_g1, inputs.rz_noaxis_cut_robin
```

finalist stability cases：

```text
tau = 1e-4, 1e-3, 1e-2
NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal
```

每个 case 记录：

```text
old/new MG levels
min theta
count(theta < 1e-2)
MLMG iteration count
solve time
final residual
relLinf / relL2_Vr
q_EB_diff
NaN/Inf count
```

验收：

- 无 NaN/Inf。
- 无 MPI hang。
- final residual 满足原输入 tolerance。
- 误差不比 `tau=0` 或当前通过基线恶化超过 10%。
- Robin / Neumann flux balance 不退化。
- 默认保留 `tau=1e-3`；只有某个 tau 在所有 cases 通过且 median solve time 比 `1e-3` 快至少 20%、误差不退化，才建议替换默认。

2026-06-05 quick sweep 记录：

- sweep 参数：`tau = 0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 5e-1`。
- sweep cases：
  `NodeEB_HallRZ/inputs.hall_rz_mms`、
  `NodeEB_HallRZ/inputs.hall_rz_robin_both`、
  `NodeEB_HallRZ/inputs.hall_rz_spt100_mms`、
  `NodeEB_Neumann_Mix/inputs.rz_axis_cut_g1`、
  `NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_g1`、
  `NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_robin`。
- 所有 quick sweep run 均 `exit_status=0`，无 NaN/Inf，Neumann/Robin flux balance 未退化。
- `tau=1e-3` 结果：所有 quick sweep cases 保留原 MG 层数；`hall_rz_spt100_mms` 保持 `old_mg_levels=5, new_mg_levels=5`，`min_Vratio=0.125`，MLMG 12 iter。
- `hall_rz_mms` / `hall_rz_robin_both`：candidate coarse levels 的 `min_Vratio=0.5`，`tau<=5e-1` 均不触发截断，MLMG 分别保持 7 / 8 iter。
- `rz_axis_cut_g1`：最小 `min_Vratio=0.03875`，`tau=1e-3` 和 `1e-2` 保持 5 层；`tau=1e-1` 截到 2 层，`tau=5e-1` 截到 1 层。
- `rz_noaxis_cut_g1`：最小 `min_Vratio=0.00609375`，并有 `warn_count_Vratio_lt_1e-2=5`；`tau=1e-3` 保持 5 层，`tau=1e-2` 截到 4 层，`tau=3e-2` 截到 3 层，`tau=1e-1` 截到 2 层，`tau=5e-1` 截到 1 层。
- `rz_noaxis_cut_robin`：最小 `min_Vratio=0.03875`，`tau=1e-3` 到 `3e-2` 保持 5 层；`tau=1e-1` 截到 2 层，`tau=5e-1` 截到 1 层。
- finalist PIC smoke：`tau=1e-4,1e-3,1e-2` 跑
  `NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal`；
  三者均 `old_mg_levels=6, new_mg_levels=6`，`min_Vratio>=0.125`，50 repeat solves 全部 `nan_count=0, inf_count=0`，step 0 为 12 iter，后续通常 8-9 iter，重复 RHS 步为 0 iter。
- 当前结论：继续保留 Stage-2A 默认 `eb_fvm_rz_cut_coarsen_stop_tau=1e-3`。`tau=1e-2` 对 tested cases 数值也稳定，但已经会在 `rz_noaxis_cut_g1` 截断最粗层，不适合作为更激进默认；`tau>=1e-1` 会明显减少 MG 层数，只适合作诊断。

## 3. 分层职责

AMReX `MLEBNodeFVLaplacian` 负责：

- EB-FVM operator assembly。
- EB boundary flux closure。
- MG-level nodal geometry coarsening。
- MG-level EB BC coarsening。
- RHS constant injection。
- smoother/apply operator consistency。

WarpX HallRZ driver 负责：

- finest-level physical problem setup。
- finest-level nodal geometry input。
- finest-level EB BC input。
- rho to rhs conversion。
- post-solve staggered E writeback。

AMReX 不应硬编码 HallRZ 专有概念：

```text
lob
hib
out
channel
plume
ceramic wall
SPT-100
```

这些只能留在 WarpX driver 或 test helper 中。

## 4. 风险点和处理规则

### Risk 1: EB Robin operator sign

风险：

- 当前 operator 是 `div` 口径，不是 SPD `-div` 口径。
- EB operator 项符号容易反。

规则：

- 先定义物理 flux `J`。
- 再按当前 operator 符号移动已知项和未知项。
- 用 Robin 常数解测试锁定符号。

### Risk 2: Near-axis stiffness

风险：

- 近轴 `r` measure 小。
- 小 cut 或错误 `d_Gamma` 会造成过强 conductance。

规则：

- `d_Gamma = 0.5*h_n`。
- 不使用 cut fraction distance。
- RZ 不改变 closure，只改变 measure。

### Risk 3: MG coarse operator type drift

风险：

- coarse EB 被错误当成 covered-side neighbor flux。

规则：

- open aperture 才是 neighbor flux。
- EB boundary 永远是 boundary flux。
- coarse level 可以降阶，但不能换数学类型。

### Risk 4: API confusion with legacy EB Dirichlet

风险：

- `setEBDirichlet` 旧接口语义与新 EB-FVM Dirichlet 语义不同。

规则：

- 新 EB-FVM Dirichlet 用新 setter。
- 文档和 header comment 明确区分。

### Risk 5: Existing dirty tree

风险：

- 当前已有 modified solver 文件，可能包含用户或前序 Codex 改动。

规则：

- 不 revert。
- 每次改同一文件前先读 diff。
- 只做当前 phase 需要的最小改动。

## 5. 每阶段交付格式

每个 phase 完成后报告：

```text
Phase:
Files changed:
Commands run:
Tests run:
Result:
Diagnostics remaining:
Regression risk:
Next phase:
```

若加入临时 diagnostics，必须带 tag：

```text
Use the exact diagnostic tag format required by /home/shuliu/work/AGENTS.md.
```

最终合并前必须 grep：

```bash
Use the diagnostic-tag grep required by /home/shuliu/work/AGENTS.md on all modified paths.
```

## 6. 当前已确认决策

- Mother/reference file: none.
- Debug clone: not needed for this planning document. Future solver experiments may create debug inputs only if needed.
- Target tree: GPU.
- Target component: AMReX.
- Environment for build/test: `/home/shuliu/work/gpu_warpx2026`.
- RZ production path: strict planar only.
- WarpX finest-only input: accepted.
- AMReX MG data generation: required for both nodal geometry and EB BC.
- EB BC public API: separate user-facing setters, unified internal `a,b,f`.

## 7. 2026-06-05 Phase 6B: HallRZ EB Dirichlet / Robin MMS

目标：

- 构造 HallRZ 几何上的 EB-FVM MMS，覆盖非 常数 EB Dirichlet、非 常数 EB Robin，以及已有物理边界 Robin face cases。
- 用常数解先锁定 EB Dirichlet / Robin 的 `A(phi_exact)-rhs` 一致性，再跑非 常数 MMS。

实现记录：

- `NodeEB_HallRZ` 新增 `hall_eb_bc_type`：
  `0=EB Neumann`，`1=EB Dirichlet`，`2=EB Robin`。
- EB Dirichlet 使用 `phi_exact` 的 EB boundary segment average。
- EB Robin 使用非 常数 `a(r,z), b(r,z)`，并设置
  `f = a*phi_exact + b*dphi_dn_EB` 的 EB boundary segment average，其中
  `dphi_dn_EB` 沿 fluid-to-covered EB 法向。
- 新增输入：

```text
Tests/LinearSolvers/NodeEB_HallRZ/inputs.hall_rz_eb_dirichlet_mms
Tests/LinearSolvers/NodeEB_HallRZ/inputs.hall_rz_eb_robin_mms
```

关键 bugfix：

- EB flux records 原来没有 ghost cell。
- RHS 注入通过 ghost RHS + `SumBoundary()` 能把 EB cell contribution 加到跨 FAB owner node。
- `Fapply/Fsmooth` 只读当前 FAB record，遇到 EB record 位于相邻 FAB 时会漏 operator 项。
- HallRZ 的 EB 线和 `max_grid_size=32` FAB 边界重合，常数 EB Dirichlet 暴露为：

```text
diag_hall_apply_exact before fix:
  linf ~ 8.149739583 after removing misleading MLMG::apply diagnostic path
```

- 修复方式：
  2D EB flux records 使用 1 层 ghost；
  records 只在 valid cell 上 build 和 RHS inject；
  build 后 `FillBoundary()`；
  `scaleRHS/Fapply/Fsmooth` 保持读取 grown record box。

测试记录：

```text
NodeEB_HallRZ constant EB Dirichlet exact:
  linf=1.776356839e-15

NodeEB_HallRZ constant EB Dirichlet solve:
  iter=18, relLinf=1.342124795e-09

NodeEB_HallRZ nonconstant EB Dirichlet MMS, rel_tol=1e-10:
  iter=18, relLinf=0.001576051015, relL2_Vr=0.0005500874465

NodeEB_HallRZ nonconstant EB Dirichlet MMS, rel_tol=1e-12:
  iter=22, relLinf=0.001576050878, relL2_Vr=0.0005500869698

NodeEB_HallRZ constant EB Robin exact:
  linf=1.387778781e-17

NodeEB_HallRZ constant EB Robin solve:
  iter=7, relLinf=5.445283012e-10

NodeEB_HallRZ nonconstant EB Robin MMS, rel_tol=1e-10:
  iter=7, relLinf=0.0006900498617, relL2_Vr=0.000132474511

NodeEB_HallRZ nonconstant EB Robin MMS, rel_tol=1e-12:
  iter=9, relLinf=0.0006900498866, relL2_Vr=0.0001324743098

NodeEB_HallRZ existing EB Neumann MMS:
  iter=7, relLinf=0.0007745310364, q_EB eps=7.701870143e-06

NodeEB_HallRZ physical Robin face cases:
  rhi  iter=7, relLinf=0.0007742397686
  zhi  iter=7, relLinf=0.0007746177642
  both iter=7, relLinf=0.0007742279338

NodeEB_Neumann_Mix RZ no-axis Robin constant smoke:
  Dirichlet apply_residual=1.776356839e-15
  Robin     apply_residual=6.938893904e-18
  apply_check=1
  main solve iter=8, relLinf=0.0005783376097

NodeEB_Neumann_Mix Cartesian slanted constant smoke:
  Dirichlet apply_residual=7.275957614e-12
  Robin     apply_residual=5.684341886e-14
  apply_check=1
```

诊断口径修正：

- `MLMG::apply()` 会混入 inhomogeneous BC term，不适合作为裸 `A(phi)` diagnostic。
- HallRZ 和 `NodeEB_Neumann_Mix` 的 constant apply check 改为：

```text
linop.prepareForSolve()
linop.apply(..., BCMode::Inhomogeneous, StateMode::Solution)
diagnosticApplyInhomogNeumannTerm()
scaleRHS()
check (A_test-A_base) - (rhs_test-rhs_base)
```

当前结论：

- Stage-2A normal-conductance EB Dirichlet / Robin closure 在 HallRZ 几何上已通过常数解一致性和非 常数 MMS。
- 新增 EB record ghost 是 production fix，不是临时诊断。

## 8. 2026-06-05 Phase 6C: PIC-style / tight refresh after EB record ghost fix

目标：

- 在 EB record ghost 修复和 HallRZ EB Dirichlet / Robin MMS 后，重新跑 PIC-style smoke、重复 solve、near-axis SPT-like tight stress。
- 确认正常 PIC-like 输入仍保持 `rel_tol=1e-6`，tight pressure 只通过命令行覆盖。

测试记录：

```text
Build:
  NodeEB_HallRZ make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
    up to date
  NodeEB_HallRZ_PICSmoke make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
    rebuilt and linked

NodeEB_HallRZ/inputs.hall_rz_pic_source_smoke, default rel_tol=1e-6:
  old_mg_levels=6, new_mg_levels=6
  iter=8, final residual=3.752127493e-15
  q_EB_diff_RZ=0
  nan_count=0, inf_count=0

NodeEB_HallRZ_PICSmoke/inputs.hall_rz_pic_smoke_minimal, default rel_tol=1e-6:
  old_mg_levels=6, new_mg_levels=6
  50 repeat solves all nan_count=0, inf_count=0
  step 0 iter=10
  later varying-source steps usually iter=5-6
  repeated RHS steps iter=0

NodeEB_HallRZ/inputs.hall_rz_spt100_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=11, final residual=4.982279292e-10
  q_EB eps=6.866183428e-06
  relLinf=0.0006702783594
  relL2_Vr=2.772632008e-05

NodeEB_HallRZ/inputs.hall_rz_eb_dirichlet_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=18, final residual=4.329234186e-08
  relLinf=0.001576051
  relL2_Vr=0.00055008739

NodeEB_HallRZ/inputs.hall_rz_eb_robin_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=7, final residual=1.294297778e-08
  relLinf=0.0006900498513
  relL2_Vr=0.0001324746266
```

执行注意：

- GPU solve 不要并行启动多个 AMReX test executable；一次并行 Dirichlet/Robin smoke 曾触发 `cudaMalloc out of memory`，串行重跑 Robin 后通过。这是测试调度问题，不是数值/solver 失败。

当前结论：

- EB record ghost 修复后，PIC-style static source、50-step repeat solve、SPT-like tight MMS、HallRZ EB Dirichlet / Robin MMS 均保持通过。
- Stage-2A 默认 `eb_fvm_rz_cut_coarsen_stop_tau=1e-3` 仍保留；本轮 refresh 未发现需要调整 tau 或回退三整数 stop rule 的证据。

## 9. 2026-06-05 Phase 6D: CPU-only / MPI spot and diff-review pass

目标：

- 在 GPU 回归通过后，确认同一套 EB-FVM record / apply / smooth / RHS 逻辑在 CPU-only 编译路径下也能构建和运行。
- 补一个 `np=2` CPU MPI smoke，检查 EB record ghost / FillBoundary / reductions 没有只在单进程成立。
- 对当前 solver/test diff 做一次目标化风险复核。

Diff-review 记录：

- 新 EB-FVM public API 仍限定在 `MLEBNodeFVLaplacian`：
  `setEBInhomogNeumann`、`setEBFVMDirichlet`、`setEBFVMRobin`、`clearEBFVMBC`。
- EB D/N/R 内部统一为 cell-centered `a,b,f`，record 中保存 `tau[4], MJ0, MG, active_count`。
- 2D EB flux records 使用 1 层 ghost；build 只在 valid cell 上进行，build 后 `FillBoundary()`。
- RHS/apply/smooth 三条路径都读 record box，并保持同一符号：

```text
rhs_i  -= tau_i * MJ0
A_ij   -= tau_i * tau_j * MG
```

- RZ metric 仍只进入 volume/open-face/EB-face measure；Robin / Dirichlet / Neumann closure 本身没有加入额外 `1/r`。
- `eb_fvm_rz_cut_coarsen_stop_tau` 仍只做 coarse-level admissibility stop；没有替代 dmask-based transfer validity，也没有恢复三整数 stop rule。
- 未发现 HallRZ 专有 `lob/hib/out/channel/plume` 概念进入 AMReX solver 源码；这些仍留在 test helper。

CPU-only 构建：

```text
NodeEB_HallRZ:
  make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=FALSE
  pass

NodeEB_Neumann_Mix:
  make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=FALSE
  pass
```

CPU-only 单进程测试：

```text
NodeEB_HallRZ/inputs.hall_rz_eb_dirichlet_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=18, final residual=3.925759665e-08
  relLinf=0.001576050988
  relL2_Vr=0.0005500873475

NodeEB_HallRZ/inputs.hall_rz_eb_robin_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=8, final residual=3.394039629e-08
  relLinf=0.0006900496818
  relL2_Vr=0.0001324760283

NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_robin, eb_fvm_bc_constant_smoke=1:
  Dirichlet apply_residual=8.881784197e-16
  Robin     apply_residual=6.938893904e-18
  apply_check=1
  main solve iter=9
  relLinf=0.0005783374902
  q_EB eps=1.255472634e-15
```

CPU MPI smoke：

```text
mpiexec -n 2 NodeEB_HallRZ/inputs.hall_rz_eb_robin_mms, rel_tol=1e-10:
  old_mg_levels=5, new_mg_levels=5
  iter=8, final residual=3.939569157e-08
  relLinf=0.0006900496491
  relL2_Vr=0.0001324764091
```

当前结论：

- 当前 EB-FVM Stage-2A D/N/R record path 已通过 GPU、CPU-only、CPU `np=2` 的核心 spot 验证。
- 本轮没有发现需要再改 solver 源码的问题。

## 10. 2026-06-05 Phase 6E: Final review hardening

目标：

- 做最终 hardening review，不再扩大 EB-FVM 重构范围。
- 检查 public API 注释、兼容 no-op setter 语义、record ghost 生命周期、RZ coarsen stop 语义、临时诊断残留。
- 只允许低风险 cleanup；不改装配符号、kernel 数值路径、MG transfer 策略。

本轮代码改动：

- `AMReX_MLEBNodeFVLaplacian.H`：澄清
  `setEBInhomogNeumannFluxScale()` 是 legacy scale，但实际作用于 unified EB-FVM record 的 EB face measure；
  `setEBInhomogNeumannRedistributionMode(2)` 是 3D compatibility mode，2D 走 constrained path；
  `setEBFVMForce()` 是 no-op，EB-FVM 由 EB factory + user-provided nodal geometry 选择，EB BC records 是可选 closure data。
- `AMReX_MLEBNodeFVLaplacian.cpp`：把一个局部 geometry redistribution buffer 的注释从 “Temporary holder” 改成 “Local holder”，避免被误读为临时诊断残留。

Hardening review 结论：

- `useEBFVM()` 仍只依赖 EB factory 和 nodal geometry；没有恢复 force / experimental switch。
- EB D/N/R records 仍是 `tau[4], MJ0, MG, active_count`；RHS/apply/smooth 符号未改。
- 2D record ghost / `FillBoundary()` 修复仍保留；build 只在 valid cell 上执行。
- RZ metric 仍只进入 volume/open-face/EB-face measure；closure 本身没有 `1/r`。
- `eb_fvm_rz_cut_coarsen_stop_tau` 仍只做 coarse-level admissibility threshold；不替代 dmask transfer validity，也不恢复 HallRZ 三整数 stop rule。
- Solver 源码未引入 HallRZ 专有 `lob/hib/out/channel/plume` 概念。
- 未发现 temporary diagnostic tag 残留；未发现 Backtrace/core 文件。

测试记录：

```text
git diff --check:
  pass

NodeEB_HallRZ GPU build:
  make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
  pass

NodeEB_HallRZ/inputs.hall_rz_eb_robin_mms GPU:
  old_mg_levels=5, new_mg_levels=5
  iter=7
  final residual=1.285643056e-08
  relLinf=0.0006900498515
  relL2_Vr=0.0001324746245

NodeEB_Neumann_Mix GPU build:
  make -j4 DIM=2 USE_MPI=TRUE USE_CUDA=TRUE
  pass

NodeEB_Neumann_Mix/inputs.rz_noaxis_cut_robin GPU, eb_fvm_bc_constant_smoke=1:
  Dirichlet apply_residual=1.776356839e-15
  Robin     apply_residual=6.938893904e-18
  apply_check=1
  main solve iter=9
  solve residual=9.414954812e-13
  relLinf=0.0005783374902
  q_EB eps=1.027204883e-15
```

当前结论：

- Final hardening 未发现需要继续修改 solver 数值逻辑的问题。
- 当前 patch 可以进入下一轮 WarpX 接入前 review，或先做完整回归矩阵留档。
