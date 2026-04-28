# NodeEB_Neumann_Mix

Minimal 2D validation for nodal EB FV solver with EB inhomogeneous Neumann boundary
and configurable physical boundaries (Dirichlet / inhomogeneous Neumann / Robin).

- Geometry: line cut `y = k*x + b`.
- Physical boundary:
  - face-wise type override:
    - `bc_xlo_type bc_xhi_type bc_ylo_type bc_yhi_type`
    - `0: Dirichlet`, `1: inhomogeneous Neumann`, `2: Robin`
  - if override is not provided, legacy `bc_mode` is used:
    - `bc_mode=0`: `(x-lo,y-lo)=Dirichlet`, `(x-hi,y-hi)=inhomogeneous Neumann`
    - `bc_mode=1`: all non-periodic faces are inhomogeneous Neumann
  - Neumann data is face-based nodal data along coordinate-positive direction (`+x/+y`)
  - Robin data is face-based nodal data for
    - `a*phi + b*dphi/ds = f`, where `ds` is coordinate-positive direction (`+x/+y`)
- EB boundary: inhomogeneous Neumann, data is physical `dphi/dn` with normal from fluid -> covered.
- Default mode (`do_solve = 0`): geometry-only dump for easy inspection/editing.
- Optional mode (`do_solve = 1`): run MLMG solve and print residual/error diagnostics.

Exact solution setup (via `inputs.2d`):
- `exact_model = 0`:
  - `phi(x,y) = phi_c0`
- `exact_model = 1`:
  - `phi(x,y) = c0 + ax*x + ay*y + ax2*x^2 + axy*x*y + ay2*y^2 + ay3*y^3`
  - `          + trig_amp*sin(2*pi*kx*x + phase_x)*cos(2*pi*ky*y + phase_y)`
  - Controlled by: `phi_c0 phi_ax phi_ay phi_ax2 phi_axy phi_ay2 phi_ay3 phi_trig_amp phi_kx phi_ky phi_phase_x phi_phase_y`

Default `inputs.2d` is configured as a strict-matching linear MMS baseline (`bc_mode=0`):

- `phi(x,y) = c0 + ax*x + ay*y`
- `lap(phi)=0`, so volumetric RHS is zero
- physical inhomogeneous Neumann values are exact directional derivatives
- EB inhomogeneous Neumann uses exact `dphi/dn` with fluid->covered normal

Run:

```bash
./run.sh        # default 1 MPI rank
./run.sh 4      # 4 MPI ranks
```

Additional input examples:

- `inputs.2d_eb_hom`: homogeneous EB Neumann (`eb_gn_scale=0`) + outer mixed D/N
- `inputs.2d_mix_dnr`: outer `x-lo=Robin, x-hi=N, y-lo=D, y-hi=N`
- `inputs.2d_mix_dnr2`: outer `x-lo=Robin, x-hi=N, y-lo=D, y-hi=Robin`
- `inputs.2d_poly`: axis-aligned EB with nontrivial MMS (poly+trig)
- `inputs.2d_slanted_poly`: slanted EB with nontrivial MMS (poly+trig)

Debug knobs:
- `robin_f_scale_{xlo,xhi,ylo,yhi}` scales Robin face RHS `f` after exact construction
  (`1.0` default). This is for face-activation diagnostics.
