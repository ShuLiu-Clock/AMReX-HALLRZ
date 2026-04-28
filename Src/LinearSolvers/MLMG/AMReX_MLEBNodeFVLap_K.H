#ifndef AMREX_MLEBNODEFVLAP_K_H_
#define AMREX_MLEBNODEFVLAP_K_H_
#include <AMReX_Config.H>

#include <AMReX_MLEBNodeFVLaplacian.H>
#include <AMReX_LO_BCTYPES.H>

#if (AMREX_SPACEDIM == 1)
#include <AMReX_MLEBNodeFVLap_1D_K.H>
#elif (AMREX_SPACEDIM == 2)
#include <AMReX_MLEBNodeFVLap_2D_K.H>
#else
#include <AMReX_MLEBNodeFVLap_3D_K.H>
#endif

namespace amrex {

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_x_doit (int i, int j, int k, Array4<Real> const& px,
                              Array4<Real const> const& p, Array4<int const> const& dmsk,
                              Array4<Real const> const& ecx, F const& phieb, Real dxi)
{
    if (dmsk(i,j,k) >= 0 && dmsk(i+1,j,k) >= 0) {
        px(i,j,k) = dxi * (p(i+1,j,k) - p(i,j,k));
    } else if (dmsk(i,j,k) < 0 && dmsk(i+1,j,k) < 0) {
        px(i,j,k) = Real(0.0);
    } else if (dmsk(i,j,k) < 0) {
        px(i,j,k) = dxi * (p(i+1,j,k) - phieb(i,j,k)) / (Real(1.0) - Real(2.0) * ecx(i,j,k));
    } else { //
        px(i,j,k) = dxi * (phieb(i+1,j,k) - p(i,j,k)) / (Real(1.0) + Real(2.0) * ecx(i,j,k));
    }
}

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_y_doit (int i, int j, int k, Array4<Real> const& py,
                              Array4<Real const> const& p, Array4<int const> const& dmsk,
                              Array4<Real const> const& ecy, F const& phieb, Real dyi)
{
    if (dmsk(i,j,k) >= 0 && dmsk(i,j+1,k) >= 0) {
        py(i,j,k) = dyi * (p(i,j+1,k) - p(i,j,k));
    } else if (dmsk(i,j,k) < 0 && dmsk(i,j+1,k) < 0) {
        py(i,j,k) = Real(0.0);
    } else if (dmsk(i,j,k) < 0) {
        py(i,j,k) = dyi * (p(i,j+1,k) - phieb(i,j,k)) / (Real(1.0) - Real(2.0) * ecy(i,j,k));
    } else { //
        py(i,j,k) = dyi * (phieb(i,j+1,k) - p(i,j,k)) / (Real(1.0) + Real(2.0) * ecy(i,j,k));
    }
}

#if (AMREX_SPACEDIM > 2)
template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_z_doit (int i, int j, int k, Array4<Real> const& pz,
                              Array4<Real const> const& p, Array4<int const> const& dmsk,
                              Array4<Real const> const& ecz, F const& phieb, Real dzi)
{
    if (dmsk(i,j,k) >= 0 && dmsk(i,j,k+1) >= 0) {
        pz(i,j,k) = dzi * (p(i,j,k+1) - p(i,j,k));
    } else if (dmsk(i,j,k) < 0 && dmsk(i,j,k+1) < 0) {
        pz(i,j,k) = Real(0.0);
    } else if (dmsk(i,j,k) < 0) {
        pz(i,j,k) = dzi * (p(i,j,k+1) - phieb(i,j,k)) / (Real(1.0) - Real(2.0) * ecz(i,j,k));
    } else { //
        pz(i,j,k) = dzi * (phieb(i,j,k+1) - p(i,j,k)) / (Real(1.0) + Real(2.0) * ecz(i,j,k));
    }
}
#endif

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_x (Box const& b, Array4<Real> const& px, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecx,
                         Real phieb, Real dxi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_x_doit(i,j,k, px, p, dmsk, ecx,
                                [=] (int, int, int) -> Real { return phieb; },
                                dxi);
    });
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_x (Box const& b, Array4<Real> const& px, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecx,
                         Array4<Real const> const& phieb, Real dxi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_x_doit(i,j,k, px, p, dmsk, ecx,
                                [=] (int i1, int i2, int i3) -> Real { return phieb(i1,i2,i3); },
                                dxi);
    });
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_y (Box const& b, Array4<Real> const& py, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecy,
                         Real phieb, Real dyi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_y_doit(i,j,k, py, p, dmsk, ecy,
                                [=] (int, int, int) -> Real { return phieb; },
                                dyi);
    });
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_y (Box const& b, Array4<Real> const& py, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecy,
                         Array4<Real const> const& phieb, Real dyi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_y_doit(i,j,k, py, p, dmsk, ecy,
                                [=] (int i1, int i2, int i3) -> Real { return phieb(i1,i2,i3); },
                                dyi);
    });
}

#if (AMREX_SPACEDIM > 2)

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_z (Box const& b, Array4<Real> const& pz, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecz,
                         Real phieb, Real dzi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_z_doit(i,j,k, pz, p, dmsk, ecz,
                                [=] (int, int, int) -> Real { return phieb; },
                                dzi);
    });
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_z (Box const& b, Array4<Real> const& pz, Array4<Real const> const& p,
                         Array4<int const> const& dmsk, Array4<Real const> const& ecz,
                         Array4<Real const> const& phieb, Real dzi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        mlebndfvlap_grad_z_doit(i,j,k, pz, p, dmsk, ecz,
                                [=] (int i1, int i2, int i3) -> Real { return phieb(i1,i2,i3); },
                                dzi);
    });
}

#endif

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_x (Box const& b, Array4<Real> const& px, Array4<Real const> const& p,
                         Real dxi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        px(i,j,k) = dxi * (p(i+1,j,k) - p(i,j,k));
    });
}

#if (AMREX_SPACEDIM > 1)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_y (Box const& b, Array4<Real> const& py, Array4<Real const> const& p,
                         Real dyi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        py(i,j,k) = dyi * (p(i,j+1,k) - p(i,j,k));
    });
}
#endif

#if (AMREX_SPACEDIM > 2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_grad_z (Box const& b, Array4<Real> const& pz, Array4<Real const> const& p,
                         Real dzi)
{
    AMREX_LOOP_3D(b, i, j, k,
    {
        pz(i,j,k) = dzi * (p(i,j,k+1) - p(i,j,k));
    });
}
#endif

#if (AMREX_SPACEDIM == 2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x,
                               Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& geom,
                               Array4<Real const> const& robin_data,
                               Array4<int const> const& robin_active,
                               int do_robin,
                               int ilo, int ihi, int jlo, int jhi,
                               Real sigx, Real sigy, Real dx, Real dy) noexcept
{
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0)) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real invV = Real(1.0) / V;
    Real out = Real(0.0);

    if (i > ilo) {
        if (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0)) {
            out += sigx * geom(i,j,k,1) * (x(i-1,j,k) - x(i,j,k)) / dx * invV;
        }
    }
    if (i < ihi) {
        if (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0)) {
            out += sigx * geom(i,j,k,2) * (x(i+1,j,k) - x(i,j,k)) / dx * invV;
        }
    }
    if (j > jlo) {
        if (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0)) {
            out += sigy * geom(i,j,k,3) * (x(i,j-1,k) - x(i,j,k)) / dy * invV;
        }
    }
    if (j < jhi) {
        if (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0)) {
            out += sigy * geom(i,j,k,4) * (x(i,j+1,k) - x(i,j,k)) / dy * invV;
        }
    }

    if (do_robin) {
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                out += (sigx * geom(i,j,k,1) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                out -= (sigx * geom(i,j,k,2) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                out += (sigy * geom(i,j,k,3) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                out -= (sigy * geom(i,j,k,4) * (a/b)) * invV * x(i,j,k);
            }
        }
    }

    y(i,j,k) = out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                              Array4<Real const> const& rhs,
                              Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& geom,
                              Array4<Real const> const& robin_data,
                              Array4<int const> const& robin_active,
                              int do_robin,
                              int ilo, int ihi, int jlo, int jhi,
                              Real sigx, Real sigy, Real dx, Real dy,
                              int redblack) noexcept
{
    if ((i+j+k+redblack)%2 != 0) { return; }

    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real invV = Real(1.0) / V;
    Real gamma = Real(0.0);
    Real rho = Real(0.0);

    {
        Real c = sigx * geom(i,j,k,1) / dx * invV;
        if (i > ilo) {
            if (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i-1,j,k);
            }
        }
    }
    {
        Real c = sigx * geom(i,j,k,2) / dx * invV;
        if (i < ihi) {
            if (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i+1,j,k);
            }
        }
    }
    {
        Real c = sigy * geom(i,j,k,3) / dy * invV;
        if (j > jlo) {
            if (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i,j-1,k);
            }
        }
    }
    {
        Real c = sigy * geom(i,j,k,4) / dy * invV;
        if (j < jhi) {
            if (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i,j+1,k);
            }
        }
    }

    if (do_robin) {
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                gamma += sigx * geom(i,j,k,1) * (a/b) * invV;
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                gamma -= sigx * geom(i,j,k,2) * (a/b) * invV;
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                gamma += sigy * geom(i,j,k,3) * (a/b) * invV;
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                gamma -= sigy * geom(i,j,k,4) * (a/b) * invV;
            }
        }
    }

    if (!(gamma < Real(0.0)) || !amrex::Math::isfinite(gamma)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real Ax = rho + gamma * x(i,j,k);
    constexpr Real omega = Real(1.25);
    x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_adotx_rz_eb (int i, int j, int k, Array4<Real> const& y,
                                  Array4<Real const> const& x,
                                  Array4<Real const> const& levset,
                                  Array4<int const> const& dmsk,
                                  Array4<Real const> const& geom,
                                  Array4<Real const> const& robin_data,
                                  Array4<int const> const& robin_active,
                                  int do_robin,
                                  int ilo, int ihi, int jlo, int jhi,
                                  Real sigr, Real sigz,
                                  Real dr, Real dz, Real rlo, int ilo_dom,
                                  int geom_weighted, Real alpha) noexcept
{
    Real const rnode = rlo + Real(i)*dr;
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0) || (rnode == Real(0.0) && alpha != Real(0.0))) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real const V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real rcv = Real(1.0);
    Real rm = Real(1.0);
    Real rp = Real(1.0);
    Real Vr = V;
    if (!geom_weighted) {
        if (rlo == Real(0.0) && i == ilo_dom) {
            rcv = Real(0.25) * dr;
        } else {
            rcv = amrex::max(rnode, Real(0.25) * dr);
        }
        rm = amrex::max(rnode - Real(0.5)*dr, Real(0.0));
        rp = amrex::max(rnode + Real(0.5)*dr, Real(0.0));
        Vr = V * rcv;
    }

    Real out = Real(0.0);

    if (i > ilo) {
        if (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0)) {
            out += sigr * geom(i,j,k,1) * rm * (x(i-1,j,k) - x(i,j,k)) / dr;
        }
    }
    if (i < ihi) {
        if (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0)) {
            out += sigr * geom(i,j,k,2) * rp * (x(i+1,j,k) - x(i,j,k)) / dr;
        }
    }
    if (j > jlo) {
        if (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0)) {
            out += sigz * geom(i,j,k,3) * rcv * (x(i,j-1,k) - x(i,j,k)) / dz;
        }
    }
    if (j < jhi) {
        if (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0)) {
            out += sigz * geom(i,j,k,4) * rcv * (x(i,j+1,k) - x(i,j,k)) / dz;
        }
    }

    if (rnode != Real(0.0)) {
        out -= alpha/(rnode*rnode) * Vr * x(i,j,k);
    }

    if (do_robin) {
        Real const rf_x = geom_weighted ? Real(1.0) : rnode;
        Real const rf_z = geom_weighted ? Real(1.0) : rcv;
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                out += sigr * geom(i,j,k,1) * rf_x * (a/b) * x(i,j,k);
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                out -= sigr * geom(i,j,k,2) * rf_x * (a/b) * x(i,j,k);
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                out += sigz * geom(i,j,k,3) * rf_z * (a/b) * x(i,j,k);
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                out -= sigz * geom(i,j,k,4) * rf_z * (a/b) * x(i,j,k);
            }
        }
    }

    y(i,j,k) = out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_gsrb_rz_eb (int i, int j, int k, Array4<Real> const& x,
                                 Array4<Real const> const& rhs,
                                 Array4<Real const> const& levset,
                                 Array4<int const> const& dmsk,
                                 Array4<Real const> const& geom,
                                 Array4<Real const> const& robin_data,
                                 Array4<int const> const& robin_active,
                                 int do_robin,
                                 int ilo, int ihi, int jlo, int jhi,
                                 Real sigr, Real sigz,
                                 Real dr, Real dz, Real rlo, int ilo_dom,
                                 int redblack, int geom_weighted, Real alpha) noexcept
{
    if ((i+j+k+redblack)%2 != 0) { return; }

    Real const rnode = rlo + Real(i)*dr;
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0) || (rnode == Real(0.0) && alpha != Real(0.0))) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real const V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real rcv = Real(1.0);
    Real rm = Real(1.0);
    Real rp = Real(1.0);
    Real Vr = V;
    if (!geom_weighted) {
        if (rlo == Real(0.0) && i == ilo_dom) {
            rcv = Real(0.25) * dr;
        } else {
            rcv = amrex::max(rnode, Real(0.25) * dr);
        }
        rm = amrex::max(rnode - Real(0.5)*dr, Real(0.0));
        rp = amrex::max(rnode + Real(0.5)*dr, Real(0.0));
        Vr = V * rcv;
    }

    Real gamma = Real(0.0);
    Real rho = Real(0.0);

    {
        Real c = sigr * geom(i,j,k,1) * rm / dr;
        if (i > ilo) {
            if (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i-1,j,k);
            }
        }
    }
    {
        Real c = sigr * geom(i,j,k,2) * rp / dr;
        if (i < ihi) {
            if (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i+1,j,k);
            }
        }
    }
    {
        Real c = sigz * geom(i,j,k,3) * rcv / dz;
        if (j > jlo) {
            if (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i,j-1,k);
            }
        }
    }
    {
        Real c = sigz * geom(i,j,k,4) * rcv / dz;
        if (j < jhi) {
            if (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0)) {
                gamma -= c;
                rho += c * x(i,j+1,k);
            }
        }
    }

    if (rnode != Real(0.0)) {
        gamma -= alpha/(rnode*rnode) * Vr;
    }

    if (do_robin) {
        Real const rf_x = geom_weighted ? Real(1.0) : rnode;
        Real const rf_z = geom_weighted ? Real(1.0) : rcv;
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                gamma += sigr * geom(i,j,k,1) * rf_x * (a/b);
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                gamma -= sigr * geom(i,j,k,2) * rf_x * (a/b);
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                gamma += sigz * geom(i,j,k,3) * rf_z * (a/b);
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                gamma -= sigz * geom(i,j,k,4) * rf_z * (a/b);
            }
        }
    }

    if (!(gamma < Real(0.0)) || !amrex::Math::isfinite(gamma)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real Ax = rho + gamma * x(i,j,k);
    constexpr Real omega = Real(1.25);
    x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
}

#elif (AMREX_SPACEDIM == 3)

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x,
                               Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& geom,
                               Array4<Real const> const& robin_data,
                               Array4<int const> const& robin_active,
                               int do_robin,
                               int ilo, int ihi, int jlo, int jhi, int klo, int khi,
                               Real sigx, Real sigy, Real sigz,
                               Real dx, Real dy, Real dz) noexcept
{
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0)) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        y(i,j,k) = Real(0.0);
        return;
    }

    Real invV = Real(1.0) / V;
    Real out = Real(0.0);

    if (i > ilo && (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0))) {
        out += sigx * geom(i,j,k,1) * (x(i-1,j,k) - x(i,j,k)) / dx * invV;
    }
    if (i < ihi && (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0))) {
        out += sigx * geom(i,j,k,2) * (x(i+1,j,k) - x(i,j,k)) / dx * invV;
    }
    if (j > jlo && (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0))) {
        out += sigy * geom(i,j,k,3) * (x(i,j-1,k) - x(i,j,k)) / dy * invV;
    }
    if (j < jhi && (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0))) {
        out += sigy * geom(i,j,k,4) * (x(i,j+1,k) - x(i,j,k)) / dy * invV;
    }
    if (k > klo && (dmsk(i,j,k-1) > 0 || levset(i,j,k-1) <= Real(0.0))) {
        out += sigz * geom(i,j,k,5) * (x(i,j,k-1) - x(i,j,k)) / dz * invV;
    }
    if (k < khi && (dmsk(i,j,k+1) > 0 || levset(i,j,k+1) <= Real(0.0))) {
        out += sigz * geom(i,j,k,6) * (x(i,j,k+1) - x(i,j,k)) / dz * invV;
    }

    if (do_robin) {
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                out += (sigx * geom(i,j,k,1) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                out -= (sigx * geom(i,j,k,2) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                out += (sigy * geom(i,j,k,3) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                out -= (sigy * geom(i,j,k,4) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (k == klo && robin_active(i,j,k,4) > 0) {
            Real a = robin_data(i,j,k,3*4+0);
            Real b = robin_data(i,j,k,3*4+1);
            if (b != Real(0.0)) {
                out += (sigz * geom(i,j,k,5) * (a/b)) * invV * x(i,j,k);
            }
        }
        if (k == khi && robin_active(i,j,k,5) > 0) {
            Real a = robin_data(i,j,k,3*5+0);
            Real b = robin_data(i,j,k,3*5+1);
            if (b != Real(0.0)) {
                out -= (sigz * geom(i,j,k,6) * (a/b)) * invV * x(i,j,k);
            }
        }
    }

    y(i,j,k) = out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                              Array4<Real const> const& rhs,
                              Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& geom,
                              Array4<Real const> const& robin_data,
                              Array4<int const> const& robin_active,
                              int do_robin,
                              int ilo, int ihi, int jlo, int jhi, int klo, int khi,
                              Real sigx, Real sigy, Real sigz,
                              Real dx, Real dy, Real dz,
                              int redblack) noexcept
{
    if ((i+j+k+redblack)%2 != 0) { return; }

    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real V = geom(i,j,k,0);
    if (V <= Real(0.0)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real invV = Real(1.0) / V;
    Real gamma = Real(0.0);
    Real rho = Real(0.0);

    {
        Real c = sigx * geom(i,j,k,1) / dx * invV;
        if (i > ilo && (dmsk(i-1,j,k) > 0 || levset(i-1,j,k) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i-1,j,k);
        }
    }
    {
        Real c = sigx * geom(i,j,k,2) / dx * invV;
        if (i < ihi && (dmsk(i+1,j,k) > 0 || levset(i+1,j,k) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i+1,j,k);
        }
    }
    {
        Real c = sigy * geom(i,j,k,3) / dy * invV;
        if (j > jlo && (dmsk(i,j-1,k) > 0 || levset(i,j-1,k) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i,j-1,k);
        }
    }
    {
        Real c = sigy * geom(i,j,k,4) / dy * invV;
        if (j < jhi && (dmsk(i,j+1,k) > 0 || levset(i,j+1,k) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i,j+1,k);
        }
    }
    {
        Real c = sigz * geom(i,j,k,5) / dz * invV;
        if (k > klo && (dmsk(i,j,k-1) > 0 || levset(i,j,k-1) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i,j,k-1);
        }
    }
    {
        Real c = sigz * geom(i,j,k,6) / dz * invV;
        if (k < khi && (dmsk(i,j,k+1) > 0 || levset(i,j,k+1) <= Real(0.0))) {
            gamma -= c;
            rho += c * x(i,j,k+1);
        }
    }

    if (do_robin) {
        if (i == ilo && robin_active(i,j,k,0) > 0) {
            Real a = robin_data(i,j,k,3*0+0);
            Real b = robin_data(i,j,k,3*0+1);
            if (b != Real(0.0)) {
                gamma += sigx * geom(i,j,k,1) * (a/b) * invV;
            }
        }
        if (i == ihi && robin_active(i,j,k,1) > 0) {
            Real a = robin_data(i,j,k,3*1+0);
            Real b = robin_data(i,j,k,3*1+1);
            if (b != Real(0.0)) {
                gamma -= sigx * geom(i,j,k,2) * (a/b) * invV;
            }
        }
        if (j == jlo && robin_active(i,j,k,2) > 0) {
            Real a = robin_data(i,j,k,3*2+0);
            Real b = robin_data(i,j,k,3*2+1);
            if (b != Real(0.0)) {
                gamma += sigy * geom(i,j,k,3) * (a/b) * invV;
            }
        }
        if (j == jhi && robin_active(i,j,k,3) > 0) {
            Real a = robin_data(i,j,k,3*3+0);
            Real b = robin_data(i,j,k,3*3+1);
            if (b != Real(0.0)) {
                gamma -= sigy * geom(i,j,k,4) * (a/b) * invV;
            }
        }
        if (k == klo && robin_active(i,j,k,4) > 0) {
            Real a = robin_data(i,j,k,3*4+0);
            Real b = robin_data(i,j,k,3*4+1);
            if (b != Real(0.0)) {
                gamma += sigz * geom(i,j,k,5) * (a/b) * invV;
            }
        }
        if (k == khi && robin_active(i,j,k,5) > 0) {
            Real a = robin_data(i,j,k,3*5+0);
            Real b = robin_data(i,j,k,3*5+1);
            if (b != Real(0.0)) {
                gamma -= sigz * geom(i,j,k,6) * (a/b) * invV;
            }
        }
    }

    if (!(gamma < Real(0.0)) || !amrex::Math::isfinite(gamma)) {
        x(i,j,k) = Real(0.0);
        return;
    }

    Real Ax = rho + gamma * x(i,j,k);
    constexpr Real omega = Real(1.25);
    x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
}

#endif

}

#endif
