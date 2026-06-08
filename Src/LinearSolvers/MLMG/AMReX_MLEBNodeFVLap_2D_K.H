#ifndef AMREX_MLEBNODEFVLAP_2D_K_H_
#define AMREX_MLEBNODEFVLAP_2D_K_H_

#include <cstdio>

namespace amrex {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_scale_rhs (int i, int j, int, Array4<Real> const& rhs,
                            Array4<int const> const& dmsk, Array4<Real const> const& ecx,
                            Array4<Real const> const& ecy) noexcept
{
    if (!dmsk(i,j,0)) {
        Real hmx = (ecx(i-1,j  ,0) == Real(1.)) ? Real(1.) : Real(1.) - Real(2.)*ecx(i-1,j  ,0);
        Real hpx = (ecx(i  ,j  ,0) == Real(1.)) ? Real(1.) : Real(1.) + Real(2.)*ecx(i  ,j  ,0);
        Real hmy = (ecy(i  ,j-1,0) == Real(1.)) ? Real(1.) : Real(1.) - Real(2.)*ecy(i  ,j-1,0);
        Real hpy = (ecy(i  ,j  ,0) == Real(1.)) ? Real(1.) : Real(1.) + Real(2.)*ecy(i  ,j  ,0);
        Real const s = amrex::min(hmx,hpx,hmy,hpy);
        rhs(i,j,0) *= s;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool mlebndfvlap_fvm_valid_coarse_node_2d (int i, int j, int k,
                                           Array4<Real const> const& cgeom,
                                           Array4<int const> const& cmsk) noexcept
{
    Real const vc = amrex::max(cgeom(i,j,k,0), Real(0.0));
    if (vc <= Real(0.0)) {
        return false;
    }
    // A positive coarse nodal control volume only indicates geometric overlap.
    // EB-FVM transfer anchors must also be actual coarse correction nodes:
    // dmask=0 is an active unknown, dmask=1 is a homogeneous Dirichlet
    // correction boundary, and dmask<0 is covered/inactive.
    return (cmsk(i,j,k) >= 0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_fvm_pcoef_2d (int ifi, int jfi, int icq, int jcq, int k,
                               Array4<Real const> const& cgeom,
                               Array4<int const> const& cmsk) noexcept
{
    int const ic = amrex::coarsen(ifi,2);
    int const jc = amrex::coarsen(jfi,2);
    bool const iodd = (ic*2 != ifi);
    bool const jodd = (jc*2 != jfi);

    Real wx[2] = {Real(1.0), Real(0.0)};
    Real wy[2] = {Real(1.0), Real(0.0)};
    int nx = 1;
    int ny = 1;
    if (iodd) { wx[0] = Real(0.5); wx[1] = Real(0.5); nx = 2; }
    if (jodd) { wy[0] = Real(0.5); wy[1] = Real(0.5); ny = 2; }

    Real wsum = Real(0.0);
    Real wq = Real(0.0);
    for (int oy = 0; oy < ny; ++oy) {
        for (int ox = 0; ox < nx; ++ox) {
            int icn = ic + ox;
            int jcn = jc + oy;
            if (!mlebndfvlap_fvm_valid_coarse_node_2d(icn,jcn,k,cgeom,cmsk)) {
                continue;
            }
            Real const wbase = wx[ox] * wy[oy];
            Real const w = wbase;
            wsum += w;
            if (icn == icq && jcn == jcq) { wq += w; }
        }
    }
    return (wsum > Real(0.0)) ? (wq/wsum) : Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_fvm_semi_pcoef_2d (int ifi, int jfi, int icq, int jcq, int k,
                                    Array4<Real const> const& cgeom, int semi_dir,
                                    Array4<int const> const& cmsk) noexcept
{
    if (semi_dir == 0) {
        int const jc = amrex::coarsen(jfi,2);
        bool const jodd = (jc*2 != jfi);
        if (!jodd) {
            return (icq == ifi && jcq == jc &&
                    mlebndfvlap_fvm_valid_coarse_node_2d(ifi,jc,k,cgeom,cmsk))
                ? Real(1.0) : Real(0.0);
        }
        int const jc0 = jc;
        int const jc1 = jc+1;
        if (icq != ifi || !(jcq == jc0 || jcq == jc1)) { return Real(0.0); }
        bool const valid0 = mlebndfvlap_fvm_valid_coarse_node_2d(ifi,jc0,k,cgeom,cmsk);
        bool const valid1 = mlebndfvlap_fvm_valid_coarse_node_2d(ifi,jc1,k,cgeom,cmsk);
        Real const w0 = valid0 ? Real(0.5) : Real(0.0);
        Real const w1 = valid1 ? Real(0.5) : Real(0.0);
        Real const ws = w0 + w1;
        if (ws <= Real(0.0)) { return Real(0.0); }
        return (jcq == jc0) ? (w0/ws) : (w1/ws);
    } else {
        int const ic = amrex::coarsen(ifi,2);
        bool const iodd = (ic*2 != ifi);
        if (!iodd) {
            return (icq == ic && jcq == jfi &&
                    mlebndfvlap_fvm_valid_coarse_node_2d(ic,jfi,k,cgeom,cmsk))
                ? Real(1.0) : Real(0.0);
        }
        int const ic0 = ic;
        int const ic1 = ic+1;
        if (jcq != jfi || !(icq == ic0 || icq == ic1)) { return Real(0.0); }
        bool const valid0 = mlebndfvlap_fvm_valid_coarse_node_2d(ic0,jfi,k,cgeom,cmsk);
        bool const valid1 = mlebndfvlap_fvm_valid_coarse_node_2d(ic1,jfi,k,cgeom,cmsk);
        Real const w0 = valid0 ? Real(0.5) : Real(0.0);
        Real const w1 = valid1 ? Real(0.5) : Real(0.0);
        Real const ws = w0 + w1;
        if (ws <= Real(0.0)) { return Real(0.0); }
        return (icq == ic0) ? (w0/ws) : (w1/ws);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_restriction (int i, int j, int k, Array4<Real> const& crse,
                                  Array4<Real const> const& fine, Array4<int const> const& fmsk,
                                  Array4<int const> const& cmsk,
                                  Array4<Real const> const& fgeom,
                                  Array4<Real const> const& cgeom,
                                  int use_integral_residual) noexcept
{
    int const ii = i*2;
    int const jj = j*2;
    if (cmsk(i,j,k) != 0) { crse(i,j,k) = Real(0.0); return; }
    Real const mc = amrex::max(cgeom(i,j,k,0), Real(0.0));
    if (mc <= Real(0.0)) { crse(i,j,k) = Real(0.0); return; }

    Real wsum = Real(0.0);
    Real asum = Real(0.0);
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            int const ifi = ii + di;
            int const jfi = jj + dj;
            if (fmsk(ifi,jfi,k) < 0) { continue; }
            Real vf = amrex::max(fgeom(ifi,jfi,k,0), Real(0.0));
            if (vf <= Real(0.0)) { continue; }
            Real const p = mlebndfvlap_fvm_pcoef_2d(ifi,jfi,i,j,k,cgeom,cmsk);
            if (p <= Real(0.0)) { continue; }
            if (use_integral_residual) {
                asum += p * fine(ifi,jfi,k);
                wsum += p;
            } else {
                asum += vf * p * fine(ifi,jfi,k);
                wsum += vf * p;
            }
        }
    }
    Real const denom = use_integral_residual ? Real(1.0) : mc;
    crse(i,j,k) = (denom > Real(0.0)) ? (asum / denom) : Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_semi_restriction (int i, int j, int k, Array4<Real> const& crse,
                                       Array4<Real const> const& fine,
                                       Array4<int const> const& fmsk,
                                       Array4<int const> const& cmsk,
                                       Array4<Real const> const& fgeom,
                                       Array4<Real const> const& cgeom, int idir,
                                       int use_integral_residual) noexcept
{
    if (cmsk(i,j,k) != 0) { crse(i,j,k) = Real(0.0); return; }
    Real const mc = amrex::max(cgeom(i,j,k,0), Real(0.0));
    if (mc <= Real(0.0)) { crse(i,j,k) = Real(0.0); return; }

    if (idir == 1) {
        int const ii = i*2;
        int const jj = j;
        Real wsum = Real(0.0);
        Real asum = Real(0.0);
        for (int di = -1; di <= 1; ++di) {
            int const ifi = ii + di;
            if (fmsk(ifi,jj,k) < 0) { continue; }
            Real vf = amrex::max(fgeom(ifi,jj,k,0), Real(0.0));
            if (vf <= Real(0.0)) { continue; }
            Real const p = mlebndfvlap_fvm_semi_pcoef_2d(ifi,jj,i,j,k,cgeom,1,cmsk);
            if (p <= Real(0.0)) { continue; }
            if (use_integral_residual) {
                asum += p * fine(ifi,jj,k);
                wsum += p;
            } else {
                asum += vf * p * fine(ifi,jj,k);
                wsum += vf * p;
            }
        }
        Real const denom = use_integral_residual ? Real(1.0) : mc;
        crse(i,j,k) = (denom > Real(0.0)) ? (asum / denom) : Real(0.0);
    } else if (idir == 0) {
        int const ii = i;
        int const jj = j*2;
        Real wsum = Real(0.0);
        Real asum = Real(0.0);
        for (int dj = -1; dj <= 1; ++dj) {
            int const jfi = jj + dj;
            if (fmsk(ii,jfi,k) < 0) { continue; }
            Real vf = amrex::max(fgeom(ii,jfi,k,0), Real(0.0));
            if (vf <= Real(0.0)) { continue; }
            Real const p = mlebndfvlap_fvm_semi_pcoef_2d(ii,jfi,i,j,k,cgeom,0,cmsk);
            if (p <= Real(0.0)) { continue; }
            if (use_integral_residual) {
                asum += p * fine(ii,jfi,k);
                wsum += p;
            } else {
                asum += vf * p * fine(ii,jfi,k);
                wsum += vf * p;
            }
        }
        Real const denom = use_integral_residual ? Real(1.0) : mc;
        crse(i,j,k) = (denom > Real(0.0)) ? (asum / denom) : Real(0.0);
    } else {
        crse(i,j,k) = Real(0.0);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_interpadd (int i, int j, int k, Array4<Real> const& fine,
                                Array4<Real const> const& crse, Array4<int const> const& fmsk,
                                Array4<Real const> const& cgeom,
                                Array4<int const> const& cmsk) noexcept
{
    if (fmsk(i,j,k)) { return; }

    int const ic = amrex::coarsen(i,2);
    int const jc = amrex::coarsen(j,2);
    bool const iodd = (ic*2 != i);
    bool const jodd = (jc*2 != j);

    Real wx[2] = {Real(1.0), Real(0.0)};
    Real wy[2] = {Real(1.0), Real(0.0)};
    int nx = 1;
    int ny = 1;
    if (iodd) { wx[0] = Real(0.5); wx[1] = Real(0.5); nx = 2; }
    if (jodd) { wy[0] = Real(0.5); wy[1] = Real(0.5); ny = 2; }

    Real wsum = Real(0.0);
    Real asum = Real(0.0);
    for (int oy = 0; oy < ny; ++oy) {
        for (int ox = 0; ox < nx; ++ox) {
            int icn = ic + ox;
            int jcn = jc + oy;
            if (!mlebndfvlap_fvm_valid_coarse_node_2d(icn,jcn,k,cgeom,cmsk)) {
                continue;
            }
            Real const wbase = wx[ox] * wy[oy];
            Real const w = wbase;
            asum += w * crse(icn,jcn,k);
            wsum += w;
        }
    }
    if (wsum > Real(0.0)) {
        fine(i,j,k) += asum / wsum;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_semi_interpadd (int i, int j, int k, Array4<Real> const& fine,
                                     Array4<Real const> const& crse, Array4<int const> const& fmsk,
                                     Array4<Real const> const& cgeom,
                                     Array4<int const> const& cmsk,
                                     int semi_dir) noexcept
{
    if (fmsk(i,j,k)) { return; }

    if (semi_dir == 0) {
        int const jc = amrex::coarsen(j,2);
        bool const jodd = (jc*2 != j);
        if (!jodd) {
            if (mlebndfvlap_fvm_valid_coarse_node_2d(i,jc,k,cgeom,cmsk)) {
                fine(i,j,k) += crse(i,jc,k);
            }
            return;
        }
        int const jc0 = jc;
        int const jc1 = jc+1;
        bool const valid0 = mlebndfvlap_fvm_valid_coarse_node_2d(i,jc0,k,cgeom,cmsk);
        bool const valid1 = mlebndfvlap_fvm_valid_coarse_node_2d(i,jc1,k,cgeom,cmsk);
        Real w0 = valid0 ? Real(0.5) : Real(0.0);
        Real w1 = valid1 ? Real(0.5) : Real(0.0);
        Real ws = w0 + w1;
        if (ws > Real(0.0)) {
            fine(i,j,k) += (w0*crse(i,jc0,k) + w1*crse(i,jc1,k))/ws;
        }
    } else {
        int const ic = amrex::coarsen(i,2);
        bool const iodd = (ic*2 != i);
        if (!iodd) {
            if (mlebndfvlap_fvm_valid_coarse_node_2d(ic,j,k,cgeom,cmsk)) {
                fine(i,j,k) += crse(ic,j,k);
            }
            return;
        }
        int const ic0 = ic;
        int const ic1 = ic+1;
        bool const valid0 = mlebndfvlap_fvm_valid_coarse_node_2d(ic0,j,k,cgeom,cmsk);
        bool const valid1 = mlebndfvlap_fvm_valid_coarse_node_2d(ic1,j,k,cgeom,cmsk);
        Real w0 = valid0 ? Real(0.5) : Real(0.0);
        Real w1 = valid1 ? Real(0.5) : Real(0.0);
        Real ws = w0 + w1;
        if (ws > Real(0.0)) {
            fine(i,j,k) += (w0*crse(ic0,j,k) + w1*crse(ic1,j,k))/ws;
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
mlebndfvlap_physbc_rhscoef_2d_ebfvm (int face_comp, int idim, int i, int j, int k,
                                     Array4<int const> const& dmsk,
                                     Array4<Real const> const& levset,
                                     Array4<Real const> const& geom,
                                     Real sigma_dim,
                                     int is_rz,
                                     Real rlo, Real dr, int ilo_dom) noexcept
{
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0) || geom(i,j,k,0) <= Real(0.0)) {
        return Real(0.0);
    }

    if (!is_rz) {
        return sigma_dim * geom(i,j,k,face_comp) / geom(i,j,k,0);
    }

    Real const rnode = rlo + Real(i) * dr;
    Real const rcv = (rlo == Real(0.0) && i == ilo_dom)
        ? Real(0.25) * dr
        : amrex::max(rnode, Real(0.25) * dr);
    Real const Vr = geom(i,j,k,0) * rcv;
    if (Vr <= Real(0.0)) { return Real(0.0); }

    if (idim == 0) {
        if (rnode == Real(0.0)) { return Real(0.0); }
        return sigma_dim * geom(i,j,k,face_comp) * rnode / Vr;
    } else {
        return sigma_dim * geom(i,j,k,face_comp) * rcv / Vr;
    }
}

#ifdef AMREX_USE_EB
constexpr int mlebndfvlap_eb_flux_tau_comp = 0;
constexpr int mlebndfvlap_eb_flux_mj0_comp = 4;
constexpr int mlebndfvlap_eb_flux_mg_comp = 5;
constexpr int mlebndfvlap_eb_flux_active_comp = 6;
constexpr int mlebndfvlap_eb_flux_ncomp = 7;

constexpr int mlebndfvlap_eb_flux_geom_tau_comp = 0;
constexpr int mlebndfvlap_eb_flux_geom_msigma_comp = 4;
constexpr int mlebndfvlap_eb_flux_geom_d_comp = 5;
constexpr int mlebndfvlap_eb_flux_geom_active_comp = 6;
constexpr int mlebndfvlap_eb_flux_geom_ncomp = 7;

constexpr int mlebndfvlap_eb_fvm_op_xm_comp = 0;
constexpr int mlebndfvlap_eb_fvm_op_xp_comp = 1;
constexpr int mlebndfvlap_eb_fvm_op_ym_comp = 2;
constexpr int mlebndfvlap_eb_fvm_op_yp_comp = 3;
constexpr int mlebndfvlap_eb_fvm_op_ncomp = 4;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int mlebndfvlap_eb_w_bilinear_masked_2d (Real fx, Real fy, int const valid[4], Real w[4]) noexcept
{
    Real w0[4] = {(Real(1.0)-fx)*(Real(1.0)-fy),
                  fx*(Real(1.0)-fy),
                  (Real(1.0)-fx)*fy,
                  fx*fy};
    Real sw = Real(0.0);
    for (int n = 0; n < 4; ++n) {
        w[n] = valid[n] ? amrex::max(w0[n], Real(0.0)) : Real(0.0);
        sw += w[n];
    }
    if (sw <= Real(0.0)) {
        for (int n = 0; n < 4; ++n) { w[n] = Real(0.0); }
        return 0;
    }
    Real inv = Real(1.0) / sw;
    for (int n = 0; n < 4; ++n) { w[n] *= inv; }
    return 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool mlebndfvlap_eb_solve_small_2d (int n, Real a[3][3], Real b[3], Real x[3]) noexcept
{
    for (int i = 0; i < n; ++i) {
        int piv = i;
        Real amax = amrex::Math::abs(a[i][i]);
        for (int r = i+1; r < n; ++r) {
            Real ar = amrex::Math::abs(a[r][i]);
            if (ar > amax) {
                amax = ar;
                piv = r;
            }
        }
        if (amax <= Real(1.0e-14)) { return false; }
        if (piv != i) {
            for (int c = i; c < n; ++c) {
                Real tmp = a[i][c];
                a[i][c] = a[piv][c];
                a[piv][c] = tmp;
            }
            Real tb = b[i];
            b[i] = b[piv];
            b[piv] = tb;
        }
        Real inv = Real(1.0) / a[i][i];
        for (int r = i+1; r < n; ++r) {
            Real fac = a[r][i] * inv;
            a[r][i] = Real(0.0);
            for (int c = i+1; c < n; ++c) {
                a[r][c] -= fac * a[i][c];
            }
            b[r] -= fac * b[i];
        }
    }

    for (int i = n-1; i >= 0; --i) {
        Real s = b[i];
        for (int c = i+1; c < n; ++c) {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int mlebndfvlap_eb_w_constrained_2d (Real fx, Real fy, int const valid_in[4], Real w[4]) noexcept
{
    constexpr int xi[4] = {0,1,0,1};
    constexpr int yi[4] = {0,0,1,1};
    Real w0[4] = {(Real(1.0)-fx)*(Real(1.0)-fy),
                  fx*(Real(1.0)-fy),
                  (Real(1.0)-fx)*fy,
                  fx*fy};
    int active[4] = {valid_in[0], valid_in[1], valid_in[2], valid_in[3]};

    for (int it = 0; it < 4; ++it) {
        int m = active[0] + active[1] + active[2] + active[3];
        if (m == 0) { break; }

        bool use_x = false;
        bool use_y = false;
        int xmin = 1, xmax = 0, ymin = 1, ymax = 0;
        for (int n = 0; n < 4; ++n) {
            if (active[n]) {
                xmin = amrex::min(xmin, xi[n]); xmax = amrex::max(xmax, xi[n]);
                ymin = amrex::min(ymin, yi[n]); ymax = amrex::max(ymax, yi[n]);
            }
        }
        if (m >= 2 && xmax > xmin) { use_x = true; }
        if (m >= 2 && ymax > ymin) { use_y = true; }

        int q = 1 + (use_x ? 1 : 0) + (use_y ? 1 : 0);
        if (q > m && use_y) { use_y = false; --q; }
        if (q > m && use_x) { use_x = false; --q; }
        AMREX_ASSERT(q >= 1 && q <= 3);

        Real A[3][4] = {{Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0)}};
        Real b[3] = {Real(0.0), Real(0.0), Real(0.0)};
        int r = 0;
        for (int n = 0; n < 4; ++n) { A[r][n] = active[n] ? Real(1.0) : Real(0.0); }
        b[r] = Real(1.0); ++r;
        if (use_x) {
            for (int n = 0; n < 4; ++n) { A[r][n] = active[n] ? Real(xi[n]) : Real(0.0); }
            b[r] = fx; ++r;
        }
        if (use_y) {
            for (int n = 0; n < 4; ++n) { A[r][n] = active[n] ? Real(yi[n]) : Real(0.0); }
            b[r] = fy; ++r;
        }

        Real rhs[3] = {Real(0.0), Real(0.0), Real(0.0)};
        for (int rr = 0; rr < q; ++rr) {
            Real aw0 = Real(0.0);
            for (int n = 0; n < 4; ++n) { aw0 += A[rr][n] * (active[n] ? w0[n] : Real(0.0)); }
            rhs[rr] = b[rr] - aw0;
        }

        Real M[3][3] = {{Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0)}};
        for (int rr = 0; rr < q; ++rr) {
            for (int cc = 0; cc < q; ++cc) {
                Real s = Real(0.0);
                for (int n = 0; n < 4; ++n) { s += A[rr][n] * A[cc][n]; }
                M[rr][cc] = s;
            }
        }

        Real lambda[3] = {Real(0.0), Real(0.0), Real(0.0)};
        if (!mlebndfvlap_eb_solve_small_2d(q, M, rhs, lambda)) { break; }

        Real wtmp[4] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        bool has_negative = false;
        for (int n = 0; n < 4; ++n) {
            if (!active[n]) { continue; }
            Real corr = Real(0.0);
            for (int rr = 0; rr < q; ++rr) { corr += A[rr][n] * lambda[rr]; }
            wtmp[n] = w0[n] + corr;
            if (wtmp[n] < Real(-1.0e-14)) { has_negative = true; }
        }

        if (!has_negative) {
            Real sw = Real(0.0);
            for (int n = 0; n < 4; ++n) {
                w[n] = active[n] ? amrex::max(wtmp[n], Real(0.0)) : Real(0.0);
                sw += w[n];
            }
            if (sw > Real(0.0)) {
                Real inv = Real(1.0) / sw;
                for (int n = 0; n < 4; ++n) { w[n] *= inv; }
                return 1;
            }
            break;
        }

        for (int n = 0; n < 4; ++n) {
            if (active[n] && wtmp[n] < Real(-1.0e-14)) { active[n] = 0; }
        }
    }

    Real sw = Real(0.0);
    for (int n = 0; n < 4; ++n) {
        w[n] = valid_in[n] ? amrex::max(w0[n], Real(0.0)) : Real(0.0);
        sw += w[n];
    }
    if (sw > Real(0.0)) {
        Real inv = Real(1.0) / sw;
        for (int n = 0; n < 4; ++n) { w[n] *= inv; }
        return 1;
    }
    for (int n = 0; n < 4; ++n) { w[n] = Real(0.0); }
    return 0;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int mlebndfvlap_eb_w_segment_quad_2d (Real fx, Real fy,
                                      Real nx, Real ny,
                                      Real dx, Real dy,
                                      Real ba, Real len_scale,
                                      int const valid[4], int redist_mode,
                                      int rz_metric, Real r_cell_lo,
                                      Real wout[4]) noexcept
{
    for (int n = 0; n < 4; ++n) { wout[n] = Real(0.0); }

    Real tx = -ny;
    Real ty =  nx;
    Real half_len = Real(0.5) * ba * len_scale;
    Real const gauss_absc = Real(0.57735026918962576451);
    Real s = half_len * gauss_absc;

    Real swacc = Real(0.0);
    for (int iq = 0; iq < 2; ++iq) {
        Real sign = (iq == 0) ? Real(-1.0) : Real(1.0);
        Real fxq = fx + sign * s * tx / dx;
        Real fyq = fy + sign * s * ty / dy;
        fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
        fyq = amrex::max(Real(0.0), amrex::min(Real(1.0), fyq));
        Real qwt = Real(0.5);
        if (rz_metric != 0) {
            Real rq = amrex::max(r_cell_lo + fxq*dx, Real(0.25)*dx);
            qwt *= rq;
        }

        Real wq[4] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        bool ok_q = (redist_mode == 0)
            ? (mlebndfvlap_eb_w_bilinear_masked_2d(fxq, fyq, valid, wq) != 0)
            : (mlebndfvlap_eb_w_constrained_2d(fxq, fyq, valid, wq) != 0);
        if (ok_q) {
            for (int n = 0; n < 4; ++n) { wout[n] += qwt * wq[n]; }
            swacc += qwt;
        }
    }

    if (swacc <= Real(0.0)) {
        bool ok = (redist_mode == 0)
            ? (mlebndfvlap_eb_w_bilinear_masked_2d(fx, fy, valid, wout) != 0)
            : (mlebndfvlap_eb_w_constrained_2d(fx, fy, valid, wout) != 0);
        if (!ok) {
            for (int n = 0; n < 4; ++n) { wout[n] = Real(0.0); }
            return 0;
        }
        return 1;
    }

    Real sw = Real(0.0);
    for (int n = 0; n < 4; ++n) {
        wout[n] = amrex::max(wout[n], Real(0.0));
        sw += wout[n];
    }
    if (sw <= Real(0.0)) {
        for (int n = 0; n < 4; ++n) { wout[n] = Real(0.0); }
        return 0;
    }
    Real inv = Real(1.0) / sw;
    for (int n = 0; n < 4; ++n) { wout[n] *= inv; }
    return 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_eb_segment_len_scale_2d (Real nx, Real ny,
                                          Real dx, Real dy, int len_mode) noexcept
{
    if (len_mode == 0) {
        return Real(0.5) * (dx + dy);
    } else if (len_mode == 1) {
        return std::hypot(dx*ny, dy*nx);
    }
    return Real(1.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_eb_segment_ravg_2d (int i, Real fx,
                                     Real nx, Real ny,
                                     Real dx, Real dy,
                                     Real ba, Real len_scale,
                                     Real rlo) noexcept
{
    Real const tx = -ny;
    Real const half_len = Real(0.5) * ba * len_scale;
    Real const gauss_absc = Real(0.57735026918962576451);
    Real const s = half_len * gauss_absc;
    Real r_avg = Real(0.0);
    for (int iq = 0; iq < 2; ++iq) {
        Real const sign = (iq == 0) ? Real(-1.0) : Real(1.0);
        Real fxq = fx + sign * s * tx / dx;
        fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
        Real const rq = amrex::max(rlo + (Real(i) + fxq) * dx, Real(0.25)*dx);
        r_avg += Real(0.5) * rq;
    }
    return r_avg;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_eb_normal_distance_2d (Real nx, Real ny, Real dx, Real dy) noexcept
{
    Real const inv_hn2 = (nx*nx)/(dx*dx) + (ny*ny)/(dy*dy);
    if (inv_hn2 > Real(0.0)) {
        return Real(0.5) / std::sqrt(inv_hn2);
    }
    return Real(0.25) * (dx + dy);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_build_fvm_op_record_2d (
    int i, int j, int k,
    Array4<Real> const& op_rec_arr,
    Array4<Real const> const& levset_arr,
    Array4<int const> const& dmsk_arr,
    Array4<Real const> const& geom_arr,
    int is_rz, Real rlo,
    Real sigx, Real sigy, Real dx, Real dy,
    int ilo, int ihi, int jlo, int jhi, int ilo_dom) noexcept
{
    for (int n = 0; n < mlebndfvlap_eb_fvm_op_ncomp; ++n) {
        op_rec_arr(i,j,k,n) = Real(0.0);
    }

    if (dmsk_arr(i,j,k) != 0 || levset_arr(i,j,k) > Real(0.0)) { return; }

    Real const V = geom_arr(i,j,k,0);
    if (V <= Real(0.0)) { return; }

    if (is_rz) {
        Real const rnode = rlo + Real(i)*dx;
        Real const rcv = (rlo == Real(0.0) && i == ilo_dom)
            ? Real(0.25) * dx
            : amrex::max(rnode, Real(0.25) * dx);
        Real const rm = amrex::max(rnode - Real(0.5)*dx, Real(0.0));
        Real const rp = amrex::max(rnode + Real(0.5)*dx, Real(0.0));

        if (i > ilo && (dmsk_arr(i-1,j,k) > 0 || levset_arr(i-1,j,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_xm_comp) =
                sigx * geom_arr(i,j,k,1) * rm / dx;
        }
        if (i < ihi && (dmsk_arr(i+1,j,k) > 0 || levset_arr(i+1,j,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_xp_comp) =
                sigx * geom_arr(i,j,k,2) * rp / dx;
        }
        if (j > jlo && (dmsk_arr(i,j-1,k) > 0 || levset_arr(i,j-1,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_ym_comp) =
                sigy * geom_arr(i,j,k,3) * rcv / dy;
        }
        if (j < jhi && (dmsk_arr(i,j+1,k) > 0 || levset_arr(i,j+1,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_yp_comp) =
                sigy * geom_arr(i,j,k,4) * rcv / dy;
        }
    } else {
        Real const invV = Real(1.0) / V;
        if (i > ilo && (dmsk_arr(i-1,j,k) > 0 || levset_arr(i-1,j,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_xm_comp) =
                sigx * geom_arr(i,j,k,1) / dx * invV;
        }
        if (i < ihi && (dmsk_arr(i+1,j,k) > 0 || levset_arr(i+1,j,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_xp_comp) =
                sigx * geom_arr(i,j,k,2) / dx * invV;
        }
        if (j > jlo && (dmsk_arr(i,j-1,k) > 0 || levset_arr(i,j-1,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_ym_comp) =
                sigy * geom_arr(i,j,k,3) / dy * invV;
        }
        if (j < jhi && (dmsk_arr(i,j+1,k) > 0 || levset_arr(i,j+1,k) <= Real(0.0))) {
            op_rec_arr(i,j,k,mlebndfvlap_eb_fvm_op_yp_comp) =
                sigy * geom_arr(i,j,k,4) / dy * invV;
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_build_flux_geom_record_2d (
    int i, int j, int k,
    Array4<Real> const& geom_rec_arr,
    Array4<Real const> const& ba_arr,
    Array4<Real const> const& bc_arr,
    Array4<Real const> const& bn_arr,
    Array4<EBCellFlag const> const& flg_arr,
    Array4<int const> const& dmsk_arr,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz, Real rlo,
    Real dx, Real dy, Real sigma_eb,
    int len_mode, Real flux_scale, int redist_mode,
    int nd_lo_x, int nd_hi_x, int nd_lo_y, int nd_hi_y) noexcept
{
    for (int n = 0; n < mlebndfvlap_eb_flux_geom_ncomp; ++n) {
        geom_rec_arr(i,j,k,n) = Real(0.0);
    }

    if (!flg_arr(i,j,k).isSingleValued()) { return; }

    Real const ba = ba_arr(i,j,k);
    if (ba <= Real(0.0)) { return; }

    Real const nx = bn_arr(i,j,k,0);
    Real const ny = bn_arr(i,j,k,1);
    Real const len_scale = mlebndfvlap_eb_segment_len_scale_2d(nx, ny, dx, dy, len_mode);
    Real measure = ba * len_scale * flux_scale;

    Real const cx = Real(i) + Real(0.5) + bc_arr(i,j,k,0);
    Real const cy = Real(j) + Real(0.5) + bc_arr(i,j,k,1);
    Real const fx = amrex::max(Real(0.0), amrex::min(Real(1.0), cx-Real(i)));
    Real const fy = amrex::max(Real(0.0), amrex::min(Real(1.0), cy-Real(j)));
    if (is_rz) {
        Real const r_avg = mlebndfvlap_eb_segment_ravg_2d(i, fx, nx, ny, dx, dy,
                                                          ba, len_scale, rlo);
        if (r_avg <= Real(0.0)) { return; }
        measure *= r_avg;
    }
    if (measure <= Real(0.0)) { return; }

    int const ni[4] = {i, i+1, i, i+1};
    int const nj[4] = {j, j, j+1, j+1};
    int valid[4] = {0,0,0,0};

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        int const ii = ni[n];
        int const jj = nj[n];
        if (ii < nd_lo_x || ii > nd_hi_x ||
            jj < nd_lo_y || jj > nd_hi_y) {
            continue;
        }
        if (dmsk_arr(ii,jj,k) != 0) {
            continue;
        }
        if (have_geom && geom_arr(ii,jj,k,0) <= Real(0.0)) {
            continue;
        }
        valid[n] = 1;
    }

    Real tau[4];
    if (mlebndfvlap_eb_w_segment_quad_2d(
            fx, fy, nx, ny, dx, dy, ba, len_scale, valid, redist_mode,
            is_rz, rlo + Real(i)*dx, tau) == 0)
    {
        return;
    }

    Real tsum = Real(0.0);
    int active_count = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (tau[n] > Real(0.0)) {
            tsum += tau[n];
            active_count += 1;
        }
    }
    if (tsum <= Real(0.0) || active_count == 0) { return; }
    Real const inv_tsum = Real(1.0) / tsum;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        tau[n] = (tau[n] > Real(0.0)) ? (tau[n] * inv_tsum) : Real(0.0);
    }

    Real const d = mlebndfvlap_eb_normal_distance_2d(nx, ny, dx, dy);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_tau_comp+n) = tau[n];
    }
    geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_msigma_comp) = measure * sigma_eb;
    geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_d_comp) = d;
    geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_active_comp) = Real(active_count);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_refresh_flux_record_from_geom_2d (
    int i, int j, int k,
    Array4<Real> const& rec_arr,
    Array4<Real const> const& geom_rec_arr,
    Array4<Real const> const& bc_data) noexcept
{
    for (int n = 0; n < mlebndfvlap_eb_flux_ncomp; ++n) {
        rec_arr(i,j,k,n) = Real(0.0);
    }

    Real const active_count =
        geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_active_comp);
    if (active_count <= Real(0.0)) { return; }

    Real const a = bc_data(i,j,k,0);
    Real const b = bc_data(i,j,k,1);
    Real const f = bc_data(i,j,k,2);
    Real const d = geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_d_comp);
    Real const denom = b + a*d;
    if (denom == Real(0.0) || !amrex::Math::isfinite(denom)) { return; }

    Real const inv_denom = Real(1.0) / denom;
    Real const msigma = geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_msigma_comp);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        rec_arr(i,j,k,mlebndfvlap_eb_flux_tau_comp+n) =
            geom_rec_arr(i,j,k,mlebndfvlap_eb_flux_geom_tau_comp+n);
    }
    rec_arr(i,j,k,mlebndfvlap_eb_flux_mj0_comp) = msigma * f * inv_denom;
    rec_arr(i,j,k,mlebndfvlap_eb_flux_mg_comp) = msigma * a * inv_denom;
    rec_arr(i,j,k,mlebndfvlap_eb_flux_active_comp) = active_count;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_eb_flux_record_node_measure_2d (
    int i, int j, int k,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz,
    Real rlo, Real dx, Real node_vol, int nd_lo_x) noexcept
{
    Real vfac = Real(1.0);
    if (is_rz) {
        vfac = (rlo == Real(0.0) && i == nd_lo_x)
            ? Real(0.25)*dx
            : amrex::max(rlo + Real(i)*dx, Real(0.25)*dx);
    }

    Real denom = Real(0.0);
    if (have_geom) {
        Real const Vi = geom_arr(i,j,k,0);
        if (Vi > Real(0.0)) {
            denom = Vi * vfac;
        }
    } else {
        denom = node_vol * vfac;
    }
    return denom;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_flux_record_apply_rhs_2d (
    int i, int j, int k,
    Array4<Real> const& ebinc_arr,
    Array4<Real const> const& rec_arr,
    Array4<int const> const& dmsk_arr,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz,
    Real rlo, Real dx,
    Real node_vol,
    int nd_lo_x, int nd_hi_x, int nd_lo_y, int nd_hi_y,
    int ndfab_lo_x, int ndfab_hi_x, int ndfab_lo_y, int ndfab_hi_y) noexcept
{
    if (rec_arr(i,j,k,mlebndfvlap_eb_flux_active_comp) <= Real(0.0)) { return; }

    Real const mj0 = rec_arr(i,j,k,mlebndfvlap_eb_flux_mj0_comp);
    if (mj0 == Real(0.0)) { return; }

    int const ni[4] = {i, i+1, i, i+1};
    int const nj[4] = {j, j, j+1, j+1};

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        Real const tau = rec_arr(i,j,k,mlebndfvlap_eb_flux_tau_comp+n);
        if (tau <= Real(0.0)) { continue; }
        int const ii = ni[n];
        int const jj = nj[n];
        if (ii < nd_lo_x || ii > nd_hi_x ||
            jj < nd_lo_y || jj > nd_hi_y ||
            ii < ndfab_lo_x || ii > ndfab_hi_x ||
            jj < ndfab_lo_y || jj > ndfab_hi_y)
        {
            continue;
        }
        if (dmsk_arr(ii,jj,k) != 0) { continue; }

        Real const denom = mlebndfvlap_eb_flux_record_node_measure_2d(
            ii, jj, k, geom_arr, have_geom,
            is_rz,
            rlo, dx, node_vol, nd_lo_x);
        if (denom > Real(0.0)) {
            Gpu::Atomic::AddNoRet(&ebinc_arr(ii,jj,k), -(mj0 * tau) / denom);
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebndfvlap_eb_flux_record_apply_op_2d (
    int i, int j, int k,
    Array4<Real const> const& x,
    Array4<Real const> const& rec_arr,
    int have_records,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz, int rz_fvm_integral_mode,
    Real rlo, Real dx, Real node_vol,
    int nd_lo_x,
    int cc_lo_x, int cc_hi_x, int cc_lo_y, int cc_hi_y) noexcept
{
    if (!have_records) { return Real(0.0); }

    Real scale = Real(1.0);
    if (!rz_fvm_integral_mode) {
        Real const denom = mlebndfvlap_eb_flux_record_node_measure_2d(
            i, j, k, geom_arr, have_geom,
            is_rz,
            rlo, dx, node_vol, nd_lo_x);
        if (denom <= Real(0.0)) { return Real(0.0); }
        scale = Real(1.0) / denom;
    }

    int const ci[4] = {i, i-1, i,   i-1};
    int const cj[4] = {j, j,   j-1, j-1};
    int const tn[4] = {0, 1, 2, 3};
    int const ni[4] = {0, 1, 0, 1};
    int const nj[4] = {0, 0, 1, 1};

    Real out = Real(0.0);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int const ic = ci[m];
        int const jc = cj[m];
        if (ic < cc_lo_x || ic > cc_hi_x || jc < cc_lo_y || jc > cc_hi_y) {
            continue;
        }
        Real const active_count = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_active_comp);
        if (active_count <= Real(0.0)) {
            continue;
        }
        Real const mg = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_mg_comp);
        Real const tau_i = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_tau_comp+tn[m]);
        if (mg == Real(0.0) || tau_i <= Real(0.0)) { continue; }

        if (active_count <= Real(1.0)) {
            out -= scale * mg * tau_i * tau_i * x(i,j,k);
            continue;
        }

        Real phi_i = Real(0.0);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            Real const tau_n = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_tau_comp+n);
            if (tau_n > Real(0.0)) {
                phi_i += tau_n * x(ic+ni[n],jc+nj[n],k);
            }
        }
        out -= scale * mg * tau_i * phi_i;
    }
    return out;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_flux_record_add_gsrb_2d (
    int i, int j, int k,
    Array4<Real> const& x,
    Array4<Real const> const& rec_arr,
    int have_records,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz, int rz_fvm_integral_mode,
    Real rlo, Real dx, Real node_vol,
    int nd_lo_x,
    int cc_lo_x, int cc_hi_x, int cc_lo_y, int cc_hi_y,
    Real& gamma, Real& rho) noexcept
{
    if (!have_records) { return; }

    Real scale = Real(1.0);
    if (!rz_fvm_integral_mode) {
        Real const denom = mlebndfvlap_eb_flux_record_node_measure_2d(
            i, j, k, geom_arr, have_geom,
            is_rz,
            rlo, dx, node_vol, nd_lo_x);
        if (denom <= Real(0.0)) { return; }
        scale = Real(1.0) / denom;
    }

    int const ci[4] = {i, i-1, i,   i-1};
    int const cj[4] = {j, j,   j-1, j-1};
    int const tn[4] = {0, 1, 2, 3};
    int const ni[4] = {0, 1, 0, 1};
    int const nj[4] = {0, 0, 1, 1};

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int const ic = ci[m];
        int const jc = cj[m];
        if (ic < cc_lo_x || ic > cc_hi_x || jc < cc_lo_y || jc > cc_hi_y) {
            continue;
        }
        Real const active_count = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_active_comp);
        if (active_count <= Real(0.0)) {
            continue;
        }
        Real const mg = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_mg_comp);
        Real const tau_i = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_tau_comp+tn[m]);
        if (mg == Real(0.0) || tau_i <= Real(0.0)) { continue; }

        Real const row = -scale * mg * tau_i;
        gamma += row * tau_i;
        if (active_count <= Real(1.0)) {
            continue;
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (n == tn[m]) { continue; }
            Real const tau_n = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_tau_comp+n);
            if (tau_n > Real(0.0)) {
                rho += row * tau_n * x(ic+ni[n],jc+nj[n],k);
            }
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool mlebndfvlap_eb_flux_record_has_operator_2d (
    int i, int j, int k,
    Array4<Real const> const& rec_arr,
    int have_records,
    int cc_lo_x, int cc_hi_x, int cc_lo_y, int cc_hi_y) noexcept
{
    if (!have_records) { return false; }

    int const ci[4] = {i, i-1, i,   i-1};
    int const cj[4] = {j, j,   j-1, j-1};
    int const tn[4] = {0, 1, 2, 3};

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int const ic = ci[m];
        int const jc = cj[m];
        if (ic < cc_lo_x || ic > cc_hi_x || jc < cc_lo_y || jc > cc_hi_y) {
            continue;
        }
        if (rec_arr(ic,jc,k,mlebndfvlap_eb_flux_active_comp) <= Real(0.0)) {
            continue;
        }
        Real const mg = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_mg_comp);
        Real const tau_i = rec_arr(ic,jc,k,mlebndfvlap_eb_flux_tau_comp+tn[m]);
        if (mg != Real(0.0) && tau_i > Real(0.0)) {
            return true;
        }
    }
    return false;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_inhom_neu_inject_2d (
    int i, int j, int k,
    Array4<Real> const& ebinc_arr,
    Array4<Real const> const& gn_arr,
    Array4<Real const> const& ba_arr,
    Array4<Real const> const& bc_arr,
    Array4<Real const> const& bn_arr,
    Array4<EBCellFlag const> const& flg_arr,
    Array4<int const> const& dmsk_arr,
    Array4<Real const> const& geom_arr, int have_geom,
    int is_rz,
    Real rlo, Real dx, Real dy,
    Real node_vol,
    Real sigma_eb, int len_mode, Real flux_scale, int redist_mode,
    int nd_lo_x, int nd_hi_x, int nd_lo_y, int nd_hi_y,
    int ndfab_lo_x, int ndfab_hi_x, int ndfab_lo_y, int ndfab_hi_y) noexcept
{
    if (!flg_arr(i,j,k).isSingleValued()) { return; }

    Real ba = ba_arr(i,j,k);
    if (ba <= Real(0.0)) { return; }

    Real gn = gn_arr(i,j,k,0);
    Real len_scale = Real(1.0);
    if (len_mode == 0) {
        len_scale = Real(0.5) * (dx + dy);
    } else if (len_mode == 1) {
        len_scale = std::hypot(dx*bn_arr(i,j,k,1), dy*bn_arr(i,j,k,0));
    }
    Real qtot = -sigma_eb * gn * ba * len_scale * flux_scale;
    if (is_rz) {
        Real fx = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,k,0)));
        Real fy = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,k,1)));
        Real tx = -bn_arr(i,j,k,1);
        Real ty =  bn_arr(i,j,k,0);
        Real half_len = Real(0.5) * ba * len_scale;
        Real const gauss_absc = Real(0.57735026918962576451);
        Real s = half_len * gauss_absc;
        Real r_avg = Real(0.0);
        for (int iq = 0; iq < 2; ++iq) {
            Real sign = (iq == 0) ? Real(-1.0) : Real(1.0);
            Real fxq = fx + sign * s * tx / dx;
            Real fyq = fy + sign * s * ty / dy;
            fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
            fyq = amrex::max(Real(0.0), amrex::min(Real(1.0), fyq));
            amrex::ignore_unused(fyq);
            Real rq = amrex::max(rlo + (Real(i) + fxq) * dx, Real(0.25)*dx);
            r_avg += Real(0.5) * rq;
        }
        if (r_avg <= Real(0.0)) { return; }
        qtot *= r_avg;
    }
    if (qtot == Real(0.0)) { return; }

    int ni[4] = {i, i+1, i, i+1};
    int nj[4] = {j, j, j+1, j+1};

    Real cx = Real(i) + Real(0.5) + bc_arr(i,j,k,0);
    Real cy = Real(j) + Real(0.5) + bc_arr(i,j,k,1);
    Real fx = amrex::max(Real(0.0), amrex::min(Real(1.0), cx-Real(i)));
    Real fy = amrex::max(Real(0.0), amrex::min(Real(1.0), cy-Real(j)));
    int valid[4] = {0,0,0,0};
    Real w[4];

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        int ii = ni[n];
        int jj = nj[n];
        if (ii < nd_lo_x || ii > nd_hi_x ||
            jj < nd_lo_y || jj > nd_hi_y ||
            ii < ndfab_lo_x || ii > ndfab_hi_x ||
            jj < ndfab_lo_y || jj > ndfab_hi_y)
        {
            continue;
        }
        // Redistribute EB flux only onto active unknown nodes with positive
        // control-volume measure. If targets are included in normalization
        // but skipped in accumulation (e.g., Vi<=0), total injected flux is
        // lost.
        if (dmsk_arr(ii,jj,k) != 0) {
            continue;
        }
        if (have_geom && geom_arr(ii,jj,k,0) <= Real(0.0)) {
            continue;
        }
        valid[n] = 1;
    }

    if (mlebndfvlap_eb_w_segment_quad_2d(
            fx, fy, bn_arr(i,j,k,0), bn_arr(i,j,k,1),
            dx, dy, ba, len_scale, valid, redist_mode,
            is_rz, rlo + Real(i)*dx, w) == 0)
    {
        return;
    }

    // Enforce conservative redistribution on accepted target set.
    Real wsum = Real(0.0);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (w[n] > Real(0.0)) { wsum += w[n]; }
    }
    if (wsum <= Real(0.0)) { return; }
    Real inv_wsum = Real(1.0) / wsum;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        w[n] = (w[n] > Real(0.0)) ? (w[n] * inv_wsum) : Real(0.0);
    }

#pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (w[n] <= Real(0.0)) { continue; }
        int ii = ni[n];
        int jj = nj[n];
        if (dmsk_arr(ii,jj,k) != 0) { continue; }

        Real const denom = mlebndfvlap_eb_flux_record_node_measure_2d(
            ii, jj, k, geom_arr, have_geom, is_rz,
            rlo, dx, node_vol, nd_lo_x);
        if (denom > Real(0.0)) {
            Real const contrib = (qtot * w[n]) / denom;
            Gpu::Atomic::AddNoRet(&ebinc_arr(ii,jj,k), contrib);
        }
    }
}
#endif

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_eb_doit (int i, int j, int k, Array4<Real> const& y,
                                Array4<Real const> const& x, Array4<Real const> const& levset,
                                Array4<int const> const& dmsk,
                                Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                                F const& xeb, Real bx, Real by) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real tmp;
        Real hp, hm, scale, out;

        hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
        if (levset(i+1,j,k) < Real(0.0)) {
            tmp = x(i+1,j,k) - x(i,j,k);
        } else {
            tmp = (xeb(i+1,j,k) - x(i,j,k)) / hp;
        }

        hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
        if (levset(i-1,j,k) < Real(0.0)) {
            tmp += x(i-1,j,k) - x(i,j,k);
        } else {
            tmp += (xeb(i-1,j,k) - x(i,j,k)) / hm;
        }

        out = tmp * bx * Real(2.0) / (hp+hm);
        scale = amrex::min(hm, hp);

        hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
        if (levset(i,j+1,k) < Real(0.0)) {
            tmp = x(i,j+1,k) - x(i,j,k);
        } else {
            tmp = (xeb(i,j+1,k) - x(i,j,k)) / hp;
        }

        hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
        if (levset(i,j-1,k) < Real(0.0)) {
            tmp += x(i,j-1,k) - x(i,j,k);
        } else {
            tmp += (xeb(i,j-1,k) - x(i,j,k)) / hm;
        }

        out += tmp * by * Real(2.0) / (hp+hm);
        scale = amrex::min(scale, hm, hp);

        y(i,j,k) = out*scale;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                           Array4<Real const> const& x, Array4<Real const> const& levset,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                           Real xeb, Real bx, Real by) noexcept
{
    mlebndfvlap_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy,
                              [=] (int, int, int) -> Real { return xeb; },
                              bx, by);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                           Array4<Real const> const& x, Array4<Real const> const& levset,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                           Array4<Real const> const& xeb, Real bx, Real by) noexcept
{
    mlebndfvlap_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy,
                              [=] (int i1, int i2, int i3) -> Real {
                                  return xeb(i1,i2,i3); },
                              bx, by);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx (int i, int j, int k, Array4<Real> const& y,
                        Array4<Real const> const& x, Array4<int const> const& dmsk,
                        Real bx, Real by) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        y(i,j,k) = bx * (x(i-1,j,k) + x(i+1,j,k))
            +      by * (x(i,j-1,k) + x(i,j+1,k))
            - (Real(2.0)*(bx+by)) * x(i,j,k);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                          Array4<Real const> const& rhs, Array4<Real const> const& levset,
                          Array4<int const> const& dmsk,
                          Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                          Real bx, Real by, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real tmp0, tmp1;
            Real hp, hm, scale;

            hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
            if (levset(i+1,j,k) < Real(0.0)) { // regular
                tmp0 = Real(-1.0);
                tmp1 = x(i+1,j,k);
            } else {
                tmp0 = Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
            if (levset(i-1,j,k) < Real(0.0)) {
                tmp0 += Real(-1.0);
                tmp1 += x(i-1,j,k);
            } else {
                tmp0 += Real(-1.0) / hm;
            }

            Real gamma = tmp0 * (bx * Real(2.0) / (hp+hm));
            Real rho   = tmp1 * (bx * Real(2.0) / (hp+hm));
            scale = amrex::min(hm, hp);

            hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
            if (levset(i,j+1,k) < Real(0.0)) {
                tmp0 = Real(-1.0);
                tmp1 = x(i,j+1,k);
            } else {
                tmp0 = Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
            if (levset(i,j-1,k) < Real(0.0)) {
                tmp0 += Real(-1.0);
                tmp1 += x(i,j-1,k);
            } else {
                tmp0 += Real(-1.0) / hm;
            }

            gamma += tmp0 * (by * Real(2.0) / (hp+hm));
            rho   += tmp1 * (by * Real(2.0) / (hp+hm));
            scale = amrex::min(scale, hm, hp);

            Real Ax = rho + gamma*x(i,j,k);
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax*scale) * (omega / (gamma*scale));
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_gsrb (int i, int j, int k, Array4<Real> const& x,
                       Array4<Real const> const& rhs, Array4<int const> const& dmsk,
                       Real bx, Real by, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real const xim = x(i-1,j,k);
            Real const xip = x(i+1,j,k);
            Real const xjm = x(i,j-1,k);
            Real const xjp = x(i,j+1,k);
            Real const xcc = x(i,j,k);
            Real const rr  = rhs(i,j,k);
            bool const bad_in = (!(xim == xim) || !(xip == xip) || !(xjm == xjm) ||
                                 !(xjp == xjp) || !(xcc == xcc) || !(rr == rr));
            if (bad_in) {
                AMREX_IF_ON_HOST((
                    std::printf("GSRB2D bad input at (i,j,k)=(%d,%d,%d), rb=%d: "
                                "xim=% .16e xip=% .16e xjm=% .16e xjp=% .16e xcc=% .16e rhs=% .16e "
                                "bx=% .16e by=% .16e dmsk=%d\n",
                                i,j,k,redblack,
                                static_cast<double>(xim), static_cast<double>(xip),
                                static_cast<double>(xjm), static_cast<double>(xjp),
                                static_cast<double>(xcc), static_cast<double>(rr),
                                static_cast<double>(bx), static_cast<double>(by), dmsk(i,j,k));
                ));
            }
            Real gamma = Real(-2.0)*(bx+by);
            Real Ax = bx * (x(i-1,j,k) + x(i+1,j,k))
                +     by * (x(i,j-1,k) + x(i,j+1,k))
                + gamma * x(i,j,k);
            bool const bad_ax = (!(gamma == gamma) || !(Ax == Ax));
            if (bad_ax) {
                AMREX_IF_ON_HOST((
                    std::printf("GSRB2D bad Ax/gamma at (i,j,k)=(%d,%d,%d), rb=%d: "
                                "gamma=% .16e Ax=% .16e rhs=% .16e\n",
                                i,j,k,redblack,
                                static_cast<double>(gamma), static_cast<double>(Ax),
                                static_cast<double>(rr));
                ));
            }
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
        }
    }
}

// RZ

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_rz_eb_doit (int i, int j, int k, Array4<Real> const& y,
                                   Array4<Real const> const& x, Array4<Real const> const& levset,
                                   Array4<int const> const& dmsk,
                                   Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                                   F const& xeb, Real sigr, Real dr, Real dz, Real rlo, Real alpha) noexcept
{
    Real const r = rlo + Real(i) * dr;
    if (dmsk(i,j,k) || (r == Real(0.0) && alpha != Real(0.0))) {
        y(i,j,k) = Real(0.0);
    } else {
        Real tmp;
        Real hp, hm, scale, out;

        if (r == Real(0.0)) {
            if (levset(i+1,j,k) < Real(0.0)) { // regular
                out = Real(4.0) * sigr * (x(i+1,j,k)-x(i,j,k)) / (dr*dr);
                scale = Real(1.0);
            } else {
                hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
                out = Real(4.0) * sigr * (xeb(i+1,j,k)-x(i,j,k)) / (dr*dr*hp*hp);
                scale = hp;
            }
        } else {
            hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
            if (levset(i+1,j,k) < Real(0.0)) { // regular
                tmp = (x(i+1,j,k) - x(i,j,k)) * (r + Real(0.5) * dr);
            } else {
                tmp = (xeb(i+1,j,k) - x(i,j,k)) / hp * (r + Real(0.5) * hp * dr);
            }

            hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
            if (levset(i-1,j,k) < Real(0.0)) {
                tmp += (x(i-1,j,k) - x(i,j,k)) * (r - Real(0.5) * dr);
            } else {
                tmp += (xeb(i-1,j,k) - x(i,j,k)) / hm * (r - Real(0.5) * hm * dr);
            }

            out = tmp * Real(2.0) * sigr / ((hp+hm) * r * dr * dr);
            scale = amrex::min(hm, hp);
        }

        hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
        if (levset(i,j+1,k) < Real(0.0)) {
            tmp = x(i,j+1,k) - x(i,j,k);
        } else {
            tmp = (xeb(i,j+1,k) - x(i,j,k)) / hp;
        }


        hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
        if (levset(i,j-1,k) < Real(0.0)) {
            tmp += x(i,j-1,k) - x(i,j,k);
        } else {
            tmp += (xeb(i,j-1,k) - x(i,j,k)) / hm;
        }

        out += tmp * Real(2.0) / ((hp+hm) * dz * dz);
        scale = amrex::min(scale, hm, hp);

        if (r != Real(0.0)) {
            out -= alpha/(r*r) * x(i,j,k);
        }

        y(i,j,k) = out*scale;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_rz_eb (int i, int j, int k, Array4<Real> const& y,
                              Array4<Real const> const& x, Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                              Real xeb, Real sigr, Real dr, Real dz, Real rlo, Real alpha) noexcept
{
    mlebndfvlap_adotx_rz_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy,
                                 [=] (int, int, int) -> Real { return xeb; },
                                 sigr, dr, dz, rlo, alpha);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_rz_eb (int i, int j, int k, Array4<Real> const& y,
                              Array4<Real const> const& x, Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                              Array4<Real const> const& xeb, Real sigr, Real dr, Real dz, Real rlo,
                              Real alpha) noexcept
{
    mlebndfvlap_adotx_rz_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy,
                                 [=] (int i1, int i2, int i3) -> Real {
                                     return xeb(i1,i2,i3); },
                                 sigr, dr, dz, rlo, alpha);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_rz (int i, int j, int k, Array4<Real> const& y,
                           Array4<Real const> const& x, Array4<int const> const& dmsk,
                           Real sigr, Real dr, Real dz, Real rlo, Real alpha) noexcept
{
    Real const r = rlo + Real(i)*dr;
    if (dmsk(i,j,k) || (r == Real(0.0) && alpha != Real(0.0))) {
        y(i,j,k) = Real(0.0);
    } else {
        Real Ax = (x(i,j-1,k) - Real(2.0)*x(i,j,k) + x(i,j+1,k)) / (dz*dz);
        if (r == Real(0.0)) {
            Ax += Real(4.0) * sigr * (x(i+1,j,k)-x(i,j,k)) / (dr*dr);
        } else {
            Real const rp = r + Real(0.5)*dr;
            Real const rm = r - Real(0.5)*dr;
            Ax += sigr * (rp*x(i+1,j,k) - (rp+rm)*x(i,j,k) + rm*x(i-1,j,k)) / (r*dr*dr);
            Ax -= alpha/(r*r) * x(i,j,k);
        }
        y(i,j,k) = Ax;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_gsrb_rz_eb (int i, int j, int k, Array4<Real> const& x,
                             Array4<Real const> const& rhs, Array4<Real const> const& levset,
                             Array4<int const> const& dmsk,
                             Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                             Real sigr, Real dr, Real dz, Real rlo, int redblack, Real alpha) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        Real const r = rlo + Real(i) * dr;
        if (dmsk(i,j,k) || (r == Real(0.0) && alpha != Real(0.0))) {
            x(i,j,k) = Real(0.);
        } else {
            Real tmp, tmp0;
            Real hp, hm, scale, Ax, gamma;

            if (r == Real(0.0)) {
                if (levset(i+1,j,k) < Real(0.0)) { // regular
                    Ax = (Real(4.0) * sigr / (dr*dr)) * (x(i+1,j,k)-x(i,j,k));
                    gamma = -(Real(4.0) * sigr / (dr*dr));
                    scale = Real(1.0);
                } else {
                    hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
                    gamma = -(Real(4.0) * sigr / (dr*dr*hp*hp));
                    Ax = gamma * x(i,j,k);
                    scale = hp;
                }
            } else {
                hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
                if (levset(i+1,j,k) < Real(0.0)) { // regular
                    tmp = (x(i+1,j,k) - x(i,j,k)) * (r + Real(0.5) * dr);
                    tmp0 = -(r + Real(0.5) * dr);
                } else {
                    tmp0 = Real(-1.0) / hp * (r + Real(0.5) * hp * dr);
                    tmp = tmp0 * x(i,j,k);
                }

                hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
                if (levset(i-1,j,k) < Real(0.0)) {
                    tmp += (x(i-1,j,k) - x(i,j,k)) * (r - Real(0.5) * dr);
                    tmp0 += -(r - Real(0.5) * dr);
                } else {
                    tmp += -x(i,j,k) / hm * (r - Real(0.5) * hm * dr);
                    tmp0 += Real(-1.0) / hm * (r - Real(0.5) * hm * dr);
                }

                Ax = tmp * Real(2.0) * sigr / ((hp+hm) * r * dr * dr);
                gamma = tmp0 * Real(2.0) * sigr / ((hp+hm) * r * dr * dr);
                scale = amrex::min(hm, hp);
            }

            hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
            if (levset(i,j+1,k) < Real(0.0)) {
                tmp = x(i,j+1,k) - x(i,j,k);
                tmp0 = Real(-1.0);
            } else {
                tmp0 = Real(-1.0) / hp;
                tmp = tmp0 * x(i,j,k);
            }

            hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
            if (levset(i,j-1,k) < Real(0.0)) {
                tmp += x(i,j-1,k) - x(i,j,k);
                tmp0 += Real(-1.0);
            } else {
                tmp += -x(i,j,k) / hm;
                tmp0 += Real(-1.0) / hm;
            }

            Ax += tmp * Real(2.0) / ((hp+hm) * dz * dz);
            gamma += tmp0 * Real(2.0) / ((hp+hm) * dz * dz);
            scale = amrex::min(scale, hm, hp);

            if (r != Real(0.0)) {
                Ax -= alpha/(r*r) * x(i,j,k);
                gamma -= alpha/(r*r);
            }

            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax*scale) * (omega / (gamma*scale));
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_gsrb_rz (int i, int j, int k, Array4<Real> const& x,
                          Array4<Real const> const& rhs, Array4<int const> const& dmsk,
                          Real sigr, Real dr, Real dz, Real rlo, int redblack, Real alpha) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        Real const r = rlo + Real(i)*dr;
        if (dmsk(i,j,k) || (r == Real(0.0) && alpha != Real(0.0))) {
            x(i,j,k) = Real(0.);
        } else {
            Real Ax = (x(i,j-1,k) - Real(2.0)*x(i,j,k) + x(i,j+1,k)) / (dz*dz);
            Real gamma = -Real(2.0) / (dz*dz);
            if (r == Real(0.0)) {
                Ax += (Real(4.0)*sigr/(dr*dr)) * (x(i+1,j,k)-x(i,j,k));
                gamma += -(Real(4.0)*sigr/(dr*dr));
            } else {
                Real const rp = r + Real(0.5)*dr;
                Real const rm = r - Real(0.5)*dr;
                Ax += sigr*(rp*x(i+1,j,k) - (rp+rm)*x(i,j,k) + rm*x(i-1,j,k)) / (r*dr*dr);
                gamma += -sigr*(rp+rm) / (r*dr*dr);
                Ax -= alpha/(r*r) * x(i,j,k);
                gamma -= alpha/(r*r);
            }
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
        }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx (int i, int j, int k, Array4<Real> const& y,
                            Array4<Real const> const& x,
                            Array4<int const> const& dmsk,
                            Array4<Real const> const& sig,
                            Real bx, Real by) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real sigxm = Real(0.5)*(sig(i-1,j-1,k)+sig(i-1,j  ,k));
        Real sigxp = Real(0.5)*(sig(i  ,j-1,k)+sig(i  ,j  ,k));
        Real sigym = Real(0.5)*(sig(i-1,j-1,k)+sig(i  ,j-1,k));
        Real sigyp = Real(0.5)*(sig(i-1,j  ,k)+sig(i  ,j  ,k));
        y(i,j,k) = bx * (sigxm*x(i-1,j,k) + sigxp*x(i+1,j,k))
            +      by * (sigym*x(i,j-1,k) + sigyp*x(i,j+1,k))
            - (bx*(sigxm+sigxp) + by*(sigym+sigyp)) * x(i,j,k);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_gsrb (int i, int j, int k, Array4<Real> const& x,
                           Array4<Real const> const& rhs,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& sig,
                           Real bx, Real by, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real sigxm = Real(0.5)*(sig(i-1,j-1,k)+sig(i-1,j  ,k));
            Real sigxp = Real(0.5)*(sig(i  ,j-1,k)+sig(i  ,j  ,k));
            Real sigym = Real(0.5)*(sig(i-1,j-1,k)+sig(i  ,j-1,k));
            Real sigyp = Real(0.5)*(sig(i-1,j  ,k)+sig(i  ,j  ,k));
            Real gamma = -(bx*(sigxm+sigxp) + by*(sigym+sigyp));
            Real Ax = bx * (sigxm*x(i-1,j,k) + sigxp*x(i+1,j,k))
                +     by * (sigym*x(i,j-1,k) + sigyp*x(i,j+1,k))
                + gamma * x(i,j,k);
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
        }
    }
}

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb_doit (int i, int j, int k, Array4<Real> const& y,
                                    Array4<Real const> const& x, Array4<Real const> const& levset,
                                    Array4<int const> const& dmsk,
                                    Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                                    Array4<Real const> const& sig, Array4<Real const> const& vfrc,
                                    F const& xeb, Real bx, Real by) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real tmp, sigma;
        Real hp, hm, scale, out;

        sigma = (sig(i,j-1,k)*vfrc(i,j-1,k) + sig(i,j,k)*vfrc(i,j,k))
            /  (vfrc(i,j-1,k)              + vfrc(i,j,k));
        hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
        if (levset(i+1,j,k) < Real(0.0)) {
            tmp = sigma*(x(i+1,j,k) - x(i,j,k));
        } else {
            tmp = sigma*((xeb(i+1,j,k) - x(i,j,k)) / hp);
        }

        sigma = (sig(i-1,j-1,k)*vfrc(i-1,j-1,k) + sig(i-1,j,k)*vfrc(i-1,j,k))
            /  (vfrc(i-1,j-1,k)                + vfrc(i-1,j,k));
        hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
        if (levset(i-1,j,k) < Real(0.0)) {
            tmp += sigma*(x(i-1,j,k) - x(i,j,k));
        } else {
            tmp += sigma*((xeb(i-1,j,k) - x(i,j,k)) / hm);
        }

        out = tmp * bx * Real(2.0) / (hp+hm);
        scale = amrex::min(hm, hp);

        sigma = (sig(i-1,j,k)*vfrc(i-1,j,k) + sig(i,j,k)*vfrc(i,j,k))
            /  (vfrc(i-1,j,k)              + vfrc(i,j,k));
        hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
        if (levset(i,j+1,k) < Real(0.0)) {
            tmp = sigma*(x(i,j+1,k) - x(i,j,k));
        } else {
            tmp = sigma*((xeb(i,j+1,k) - x(i,j,k)) / hp);
        }

        sigma = (sig(i-1,j-1,k)*vfrc(i-1,j-1,k) + sig(i,j-1,k)*vfrc(i,j-1,k))
            /  (vfrc(i-1,j-1,k)                + vfrc(i,j-1,k));
        hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
        if (levset(i,j-1,k) < Real(0.0)) {
            tmp += sigma*(x(i,j-1,k) - x(i,j,k));
        } else {
            tmp += sigma*((xeb(i,j-1,k) - x(i,j,k)) / hm);
        }

        out += tmp * by * Real(2.0) / (hp+hm);
        scale = amrex::min(scale, hm, hp);

        y(i,j,k) = out*scale;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x, Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                               Array4<Real const> const& sig, Array4<Real const> const& vfrc,
                               Real xeb, Real bx, Real by) noexcept
{
    mlebndfvlap_sig_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, sig, vfrc,
                                  [=] (int, int, int) -> Real { return xeb; },
                                  bx, by);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x, Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                               Array4<Real const> const& sig, Array4<Real const> const& vfrc,
                               Array4<Real const> const& xeb, Real bx, Real by) noexcept
{
    mlebndfvlap_sig_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, sig, vfrc,
                                  [=] (int i1, int i2, int i3) -> Real {
                                      return xeb(i1,i2,i3); },
                                  bx, by);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                              Array4<Real const> const& rhs,
                              Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& ecx,
                              Array4<Real const> const& ecy,
                              Array4<Real const> const& sig,
                              Array4<Real const> const& vfrc,
                              Real bx, Real by, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real tmp0, tmp1, sigma;
            Real hp, hm, scale;

            sigma = (sig(i,j-1,k)*vfrc(i,j-1,k) + sig(i,j,k)*vfrc(i,j,k))
                /  (vfrc(i,j-1,k)              + vfrc(i,j,k));
            hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
            if (levset(i+1,j,k) < Real(0.0)) { // regular
                tmp0 = sigma*Real(-1.0);
                tmp1 = sigma*x(i+1,j,k);
            } else {
                tmp0 = sigma*Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            sigma = (sig(i-1,j-1,k)*vfrc(i-1,j-1,k) + sig(i-1,j,k)*vfrc(i-1,j,k))
                /  (vfrc(i-1,j-1,k)                + vfrc(i-1,j,k));
            hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
            if (levset(i-1,j,k) < Real(0.0)) {
                tmp0 += sigma*Real(-1.0);
                tmp1 += sigma*x(i-1,j,k);
            } else {
                tmp0 += sigma*Real(-1.0) / hm;
            }

            Real gamma = tmp0 * (bx * Real(2.0) / (hp+hm));
            Real rho   = tmp1 * (bx * Real(2.0) / (hp+hm));
            scale = amrex::min(hm, hp);

            sigma = (sig(i-1,j,k)*vfrc(i-1,j,k) + sig(i,j,k)*vfrc(i,j,k))
                /  (vfrc(i-1,j,k)              + vfrc(i,j,k));
            hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
            if (levset(i,j+1,k) < Real(0.0)) {
                tmp0 = sigma*Real(-1.0);
                tmp1 = sigma*x(i,j+1,k);
            } else {
                tmp0 = sigma*Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            sigma = (sig(i-1,j-1,k)*vfrc(i-1,j-1,k) + sig(i,j-1,k)*vfrc(i,j-1,k))
                /  (vfrc(i-1,j-1,k)                + vfrc(i,j-1,k));
            hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
            if (levset(i,j-1,k) < Real(0.0)) {
                tmp0 += sigma*Real(-1.0);
                tmp1 += sigma*x(i,j-1,k);
            } else {
                tmp0 += sigma*Real(-1.0) / hm;
            }

            gamma += tmp0 * (by * Real(2.0) / (hp+hm));
            rho   += tmp1 * (by * Real(2.0) / (hp+hm));
            scale = amrex::min(scale, hm, hp);

            Real Ax = rho + gamma*x(i,j,k);
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax*scale) * (omega / (gamma*scale));
        }
    }
}

}

#endif
