#ifndef AMREX_MLEBNODEFVLAP_3D_K_H_
#define AMREX_MLEBNODEFVLAP_3D_K_H_

namespace amrex {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_scale_rhs (int i, int j, int k, Array4<Real> const& rhs,
                            Array4<int const> const& dmsk, Array4<Real const> const& ecx,
                            Array4<Real const> const& ecy, Array4<Real const> const& ecz) noexcept
{
    if (!dmsk(i,j,k)) {
        Real hmx = (ecx(i-1,j  ,k  ) == Real(1.)) ? Real(1.) : Real(1.) - Real(2.)*ecx(i-1,j  ,k  );
        Real hpx = (ecx(i  ,j  ,k  ) == Real(1.)) ? Real(1.) : Real(1.) + Real(2.)*ecx(i  ,j  ,k  );
        Real hmy = (ecy(i  ,j-1,k  ) == Real(1.)) ? Real(1.) : Real(1.) - Real(2.)*ecy(i  ,j-1,k  );
        Real hpy = (ecy(i  ,j  ,k  ) == Real(1.)) ? Real(1.) : Real(1.) + Real(2.)*ecy(i  ,j  ,k  );
        Real hmz = (ecz(i  ,j  ,k-1) == Real(1.)) ? Real(1.) : Real(1.) - Real(2.)*ecz(i  ,j  ,k-1);
        Real hpz = (ecz(i  ,j  ,k  ) == Real(1.)) ? Real(1.) : Real(1.) + Real(2.)*ecz(i  ,j  ,k  );
        Real const s = amrex::min(hmx,hpx,hmy,hpy,hmz,hpz);
        rhs(i,j,k) *= s;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_restriction (int i, int j, int k, Array4<Real> const& crse,
                                  Array4<Real const> const& fine, Array4<int const> const& msk,
                                  Array4<Real const> const& fgeom) noexcept
{
    int const ii = i*2;
    int const jj = j*2;
    int const kk = k*2;
    if (msk(ii,jj,kk)) {
        crse(i,j,k) = Real(0.0);
        return;
    }

    Real wsum = Real(0.0);
    Real asum = Real(0.0);
    for (int dk = -1; dk <= 1; ++dk) {
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                int const ifi = ii + di;
                int const jfi = jj + dj;
                int const kfi = kk + dk;
                if (msk(ifi,jfi,kfi) < 0) { continue; }
                Real const vf = amrex::max(fgeom(ifi,jfi,kfi,0), Real(0.0));
                if (vf <= Real(0.0)) { continue; }
                Real const wf = Real((2-amrex::Math::abs(di))*(2-amrex::Math::abs(dj))*(2-amrex::Math::abs(dk))) * vf;
                asum += wf * fine(ifi,jfi,kfi);
                wsum += wf;
            }
        }
    }
    crse(i,j,k) = (wsum > Real(0.0)) ? (asum/wsum) : Real(0.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_semi_restriction (int i, int j, int k, Array4<Real> const& crse,
                                       Array4<Real const> const& fine, Array4<int const> const& msk,
                                       Array4<Real const> const& fgeom, int idir) noexcept
{
    if (idir == 2) {
        int const ii = i*2;
        int const jj = j*2;
        int const kk = k;
        if (msk(ii,jj,kk)) { crse(i,j,k) = Real(0.0); return; }
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int dj = -1; dj <= 1; ++dj) {
            for (int di = -1; di <= 1; ++di) {
                int const ifi = ii + di;
                int const jfi = jj + dj;
                if (msk(ifi,jfi,kk) < 0) { continue; }
                Real const vf = amrex::max(fgeom(ifi,jfi,kk,0), Real(0.0));
                if (vf <= Real(0.0)) { continue; }
                Real const wf = Real((2-amrex::Math::abs(di))*(2-amrex::Math::abs(dj))) * vf;
                asum += wf * fine(ifi,jfi,kk);
                wsum += wf;
            }
        }
        crse(i,j,k) = (wsum > Real(0.0)) ? (asum/wsum) : Real(0.0);
    } else if (idir == 1) {
        int const ii = i*2;
        int const jj = j;
        int const kk = k*2;
        if (msk(ii,jj,kk)) { crse(i,j,k) = Real(0.0); return; }
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int dk = -1; dk <= 1; ++dk) {
            for (int di = -1; di <= 1; ++di) {
                int const ifi = ii + di;
                int const kfi = kk + dk;
                if (msk(ifi,jj,kfi) < 0) { continue; }
                Real const vf = amrex::max(fgeom(ifi,jj,kfi,0), Real(0.0));
                if (vf <= Real(0.0)) { continue; }
                Real const wf = Real((2-amrex::Math::abs(di))*(2-amrex::Math::abs(dk))) * vf;
                asum += wf * fine(ifi,jj,kfi);
                wsum += wf;
            }
        }
        crse(i,j,k) = (wsum > Real(0.0)) ? (asum/wsum) : Real(0.0);
    } else if (idir == 0) {
        int const ii = i;
        int const jj = j*2;
        int const kk = k*2;
        if (msk(ii,jj,kk)) { crse(i,j,k) = Real(0.0); return; }
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int dk = -1; dk <= 1; ++dk) {
            for (int dj = -1; dj <= 1; ++dj) {
                int const jfi = jj + dj;
                int const kfi = kk + dk;
                if (msk(ii,jfi,kfi) < 0) { continue; }
                Real const vf = amrex::max(fgeom(ii,jfi,kfi,0), Real(0.0));
                if (vf <= Real(0.0)) { continue; }
                Real const wf = Real((2-amrex::Math::abs(dj))*(2-amrex::Math::abs(dk))) * vf;
                asum += wf * fine(ii,jfi,kfi);
                wsum += wf;
            }
        }
        crse(i,j,k) = (wsum > Real(0.0)) ? (asum/wsum) : Real(0.0);
    } else {
        crse(i,j,k) = Real(0.0);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_interpadd (int i, int j, int k, Array4<Real> const& fine,
                                Array4<Real const> const& crse, Array4<int const> const& msk,
                                Array4<Real const> const& cgeom) noexcept
{
    if (msk(i,j,k)) { return; }
    int const ic = amrex::coarsen(i,2);
    int const jc = amrex::coarsen(j,2);
    int const kc = amrex::coarsen(k,2);
    bool const iodd = (ic*2 != i);
    bool const jodd = (jc*2 != j);
    bool const kodd = (kc*2 != k);

    Real wx[2] = {Real(1.0), Real(0.0)};
    Real wy[2] = {Real(1.0), Real(0.0)};
    Real wz[2] = {Real(1.0), Real(0.0)};
    int nx = 1, ny = 1, nz = 1;
    if (iodd) { wx[0] = Real(0.5); wx[1] = Real(0.5); nx = 2; }
    if (jodd) { wy[0] = Real(0.5); wy[1] = Real(0.5); ny = 2; }
    if (kodd) { wz[0] = Real(0.5); wz[1] = Real(0.5); nz = 2; }

    Real wsum = Real(0.0), asum = Real(0.0);
    for (int oz = 0; oz < nz; ++oz) {
        for (int oy = 0; oy < ny; ++oy) {
            for (int ox = 0; ox < nx; ++ox) {
                int const icn = ic + ox;
                int const jcn = jc + oy;
                int const kcn = kc + oz;
                Real const vc = amrex::max(cgeom(icn,jcn,kcn,0), Real(0.0));
                if (vc <= Real(0.0)) { continue; }
                Real const w = wx[ox] * wy[oy] * wz[oz] * vc;
                asum += w * crse(icn,jcn,kcn);
                wsum += w;
            }
        }
    }
    if (wsum > Real(0.0)) {
        fine(i,j,k) += asum / wsum;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_fvm_semi_interpadd (int i, int j, int k, Array4<Real> const& fine,
                                     Array4<Real const> const& crse, Array4<int const> const& msk,
                                     Array4<Real const> const& cgeom, int semi_dir) noexcept
{
    if (msk(i,j,k)) { return; }

    if (semi_dir == 0) {
        int const jc = amrex::coarsen(j,2);
        int const kc = amrex::coarsen(k,2);
        bool const jodd = (jc*2 != j);
        bool const kodd = (kc*2 != k);
        if (!jodd && !kodd) { fine(i,j,k) += crse(i,jc,kc); return; }
        Real wy[2] = {jodd ? Real(0.5) : Real(1.0), jodd ? Real(0.5) : Real(0.0)};
        Real wz[2] = {kodd ? Real(0.5) : Real(1.0), kodd ? Real(0.5) : Real(0.0)};
        int ny = jodd ? 2 : 1;
        int nz = kodd ? 2 : 1;
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int oz = 0; oz < nz; ++oz) for (int oy = 0; oy < ny; ++oy) {
            Real vc = amrex::max(cgeom(i,jc+oy,kc+oz,0), Real(0.0));
            if (vc <= Real(0.0)) { continue; }
            Real w = wy[oy]*wz[oz]*vc;
            asum += w * crse(i,jc+oy,kc+oz);
            wsum += w;
        }
        if (wsum > Real(0.0)) { fine(i,j,k) += asum/wsum; }
    } else if (semi_dir == 1) {
        int const ic = amrex::coarsen(i,2);
        int const kc = amrex::coarsen(k,2);
        bool const iodd = (ic*2 != i);
        bool const kodd = (kc*2 != k);
        if (!iodd && !kodd) { fine(i,j,k) += crse(ic,j,kc); return; }
        Real wx[2] = {iodd ? Real(0.5) : Real(1.0), iodd ? Real(0.5) : Real(0.0)};
        Real wz[2] = {kodd ? Real(0.5) : Real(1.0), kodd ? Real(0.5) : Real(0.0)};
        int nx = iodd ? 2 : 1;
        int nz = kodd ? 2 : 1;
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int oz = 0; oz < nz; ++oz) for (int ox = 0; ox < nx; ++ox) {
            Real vc = amrex::max(cgeom(ic+ox,j,kc+oz,0), Real(0.0));
            if (vc <= Real(0.0)) { continue; }
            Real w = wx[ox]*wz[oz]*vc;
            asum += w * crse(ic+ox,j,kc+oz);
            wsum += w;
        }
        if (wsum > Real(0.0)) { fine(i,j,k) += asum/wsum; }
    } else {
        int const ic = amrex::coarsen(i,2);
        int const jc = amrex::coarsen(j,2);
        bool const iodd = (ic*2 != i);
        bool const jodd = (jc*2 != j);
        if (!iodd && !jodd) { fine(i,j,k) += crse(ic,jc,k); return; }
        Real wx[2] = {iodd ? Real(0.5) : Real(1.0), iodd ? Real(0.5) : Real(0.0)};
        Real wy[2] = {jodd ? Real(0.5) : Real(1.0), jodd ? Real(0.5) : Real(0.0)};
        int nx = iodd ? 2 : 1;
        int ny = jodd ? 2 : 1;
        Real wsum = Real(0.0), asum = Real(0.0);
        for (int oy = 0; oy < ny; ++oy) for (int ox = 0; ox < nx; ++ox) {
            Real vc = amrex::max(cgeom(ic+ox,jc+oy,k,0), Real(0.0));
            if (vc <= Real(0.0)) { continue; }
            Real w = wx[ox]*wy[oy]*vc;
            asum += w * crse(ic+ox,jc+oy,k);
            wsum += w;
        }
        if (wsum > Real(0.0)) { fine(i,j,k) += asum/wsum; }
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
mlebndfvlap_physbc_rhscoef_3d_ebfvm (int face_comp, int i, int j, int k,
                                     Array4<int const> const& dmsk,
                                     Array4<Real const> const& levset,
                                     Array4<Real const> const& geom,
                                     Real sigma_dim) noexcept
{
    if (dmsk(i,j,k) != 0 || levset(i,j,k) > Real(0.0) || geom(i,j,k,0) <= Real(0.0)) {
        return Real(0.0);
    }
    return sigma_dim * geom(i,j,k,face_comp) / geom(i,j,k,0);
}

#ifdef AMREX_USE_EB
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int mlebndfvlap_eb_w_trilinear_masked_3d (Real fx, Real fy, Real fz,
                                          int const valid[8], Real w[8]) noexcept
{
    Real w0[8] = {
        (Real(1.0)-fx)*(Real(1.0)-fy)*(Real(1.0)-fz),
        fx*(Real(1.0)-fy)*(Real(1.0)-fz),
        (Real(1.0)-fx)*fy*(Real(1.0)-fz),
        fx*fy*(Real(1.0)-fz),
        (Real(1.0)-fx)*(Real(1.0)-fy)*fz,
        fx*(Real(1.0)-fy)*fz,
        (Real(1.0)-fx)*fy*fz,
        fx*fy*fz
    };
    Real sw = Real(0.0);
    for (int n = 0; n < 8; ++n) {
        w[n] = valid[n] ? amrex::max(w0[n], Real(0.0)) : Real(0.0);
        sw += w[n];
    }
    if (sw <= Real(0.0)) {
        for (int n = 0; n < 8; ++n) { w[n] = Real(0.0); }
        return 0;
    }
    Real inv = Real(1.0) / sw;
    for (int n = 0; n < 8; ++n) { w[n] *= inv; }
    return 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool mlebndfvlap_eb_solve_small4_3d (int n, Real a[4][4], Real b[4], Real x[4]) noexcept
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
int mlebndfvlap_eb_w_constrained_3d (Real fx, Real fy, Real fz,
                                     int const valid_in[8], Real w[8]) noexcept
{
    constexpr int xi[8] = {0,1,0,1,0,1,0,1};
    constexpr int yi[8] = {0,0,1,1,0,0,1,1};
    constexpr int zi[8] = {0,0,0,0,1,1,1,1};
    Real w0[8] = {
        (Real(1.0)-fx)*(Real(1.0)-fy)*(Real(1.0)-fz),
        fx*(Real(1.0)-fy)*(Real(1.0)-fz),
        (Real(1.0)-fx)*fy*(Real(1.0)-fz),
        fx*fy*(Real(1.0)-fz),
        (Real(1.0)-fx)*(Real(1.0)-fy)*fz,
        fx*(Real(1.0)-fy)*fz,
        (Real(1.0)-fx)*fy*fz,
        fx*fy*fz
    };
    int active[8];
    for (int n = 0; n < 8; ++n) { active[n] = valid_in[n]; }

    for (int it = 0; it < 8; ++it) {
        int m = 0;
        for (int n = 0; n < 8; ++n) { m += active[n]; }
        if (m == 0) { break; }

        bool use_x = false;
        bool use_y = false;
        bool use_z = false;
        int xmin = 1, xmax = 0, ymin = 1, ymax = 0, zmin = 1, zmax = 0;
        for (int n = 0; n < 8; ++n) {
            if (active[n]) {
                xmin = amrex::min(xmin, xi[n]); xmax = amrex::max(xmax, xi[n]);
                ymin = amrex::min(ymin, yi[n]); ymax = amrex::max(ymax, yi[n]);
                zmin = amrex::min(zmin, zi[n]); zmax = amrex::max(zmax, zi[n]);
            }
        }
        if (m >= 2 && xmax > xmin) { use_x = true; }
        if (m >= 2 && ymax > ymin) { use_y = true; }
        if (m >= 2 && zmax > zmin) { use_z = true; }

        int q = 1 + (use_x ? 1 : 0) + (use_y ? 1 : 0) + (use_z ? 1 : 0);
        if (q > m && use_z) { use_z = false; --q; }
        if (q > m && use_y) { use_y = false; --q; }
        if (q > m && use_x) { use_x = false; --q; }

        Real A[4][8] = {{Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0),Real(0.0)}};
        Real b[4] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        int r = 0;
        for (int n = 0; n < 8; ++n) { A[r][n] = active[n] ? Real(1.0) : Real(0.0); }
        b[r] = Real(1.0); ++r;
        if (use_x) { for (int n = 0; n < 8; ++n) { A[r][n] = active[n] ? Real(xi[n]) : Real(0.0); } b[r] = fx; ++r; }
        if (use_y) { for (int n = 0; n < 8; ++n) { A[r][n] = active[n] ? Real(yi[n]) : Real(0.0); } b[r] = fy; ++r; }
        if (use_z) { for (int n = 0; n < 8; ++n) { A[r][n] = active[n] ? Real(zi[n]) : Real(0.0); } b[r] = fz; ++r; }

        Real rhs[4] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        for (int rr = 0; rr < q; ++rr) {
            Real aw0 = Real(0.0);
            for (int n = 0; n < 8; ++n) { aw0 += A[rr][n] * (active[n] ? w0[n] : Real(0.0)); }
            rhs[rr] = b[rr] - aw0;
        }

        Real M[4][4] = {{Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0)},
                        {Real(0.0),Real(0.0),Real(0.0),Real(0.0)}};
        for (int rr = 0; rr < q; ++rr) {
            for (int cc = 0; cc < q; ++cc) {
                Real s = Real(0.0);
                for (int n = 0; n < 8; ++n) { s += A[rr][n] * A[cc][n]; }
                M[rr][cc] = s;
            }
        }

        Real lambda[4] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        if (!mlebndfvlap_eb_solve_small4_3d(q, M, rhs, lambda)) { break; }

        Real wtmp[8] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0),
                        Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
        bool has_negative = false;
        for (int n = 0; n < 8; ++n) {
            if (!active[n]) { continue; }
            Real corr = Real(0.0);
            for (int rr = 0; rr < q; ++rr) { corr += A[rr][n] * lambda[rr]; }
            wtmp[n] = w0[n] + corr;
            if (wtmp[n] < Real(-1.0e-14)) { has_negative = true; }
        }

        if (!has_negative) {
            Real sw = Real(0.0);
            for (int n = 0; n < 8; ++n) {
                w[n] = active[n] ? amrex::max(wtmp[n], Real(0.0)) : Real(0.0);
                sw += w[n];
            }
            if (sw > Real(0.0)) {
                Real inv = Real(1.0) / sw;
                for (int n = 0; n < 8; ++n) { w[n] *= inv; }
                return 1;
            }
            break;
        }
        for (int n = 0; n < 8; ++n) {
            if (active[n] && wtmp[n] < Real(-1.0e-14)) { active[n] = 0; }
        }
    }

    return mlebndfvlap_eb_w_trilinear_masked_3d(fx, fy, fz, valid_in, w);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int mlebndfvlap_eb_w_aeb_3d (int const valid[8], Real const aeb_node[8], Real w[8]) noexcept
{
    Real sw = Real(0.0);
    for (int n = 0; n < 8; ++n) {
        w[n] = valid[n] ? amrex::max(aeb_node[n], Real(0.0)) : Real(0.0);
        sw += w[n];
    }
    if (sw <= Real(0.0)) {
        for (int n = 0; n < 8; ++n) { w[n] = Real(0.0); }
        return 0;
    }
    Real inv = Real(1.0) / sw;
    for (int n = 0; n < 8; ++n) { w[n] *= inv; }
    return 1;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_eb_inhom_neu_inject_3d (
    int i, int j, int k,
    Array4<Real> const& ebinc_arr,
    Array4<Real const> const& gn_arr,
    Array4<Real const> const& ba_arr,
    Array4<Real const> const& bc_arr,
    Array4<Real const> const& bn_arr,
    Array4<EBCellFlag const> const& flg_arr,
    Array4<int const> const& dmsk_arr,
    Array4<Real const> const& geom_arr, int have_geom,
    int use_eb_fvm, int redist_mode,
    Real sigma_eb, int len_mode, Real flux_scale,
    Real dx, Real dy, Real dz, Real node_vol,
    int nd_lo_x, int nd_hi_x, int nd_lo_y, int nd_hi_y, int nd_lo_z, int nd_hi_z,
    int ndfab_lo_x, int ndfab_hi_x, int ndfab_lo_y, int ndfab_hi_y, int ndfab_lo_z, int ndfab_hi_z) noexcept
{
    if (!flg_arr(i,j,k).isSingleValued()) { return; }
    Real ba = ba_arr(i,j,k);
    if (ba <= Real(0.0)) { return; }

    Real gn = gn_arr(i,j,k,0);
    Real len_scale = Real(1.0);
    if (len_mode == 0) {
        len_scale = (dx*dy + dy*dz + dz*dx) / Real(3.0);
    } else if (len_mode == 1) {
        Real nx = bn_arr(i,j,k,0);
        Real ny = bn_arr(i,j,k,1);
        Real nz = bn_arr(i,j,k,2);
        len_scale = std::sqrt(amrex::Math::powi<2>(dy*dz*nx) +
                              amrex::Math::powi<2>(dx*dz*ny) +
                              amrex::Math::powi<2>(dx*dy*nz));
    }
    Real qtot = -sigma_eb * gn * ba * len_scale * flux_scale;
    if (qtot == Real(0.0)) { return; }

    int ni[8] = {i, i+1, i, i+1, i, i+1, i, i+1};
    int nj[8] = {j, j, j+1, j+1, j, j, j+1, j+1};
    int nk[8] = {k, k, k, k, k+1, k+1, k+1, k+1};
    Real cx = Real(i) + Real(0.5) + bc_arr(i,j,k,0);
    Real cy = Real(j) + Real(0.5) + bc_arr(i,j,k,1);
    Real cz = Real(k) + Real(0.5) + bc_arr(i,j,k,2);
    Real fx = amrex::max(Real(0.0), amrex::min(Real(1.0), cx-Real(i)));
    Real fy = amrex::max(Real(0.0), amrex::min(Real(1.0), cy-Real(j)));
    Real fz = amrex::max(Real(0.0), amrex::min(Real(1.0), cz-Real(k)));
    Real w[8];
    int valid[8];
    for (int n = 0; n < 8; ++n) {
        int ii = ni[n], jj = nj[n], kk = nk[n];
        bool in_nd = (ii >= nd_lo_x && ii <= nd_hi_x &&
                      jj >= nd_lo_y && jj <= nd_hi_y &&
                      kk >= nd_lo_z && kk <= nd_hi_z);
        bool in_fab = (ii >= ndfab_lo_x && ii <= ndfab_hi_x &&
                       jj >= ndfab_lo_y && jj <= ndfab_hi_y &&
                       kk >= ndfab_lo_z && kk <= ndfab_hi_z);
        // Redistribute EB flux only onto active unknown nodes with positive
        // control-volume measure. Otherwise normalization can include nodes
        // that are later skipped, losing total injected flux.
        bool ok_target = in_nd && in_fab && (dmsk_arr(ii,jj,kk) == 0);
        if (ok_target && have_geom) {
            ok_target = (geom_arr(ii,jj,kk,0) > Real(0.0));
        }
        valid[n] = ok_target ? 1 : 0;
    }

    int ok = 0;
    if (use_eb_fvm) {
        if (redist_mode == 2 && have_geom) {
            Real aeb_node[8];
            for (int n = 0; n < 8; ++n) {
                aeb_node[n] = geom_arr(ni[n],nj[n],nk[n],7);
            }
            ok = mlebndfvlap_eb_w_aeb_3d(valid, aeb_node, w);
        } else {
            ok = (redist_mode == 0)
                ? mlebndfvlap_eb_w_trilinear_masked_3d(fx, fy, fz, valid, w)
                : mlebndfvlap_eb_w_constrained_3d(fx, fy, fz, valid, w);
        }
    } else {
        ok = mlebndfvlap_eb_w_trilinear_masked_3d(fx, fy, fz, valid, w);
    }
    if (!ok) { return; }

    // Enforce conservative redistribution on accepted target set.
    Real wsum = Real(0.0);
    for (int n = 0; n < 8; ++n) {
        if (w[n] > Real(0.0)) { wsum += w[n]; }
    }
    if (wsum <= Real(0.0)) { return; }
    Real inv_wsum = Real(1.0) / wsum;
    for (int n = 0; n < 8; ++n) {
        w[n] = (w[n] > Real(0.0)) ? (w[n] * inv_wsum) : Real(0.0);
    }

    for (int n = 0; n < 8; ++n) {
        if (w[n] <= Real(0.0)) { continue; }
        int ii = ni[n], jj = nj[n], kk = nk[n];
        if (dmsk_arr(ii,jj,kk) != 0) { continue; }
        Real Vi = have_geom ? geom_arr(ii,jj,kk,0) : node_vol;
        if (Vi > Real(0.0)) {
            Real contrib = (qtot * w[n]) / Vi;
            Gpu::Atomic::AddNoRet(&ebinc_arr(ii,jj,kk), contrib);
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
                                Array4<Real const> const& ecz, F const& xeb,
                                Real bx, Real by, Real bz) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real tmp;
        Real hp, hm, scale, out;

        hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
        if (levset(i+1,j,k) < Real(0.0)) { // regular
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

        hp = (ecz(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.0)*ecz(i,j,k));
        if (levset(i,j,k+1) < Real(0.0)) {
            tmp = x(i,j,k+1) - x(i,j,k);
        } else {
            tmp = (xeb(i,j,k+1) - x(i,j,k)) / hp;
        }

        hm = (ecz(i,j,k-1) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecz(i,j,k-1));
        if (levset(i,j,k-1) < Real(0.0)) {
            tmp += x(i,j,k-1) - x(i,j,k);
        } else {
            tmp += (xeb(i,j,k-1) - x(i,j,k)) / hm;
        }

        out += tmp * bz * Real(2.0) / (hp+hm);
        scale = amrex::min(scale, hm, hp);

        y(i,j,k) = out*scale;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                           Array4<Real const> const& x, Array4<Real const> const& levset,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                           Array4<Real const> const& ecz, Real xeb,
                           Real bx, Real by, Real bz) noexcept
{
    mlebndfvlap_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, ecz,
                              [=] (int, int, int) -> Real { return xeb; },
                              bx, by, bz);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                           Array4<Real const> const& x, Array4<Real const> const& levset,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                           Array4<Real const> const& ecz, Array4<Real const> const& xeb,
                           Real bx, Real by, Real bz) noexcept
{
    mlebndfvlap_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, ecz,
                              [=] (int i1, int i2, int i3) -> Real {
                                  return xeb(i1,i2,i3); },
                              bx, by, bz);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_adotx (int i, int j, int k, Array4<Real> const& y,
                        Array4<Real const> const& x, Array4<int const> const& dmsk,
                        Real bx, Real by, Real bz) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        y(i,j,k) = bx * (x(i-1,j,k) + x(i+1,j,k))
            +      by * (x(i,j-1,k) + x(i,j+1,k))
            +      bz * (x(i,j,k-1) + x(i,j,k+1))
            - (Real(2.0)*(bx+by+bz)) * x(i,j,k);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                          Array4<Real const> const& rhs, Array4<Real const> const& levset,
                          Array4<int const> const& dmsk,
                          Array4<Real const> const& ecx, Array4<Real const> const& ecy,
                          Array4<Real const> const& ecz, Real bx, Real by, Real bz,
                          int redblack) noexcept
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

            hp = (ecz(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.0)*ecz(i,j,k));
            if (levset(i,j,k+1) < Real(0.0)) {
                tmp0 = Real(-1.0);
                tmp1 = x(i,j,k+1);
            } else {
                tmp0 = Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            hm = (ecz(i,j,k-1) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecz(i,j,k-1));
            if (levset(i,j,k-1) < Real(0.0)) {
                tmp0 += Real(-1.0);
                tmp1 += x(i,j,k-1);
            } else {
                tmp0 += Real(-1.0) / hm;
            }

            gamma += tmp0 * (bz * Real(2.0) / (hp+hm));
            rho   += tmp1 * (bz * Real(2.0) / (hp+hm));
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
                       Real bx, Real by, Real bz, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real gamma = Real(-2.0)*(bx+by+bz);
            Real Ax = bx * (x(i-1,j,k) + x(i+1,j,k))
                +     by * (x(i,j-1,k) + x(i,j+1,k))
                +     bz * (x(i,j,k-1) + x(i,j,k+1))
                + gamma * x(i,j,k);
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
                            Real bx, Real by, Real bz) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real sigxm = Real(0.25)*(sig(i-1,j-1,k-1) +
                                 sig(i-1,j  ,k-1) +
                                 sig(i-1,j-1,k  ) +
                                 sig(i-1,j  ,k  ));
        Real sigxp = Real(0.25)*(sig(i  ,j-1,k-1) +
                                 sig(i  ,j  ,k-1) +
                                 sig(i  ,j-1,k  ) +
                                 sig(i  ,j  ,k  ));
        Real sigym = Real(0.25)*(sig(i-1,j-1,k-1) +
                                 sig(i  ,j-1,k-1) +
                                 sig(i-1,j-1,k  ) +
                                 sig(i  ,j-1,k  ));
        Real sigyp = Real(0.25)*(sig(i-1,j  ,k-1) +
                                 sig(i  ,j  ,k-1) +
                                 sig(i-1,j  ,k  ) +
                                 sig(i  ,j  ,k  ));
        Real sigzm = Real(0.25)*(sig(i-1,j-1,k-1) +
                                 sig(i  ,j-1,k-1) +
                                 sig(i-1,j  ,k-1) +
                                 sig(i  ,j  ,k-1));
        Real sigzp = Real(0.25)*(sig(i-1,j-1,k  ) +
                                 sig(i  ,j-1,k  ) +
                                 sig(i-1,j  ,k  ) +
                                 sig(i  ,j  ,k  ));
        y(i,j,k) = bx * (sigxm*x(i-1,j,k) + sigxp*x(i+1,j,k))
            +      by * (sigym*x(i,j-1,k) + sigyp*x(i,j+1,k))
            +      bz * (sigzm*x(i,j,k-1) + sigzp*x(i,j,k+1))
            - (bx*(sigxm+sigxp) + by*(sigym+sigyp) + bz*(sigzm+sigzp)) * x(i,j,k);
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_gsrb (int i, int j, int k, Array4<Real> const& x,
                           Array4<Real const> const& rhs,
                           Array4<int const> const& dmsk,
                           Array4<Real const> const& sig,
                           Real bx, Real by, Real bz, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real sigxm = Real(0.25)*(sig(i-1,j-1,k-1) +
                                     sig(i-1,j  ,k-1) +
                                     sig(i-1,j-1,k  ) +
                                     sig(i-1,j  ,k  ));
            Real sigxp = Real(0.25)*(sig(i  ,j-1,k-1) +
                                     sig(i  ,j  ,k-1) +
                                     sig(i  ,j-1,k  ) +
                                     sig(i  ,j  ,k  ));
            Real sigym = Real(0.25)*(sig(i-1,j-1,k-1) +
                                     sig(i  ,j-1,k-1) +
                                     sig(i-1,j-1,k  ) +
                                     sig(i  ,j-1,k  ));
            Real sigyp = Real(0.25)*(sig(i-1,j  ,k-1) +
                                     sig(i  ,j  ,k-1) +
                                     sig(i-1,j  ,k  ) +
                                     sig(i  ,j  ,k  ));
            Real sigzm = Real(0.25)*(sig(i-1,j-1,k-1) +
                                     sig(i  ,j-1,k-1) +
                                     sig(i-1,j  ,k-1) +
                                     sig(i  ,j  ,k-1));
            Real sigzp = Real(0.25)*(sig(i-1,j-1,k  ) +
                                     sig(i  ,j-1,k  ) +
                                     sig(i-1,j  ,k  ) +
                                     sig(i  ,j  ,k  ));
            Real gamma = -(bx*(sigxm+sigxp) + by*(sigym+sigyp) + bz*(sigzm+sigzp));
            Real Ax = bx * (sigxm*x(i-1,j,k) + sigxp*x(i+1,j,k))
                +     by * (sigym*x(i,j-1,k) + sigyp*x(i,j+1,k))
                +     bz * (sigzm*x(i,j,k-1) + sigzp*x(i,j,k+1))
                + gamma * x(i,j,k);
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax) * (omega / gamma);
        }
    }
}

template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb_doit (int i, int j, int k, Array4<Real> const& y,
                                    Array4<Real const> const& x,
                                    Array4<Real const> const& levset,
                                    Array4<int const> const& dmsk,
                                    Array4<Real const> const& ecx,
                                    Array4<Real const> const& ecy,
                                    Array4<Real const> const& ecz,
                                    Array4<Real const> const& sig,
                                    Array4<Real const> const& vfrc,
                                    F const& xeb,
                                    Real bx, Real by, Real bz) noexcept
{
    if (dmsk(i,j,k)) {
        y(i,j,k) = Real(0.0);
    } else {
        Real tmp, sigma;
        Real hp, hm, scale, out;

        sigma = (sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                 sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1) +
                 sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ) +
                 sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
            /   (                   vfrc(i  ,j-1,k-1) +
                                    vfrc(i  ,j  ,k-1) +
                                    vfrc(i  ,j-1,k  ) +
                                    vfrc(i  ,j  ,k  ));
        hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
        if (levset(i+1,j,k) < Real(0.0)) { // regular
            tmp = sigma*(x(i+1,j,k) - x(i,j,k));
        } else {
            tmp = sigma*((xeb(i+1,j,k) - x(i,j,k)) / hp);
        }

        sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                 sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                 sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                 sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ))
            /   (                   vfrc(i-1,j-1,k-1) +
                                    vfrc(i-1,j  ,k-1) +
                                    vfrc(i-1,j-1,k  ) +
                                    vfrc(i-1,j  ,k  ));
        hm = (ecx(i-1,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecx(i-1,j,k));
        if (levset(i-1,j,k) < Real(0.0)) {
            tmp += sigma*(x(i-1,j,k) - x(i,j,k));
        } else {
            tmp += sigma*((xeb(i-1,j,k) - x(i,j,k)) / hm);
        }

        out = tmp * bx * Real(2.0) / (hp+hm);
        scale = amrex::min(hm, hp);

        sigma = (sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                 sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1) +
                 sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ) +
                 sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
            /   (                   vfrc(i-1,j  ,k-1) +
                                    vfrc(i  ,j  ,k-1) +
                                    vfrc(i-1,j  ,k  ) +
                                    vfrc(i  ,j  ,k  ));
        hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
        if (levset(i,j+1,k) < Real(0.0)) {
            tmp = sigma*(x(i,j+1,k) - x(i,j,k));
        } else {
            tmp = sigma*((xeb(i,j+1,k) - x(i,j,k)) / hp);
        }

        sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                 sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                 sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                 sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ))
            /   (                   vfrc(i-1,j-1,k-1) +
                                    vfrc(i  ,j-1,k-1) +
                                    vfrc(i-1,j-1,k  ) +
                                    vfrc(i  ,j-1,k  ));
        hm = (ecy(i,j-1,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecy(i,j-1,k));
        if (levset(i,j-1,k) < Real(0.0)) {
            tmp += sigma*(x(i,j-1,k) - x(i,j,k));
        } else {
            tmp += sigma*((xeb(i,j-1,k) - x(i,j,k)) / hm);
        }

        out += tmp * by * Real(2.0) / (hp+hm);
        scale = amrex::min(scale, hm, hp);

        sigma = (sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                 sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ) +
                 sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ) +
                 sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
            /   (                   vfrc(i-1,j-1,k  ) +
                                    vfrc(i  ,j-1,k  ) +
                                    vfrc(i-1,j  ,k  ) +
                                    vfrc(i  ,j  ,k  ));
        hp = (ecz(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.0)*ecz(i,j,k));
        if (levset(i,j,k+1) < Real(0.0)) {
            tmp = sigma*(x(i,j,k+1) - x(i,j,k));
        } else {
            tmp = sigma*((xeb(i,j,k+1) - x(i,j,k)) / hp);
        }

        sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                 sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                 sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                 sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1))
            /   (                   vfrc(i-1,j-1,k-1) +
                                    vfrc(i  ,j-1,k-1) +
                                    vfrc(i-1,j  ,k-1) +
                                    vfrc(i  ,j  ,k-1));
        hm = (ecz(i,j,k-1) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecz(i,j,k-1));
        if (levset(i,j,k-1) < Real(0.0)) {
            tmp += sigma*(x(i,j,k-1) - x(i,j,k));
        } else {
            tmp += sigma*((xeb(i,j,k-1) - x(i,j,k)) / hm);
        }

        out += tmp * bz * Real(2.0) / (hp+hm);
        scale = amrex::min(scale, hm, hp);

        y(i,j,k) = out*scale;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x,
                               Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& ecx,
                               Array4<Real const> const& ecy,
                               Array4<Real const> const& ecz,
                               Array4<Real const> const& sig,
                               Array4<Real const> const& vfrc,
                               Real xeb, Real bx, Real by, Real bz) noexcept
{
    mlebndfvlap_sig_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, ecz, sig, vfrc,
                                  [=] (int, int, int) -> Real { return xeb; },
                                  bx, by, bz);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_adotx_eb (int i, int j, int k, Array4<Real> const& y,
                               Array4<Real const> const& x,
                               Array4<Real const> const& levset,
                               Array4<int const> const& dmsk,
                               Array4<Real const> const& ecx,
                               Array4<Real const> const& ecy,
                               Array4<Real const> const& ecz,
                               Array4<Real const> const& sig,
                               Array4<Real const> const& vfrc,
                               Array4<Real const> const& xeb,
                               Real bx, Real by, Real bz) noexcept
{
    mlebndfvlap_sig_adotx_eb_doit(i, j, k, y, x, levset, dmsk, ecx, ecy, ecz, sig, vfrc,
                                  [=] (int i1, int i2, int i3) -> Real {
                                      return xeb(i1,i2,i3); },
                                  bx, by, bz);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebndfvlap_sig_gsrb_eb (int i, int j, int k, Array4<Real> const& x,
                              Array4<Real const> const& rhs,
                              Array4<Real const> const& levset,
                              Array4<int const> const& dmsk,
                              Array4<Real const> const& ecx,
                              Array4<Real const> const& ecy,
                              Array4<Real const> const& ecz,
                              Array4<Real const> const& sig,
                              Array4<Real const> const& vfrc,
                              Real bx, Real by, Real bz, int redblack) noexcept
{
    if ((i+j+k+redblack)%2 == 0) {
        if (dmsk(i,j,k)) {
            x(i,j,k) = Real(0.);
        } else {
            Real tmp0, tmp1, sigma;
            Real hp, hm, scale;

            sigma = (sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                     sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1) +
                     sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ) +
                     sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
                /   (                   vfrc(i  ,j-1,k-1) +
                                        vfrc(i  ,j  ,k-1) +
                                        vfrc(i  ,j-1,k  ) +
                                        vfrc(i  ,j  ,k  ));
            hp = (ecx(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecx(i,j,k));
            if (levset(i+1,j,k) < Real(0.0)) { // regular
                tmp0 = sigma*Real(-1.0);
                tmp1 = sigma*x(i+1,j,k);
            } else {
                tmp0 = sigma*Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                     sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                     sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                     sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ))
                /   (                   vfrc(i-1,j-1,k-1) +
                                        vfrc(i-1,j  ,k-1) +
                                        vfrc(i-1,j-1,k  ) +
                                        vfrc(i-1,j  ,k  ));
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

            sigma = (sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                     sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1) +
                     sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ) +
                     sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
                /   (                   vfrc(i-1,j  ,k-1) +
                                        vfrc(i  ,j  ,k-1) +
                                        vfrc(i-1,j  ,k  ) +
                                        vfrc(i  ,j  ,k  ));
            hp = (ecy(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.)*ecy(i,j,k));
            if (levset(i,j+1,k) < Real(0.0)) {
                tmp0 = sigma*Real(-1.0);
                tmp1 = sigma*x(i,j+1,k);
            } else {
                tmp0 = sigma*Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                     sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                     sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                     sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ))
                /   (                   vfrc(i-1,j-1,k-1) +
                                        vfrc(i  ,j-1,k-1) +
                                        vfrc(i-1,j-1,k  ) +
                                        vfrc(i  ,j-1,k  ));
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

            sigma = (sig(i-1,j-1,k  ) * vfrc(i-1,j-1,k  ) +
                     sig(i  ,j-1,k  ) * vfrc(i  ,j-1,k  ) +
                     sig(i-1,j  ,k  ) * vfrc(i-1,j  ,k  ) +
                     sig(i  ,j  ,k  ) * vfrc(i  ,j  ,k  ))
                /   (                   vfrc(i-1,j-1,k  ) +
                                        vfrc(i  ,j-1,k  ) +
                                        vfrc(i-1,j  ,k  ) +
                                        vfrc(i  ,j  ,k  ));
            hp = (ecz(i,j,k) == Real(1.0)) ? Real(1.0) : (Real(1.0)+Real(2.0)*ecz(i,j,k));
            if (levset(i,j,k+1) < Real(0.0)) {
                tmp0 = sigma*Real(-1.0);
                tmp1 = sigma*x(i,j,k+1);
            } else {
                tmp0 = sigma*Real(-1.0) / hp;
                tmp1 = Real(0.0);
            }

            sigma = (sig(i-1,j-1,k-1) * vfrc(i-1,j-1,k-1) +
                     sig(i  ,j-1,k-1) * vfrc(i  ,j-1,k-1) +
                     sig(i-1,j  ,k-1) * vfrc(i-1,j  ,k-1) +
                     sig(i  ,j  ,k-1) * vfrc(i  ,j  ,k-1))
                /   (                   vfrc(i-1,j-1,k-1) +
                                        vfrc(i  ,j-1,k-1) +
                                        vfrc(i-1,j  ,k-1) +
                                        vfrc(i  ,j  ,k-1));
            hm = (ecz(i,j,k-1) == Real(1.0)) ? Real(1.0) : (Real(1.0)-Real(2.)*ecz(i,j,k-1));
            if (levset(i,j,k-1) < Real(0.0)) {
                tmp0 += sigma*Real(-1.0);
                tmp1 += sigma*x(i,j,k-1);
            } else {
                tmp0 += sigma*Real(-1.0) / hm;
            }

            gamma += tmp0 * (bz * Real(2.0) / (hp+hm));
            rho   += tmp1 * (bz * Real(2.0) / (hp+hm));
            scale = amrex::min(scale, hm, hp);

            Real Ax = rho + gamma*x(i,j,k);
            constexpr Real omega = Real(1.25);
            x(i,j,k) += (rhs(i,j,k) - Ax*scale) * (omega / (gamma*scale));
        }
    }
}

}

#endif
