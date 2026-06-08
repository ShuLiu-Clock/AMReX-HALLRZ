#include "MyTest.H"

#include <AMReX_Arena.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>

#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <vector>

using namespace amrex;

namespace {

constexpr Real pi = 3.1415926535897932384626433832795_rt;

struct MMSParams {
    int exact_model = 0; // 0: constant, 1: polynomial+trig
    Real c0 = 1.0_rt;
    Real ax = 0.0_rt;
    Real ay = 0.0_rt;
    Real ax2 = 0.0_rt;
    Real axy = 0.0_rt;
    Real ay2 = 0.0_rt;
    Real ay3 = 0.0_rt;
    Real trig_amp = 0.0_rt;
    Real kx = 1.0_rt;
    Real ky = 1.0_rt;
    Real phix = 0.0_rt;
    Real phiy = 0.0_rt;
};

AMREX_GPU_MANAGED MMSParams g_mms;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dphi_dx_exact (Real x, Real y) noexcept;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real phi_exact (Real x, Real y) noexcept
{
    if (g_mms.exact_model == 0) {
        amrex::ignore_unused(x, y);
        return g_mms.c0;
    }

    Real sx = std::sin(2.0_rt*pi*g_mms.kx*x + g_mms.phix);
    Real cy = std::cos(2.0_rt*pi*g_mms.ky*y + g_mms.phiy);
    return g_mms.c0
         + g_mms.ax*x + g_mms.ay*y
         + g_mms.ax2*x*x + g_mms.axy*x*y + g_mms.ay2*y*y + g_mms.ay3*y*y*y
         + g_mms.trig_amp*sx*cy;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real lap_exact (Real x, Real y) noexcept
{
    if (g_mms.exact_model == 0) {
        amrex::ignore_unused(x, y);
        return 0.0_rt;
    }

    Real sx = std::sin(2.0_rt*pi*g_mms.kx*x + g_mms.phix);
    Real cy = std::cos(2.0_rt*pi*g_mms.ky*y + g_mms.phiy);
    Real kx2 = (2.0_rt*pi*g_mms.kx)*(2.0_rt*pi*g_mms.kx);
    Real ky2 = (2.0_rt*pi*g_mms.ky)*(2.0_rt*pi*g_mms.ky);
    Real lap_poly = 2.0_rt*g_mms.ax2 + 2.0_rt*g_mms.ay2 + 6.0_rt*g_mms.ay3*y;
    Real lap_trig = -g_mms.trig_amp*(kx2 + ky2)*sx*cy;
    return lap_poly + lap_trig;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real lap_rz_exact (Real r, Real z) noexcept
{
    Real lap = lap_exact(r,z);
    if (r != Real(0.0)) {
        lap += dphi_dx_exact(r,z) / r;
    } else {
        // Axis-regular MMS terms may contain ax2*r^2.  The RZ term
        // (1/r)*dphi/dr contributes lim_{r->0} dphi/dr/r = 2*ax2.
        lap += Real(2.0) * g_mms.ax2;
    }
    return lap;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dphi_dx_exact (Real x, Real y) noexcept
{
    if (g_mms.exact_model == 0) {
        amrex::ignore_unused(x, y);
        return 0.0_rt;
    }

    Real cx = std::cos(2.0_rt*pi*g_mms.kx*x + g_mms.phix);
    Real cy = std::cos(2.0_rt*pi*g_mms.ky*y + g_mms.phiy);
    return g_mms.ax + 2.0_rt*g_mms.ax2*x + g_mms.axy*y
         + g_mms.trig_amp*(2.0_rt*pi*g_mms.kx)*cx*cy;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real dphi_dy_exact (Real x, Real y) noexcept
{
    if (g_mms.exact_model == 0) {
        amrex::ignore_unused(x, y);
        return 0.0_rt;
    }

    Real sx = std::sin(2.0_rt*pi*g_mms.kx*x + g_mms.phix);
    Real sy = std::sin(2.0_rt*pi*g_mms.ky*y + g_mms.phiy);
    return g_mms.ay + g_mms.axy*x + 2.0_rt*g_mms.ay2*y + 3.0_rt*g_mms.ay3*y*y
         - g_mms.trig_amp*(2.0_rt*pi*g_mms.ky)*sx*sy;
}

struct P2 { Real x; Real y; };

AMREX_FORCE_INLINE bool inside (Real f) noexcept { return f <= 1.e-14_rt; }

AMREX_FORCE_INLINE
bool clip_segment (P2 const& p0, P2 const& p1, Real f0, Real f1, P2& q0, P2& q1) noexcept
{
    bool in0 = inside(f0);
    bool in1 = inside(f1);
    if (in0 && in1) { q0 = p0; q1 = p1; return true; }
    if ((!in0) && (!in1)) {
        if (std::abs(f0) < 1.e-14_rt && std::abs(f1) < 1.e-14_rt) {
            q0 = p0; q1 = p1; return true;
        }
        return false;
    }

    Real t = f0 / (f0 - f1);
    t = amrex::max(Real(0.0), amrex::min(Real(1.0), t));
    P2 pi2{p0.x + t*(p1.x-p0.x), p0.y + t*(p1.y-p0.y)};
    if (in0) { q0 = p0; q1 = pi2; }
    else     { q0 = pi2; q1 = p1; }
    return true;
}

AMREX_FORCE_INLINE
std::vector<P2> clip_poly (std::vector<P2> const& poly, Real a, Real b, Real c)
{
    std::vector<P2> out;
    if (poly.empty()) { return out; }
    P2 s = poly.back();
    Real fs = a*s.x + b*s.y + c;
    for (auto const& e : poly) {
        Real fe = a*e.x + b*e.y + c;
        bool ins = inside(fs);
        bool ine = inside(fe);
        if (ins && ine) {
            out.push_back(e);
        } else if (ins && !ine) {
            Real t = fs / (fs-fe);
            out.push_back({s.x + t*(e.x-s.x), s.y + t*(e.y-s.y)});
        } else if (!ins && ine) {
            Real t = fs / (fs-fe);
            out.push_back({s.x + t*(e.x-s.x), s.y + t*(e.y-s.y)});
            out.push_back(e);
        }
        s = e;
        fs = fe;
    }
    return out;
}

AMREX_FORCE_INLINE
Real poly_area (std::vector<P2> const& poly) noexcept
{
    if (poly.size() < 3) { return Real(0.0); }
    Real a2 = Real(0.0);
    int n = static_cast<int>(poly.size());
    for (int i = 0; i < n; ++i) {
        auto const& p = poly[i];
        auto const& q = poly[(i+1)%n];
        a2 += p.x*q.y - q.x*p.y;
    }
    return std::abs(Real(0.5)*a2);
}

AMREX_FORCE_INLINE
void line_rect_intersections (Real a, Real b, Real c,
                              Real xlo, Real xhi, Real ylo, Real yhi,
                              std::vector<P2>& pts)
{
    pts.clear();
    auto add = [&] (P2 const& p) {
        for (auto const& q : pts) {
            Real dx = p.x - q.x;
            Real dy = p.y - q.y;
            if (dx*dx + dy*dy < 1.e-24_rt) { return; }
        }
        pts.push_back(p);
    };

    std::array<P2,4> e{{P2{xlo,ylo}, P2{xlo,yhi}, P2{xhi,yhi}, P2{xhi,ylo}}};
    for (int i = 0; i < 4; ++i) {
        P2 p = e[i], q = e[(i+1)%4];
        Real fp = a*p.x + b*p.y + c;
        Real fq = a*q.x + b*q.y + c;
        if (std::abs(fp) < 1.e-14_rt) { add(p); }
        if ((fp > 0.0_rt && fq < 0.0_rt) || (fp < 0.0_rt && fq > 0.0_rt)) {
            Real t = fp / (fp-fq);
            add({p.x + t*(q.x-p.x), p.y + t*(q.y-p.y)});
        }
    }
}

}

MyTest::MyTest()
{
    readParameters();
    initGrids();
    initEB();
    initData();
}

void MyTest::readParameters()
{
    ParmParse pp;
    pp.query("n_cell", n_cell);
    pp.query("max_grid_size", max_grid_size);
    pp.query("sigma", sigma);
    pp.query("x_lo", x_lo);
    pp.query("x_hi", x_hi);
    pp.query("y_lo", y_lo);
    pp.query("y_hi", y_hi);
    pp.query("eb_line_k", eb_line_k);
    pp.query("eb_line_b", eb_line_b);
    pp.query("eb_gn_scale", eb_gn_scale);
    pp.query("eb_len_mode", eb_len_mode);
    pp.query("eb_flux_scale", eb_flux_scale);
    pp.query("diag_eb_flux_balance", diag_eb_flux_balance);
    pp.query("max_coarsening_level", max_coarsening_level);
    pp.query("do_solve", do_solve);
    pp.query("diag_only", diag_only);
    pp.query("bc_mode", bc_mode);
    pp.query("bc_xlo_type", bc_xlo_type);
    pp.query("bc_xhi_type", bc_xhi_type);
    pp.query("bc_ylo_type", bc_ylo_type);
    pp.query("bc_yhi_type", bc_yhi_type);
    pp.query("robin_a_xlo", robin_a_xlo);
    pp.query("robin_b_xlo", robin_b_xlo);
    pp.query("robin_f_scale_xlo", robin_f_scale_xlo);
    pp.query("robin_a_xhi", robin_a_xhi);
    pp.query("robin_b_xhi", robin_b_xhi);
    pp.query("robin_f_scale_xhi", robin_f_scale_xhi);
    pp.query("robin_a_ylo", robin_a_ylo);
    pp.query("robin_b_ylo", robin_b_ylo);
    pp.query("robin_f_scale_ylo", robin_f_scale_ylo);
    pp.query("robin_a_yhi", robin_a_yhi);
    pp.query("robin_b_yhi", robin_b_yhi);
    pp.query("robin_f_scale_yhi", robin_f_scale_yhi);
    pp.query("periodic_x", periodic_x);
    pp.query("periodic_y", periodic_y);
    pp.query("rz_mode", rz_mode);
    pp.query("eb_fvm_bc_api_smoke", eb_fvm_bc_api_smoke);
    pp.query("eb_fvm_bc_constant_smoke", eb_fvm_bc_constant_smoke);
    pp.query("verbose", verbose);
    pp.query("bottom_verbose", bottom_verbose);
    pp.query("max_iter", max_iter);
    pp.query("rel_tol", rel_tol);
    pp.query("abs_tol", abs_tol);
    pp.query("diag_eb_error_buckets", diag_eb_error_buckets);
    pp.query("diag_top_error_points", diag_top_error_points);
    pp.query("diag_top_error_n", diag_top_error_n);

    // MMS / exact-solution parameters (configured via inputs)
    pp.query("exact_model", g_mms.exact_model);
    pp.query("phi_c0", g_mms.c0);
    pp.query("phi_ax", g_mms.ax);
    pp.query("phi_ay", g_mms.ay);
    pp.query("phi_ax2", g_mms.ax2);
    pp.query("phi_axy", g_mms.axy);
    pp.query("phi_ay2", g_mms.ay2);
    pp.query("phi_ay3", g_mms.ay3);
    pp.query("phi_trig_amp", g_mms.trig_amp);
    pp.query("phi_kx", g_mms.kx);
    pp.query("phi_ky", g_mms.ky);
    pp.query("phi_phase_x", g_mms.phix);
    pp.query("phi_phase_y", g_mms.phiy);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(rz_mode && periodic_x),
                                     "RZ mode cannot be periodic in r.");
}

void MyTest::initGrids()
{
    RealBox rb({AMREX_D_DECL(x_lo, y_lo, 0.0_rt)}, {AMREX_D_DECL(x_hi, y_hi, 1.0_rt)});
    std::array<int,AMREX_SPACEDIM> is_per{AMREX_D_DECL(periodic_x,periodic_y,0)};
    Geometry::Setup(&rb, 0, is_per.data());

    Box domain(IntVect(AMREX_D_DECL(0,0,0)), IntVect(AMREX_D_DECL(n_cell-1,n_cell-1,0)));
    geom.define(domain);
    grids.define(domain);
    grids.maxSize(max_grid_size);
    dmap.define(grids);
}

void MyTest::initEB()
{
    Array<Real,3> normal{AMREX_D_DECL(-eb_line_k, 1.0_rt, 0.0_rt)};
    Real nrm = std::sqrt(normal[0]*normal[0] + normal[1]*normal[1]);
    normal[0] /= nrm;
    normal[1] /= nrm;

    EB2::PlaneIF plane({AMREX_D_DECL(0.0_rt, eb_line_b, 0.0_rt)},
                       {AMREX_D_DECL(normal[0], normal[1], 0.0_rt)},
                       true);
    auto gshop = EB2::makeShop(plane);
    EB2::Build(gshop, geom, 0, max_coarsening_level);
}

void MyTest::initData()
{
    const EB2::IndexSpace& ebis = EB2::IndexSpace::top();
    const EB2::Level& eblv = ebis.getLevel(geom);
    factory = std::make_unique<EBFArrayBoxFactory>(
        eblv, geom, grids, dmap, Vector<int>{2,2,2}, EBSupport::full);

    BoxArray nba = amrex::convert(grids, IntVect::TheNodeVector());
    phi.define(nba, dmap, 1, 1, MFInfo{}, *factory);
    rhs.define(nba, dmap, 1, 0, MFInfo{}, *factory);
    neumann_bc.define(nba, dmap, 2*AMREX_SPACEDIM, 0, MFInfo{}, *factory);
    robin_a.define(nba, dmap, 2*AMREX_SPACEDIM, 0, MFInfo{}, *factory);
    robin_b.define(nba, dmap, 2*AMREX_SPACEDIM, 0, MFInfo{}, *factory);
    robin_f.define(nba, dmap, 2*AMREX_SPACEDIM, 0, MFInfo{}, *factory);
    eb_gn_cc.define(grids, dmap, 1, 0, MFInfo{}, *factory);
    eb_node_geom.define(nba, dmap, 6, 1, MFInfo().SetArena(The_Managed_Arena()));

    phi.setVal(0.0_rt);
    rhs.setVal(0.0_rt);
    neumann_bc.setVal(0.0_rt);
    robin_a.setVal(0.0_rt);
    robin_b.setVal(0.0_rt);
    robin_f.setVal(0.0_rt);
    eb_gn_cc.setVal(0.0_rt);
    eb_node_geom.setVal(0.0_rt);
}

void MyTest::fillProblem()
{
    auto face_type = [&] (int iface) -> int {
        if (bc_xlo_type >= 0 || bc_xhi_type >= 0 || bc_ylo_type >= 0 || bc_yhi_type >= 0) {
            if (iface == 0) { return (bc_xlo_type >= 0) ? bc_xlo_type : 0; }
            if (iface == 1) { return (bc_xhi_type >= 0) ? bc_xhi_type : 1; }
            if (iface == 2) { return (bc_ylo_type >= 0) ? bc_ylo_type : 0; }
            return (bc_yhi_type >= 0) ? bc_yhi_type : 1;
        }
        if (bc_mode == 1) { return 1; }
        return (iface == 0 || iface == 2) ? 0 : 1;
    };

    int const ft0 = face_type(0);
    int const ft1 = face_type(1);
    int const ft2 = face_type(2);
    int const ft3 = face_type(3);

    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box nd_domain = surroundingNodes(geom.Domain());
    Real const sigma_loc = sigma;
    Real const eb_gn_scale_loc = eb_gn_scale;
    int const rz_mode_loc = rz_mode;
    int const periodic_x_loc = periodic_x;
    int const periodic_y_loc = periodic_y;
    Real const robin_a_xlo_loc = robin_a_xlo;
    Real const robin_b_xlo_loc = robin_b_xlo;
    Real const robin_f_scale_xlo_loc = robin_f_scale_xlo;
    Real const robin_a_xhi_loc = robin_a_xhi;
    Real const robin_b_xhi_loc = robin_b_xhi;
    Real const robin_f_scale_xhi_loc = robin_f_scale_xhi;
    Real const robin_a_ylo_loc = robin_a_ylo;
    Real const robin_b_ylo_loc = robin_b_ylo;
    Real const robin_f_scale_ylo_loc = robin_f_scale_ylo;
    Real const robin_a_yhi_loc = robin_a_yhi;
    Real const robin_b_yhi_loc = robin_b_yhi;
    Real const robin_f_scale_yhi_loc = robin_f_scale_yhi;

    neumann_bc.setVal(0.0_rt);
    robin_a.setVal(0.0_rt);
    robin_b.setVal(0.0_rt);
    robin_f.setVal(0.0_rt);
    eb_gn_cc.setVal(0.0_rt);

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& r = rhs.array(mfi);
        auto const& n = neumann_bc.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real x = plo[0] + Real(i)*dx[0];
            Real y = plo[1] + Real(j)*dx[1];
            r(i,j,k) = sigma_loc * (rz_mode_loc ? lap_rz_exact(x,y) : lap_exact(x,y));
        });
    }

    for (MFIter mfi(neumann_bc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& n = neumann_bc.array(mfi);
        auto const& ra = robin_a.array(mfi);
        auto const& rb = robin_b.array(mfi);
        auto const& rf = robin_f.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real x = plo[0] + Real(i)*dx[0];
            Real y = plo[1] + Real(j)*dx[1];
            Real dpx = dphi_dx_exact(x,y);
            Real dpy = dphi_dy_exact(x,y);
            Real ph  = phi_exact(x,y);

            // MLNodeLinOp physical face data use positive coordinate
            // derivatives on both low and high faces.  Do not flip signs on
            // low faces here unless converting from an outward-normal model.
            if (!periodic_x_loc && i == nd_domain.smallEnd(0)) {
                if (ft0 == 1) {
                    n(i,j,k,0) = dpx; // x-lo, +x direction
                } else if (ft0 == 2) {
                    ra(i,j,k,0) = robin_a_xlo_loc;
                    rb(i,j,k,0) = robin_b_xlo_loc;
                    rf(i,j,k,0) = robin_f_scale_xlo_loc
                        *(robin_a_xlo_loc*ph + robin_b_xlo_loc*dpx);
                }
            }
            if (!periodic_x_loc && i == nd_domain.bigEnd(0)) {
                if (ft1 == 1) {
                    n(i,j,k,1) = dpx; // x-hi, +x direction
                } else if (ft1 == 2) {
                    ra(i,j,k,1) = robin_a_xhi_loc;
                    rb(i,j,k,1) = robin_b_xhi_loc;
                    rf(i,j,k,1) = robin_f_scale_xhi_loc
                        *(robin_a_xhi_loc*ph + robin_b_xhi_loc*dpx);
                }
            }
            if (!periodic_y_loc && j == nd_domain.smallEnd(1)) {
                if (ft2 == 1) {
                    n(i,j,k,2) = dpy; // y-lo, +y direction
                } else if (ft2 == 2) {
                    ra(i,j,k,2) = robin_a_ylo_loc;
                    rb(i,j,k,2) = robin_b_ylo_loc;
                    rf(i,j,k,2) = robin_f_scale_ylo_loc
                        *(robin_a_ylo_loc*ph + robin_b_ylo_loc*dpy);
                }
            }
            if (!periodic_y_loc && j == nd_domain.bigEnd(1)) {
                if (ft3 == 1) {
                    n(i,j,k,3) = dpy; // y-hi, +y direction
                } else if (ft3 == 2) {
                    ra(i,j,k,3) = robin_a_yhi_loc;
                    rb(i,j,k,3) = robin_b_yhi_loc;
                    rf(i,j,k,3) = robin_f_scale_yhi_loc
                        *(robin_a_yhi_loc*ph + robin_b_yhi_loc*dpy);
                }
            }
        });
    }

    auto const& bnorm = factory->getBndryNormal();
    auto const& bcent = factory->getBndryCent();
    auto const& flags = factory->getMultiEBCellFlagFab();
    for (MFIter mfi(eb_gn_cc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& gn = eb_gn_cc.array(mfi);
        auto const& flg = flags.const_array(mfi);
        if (!bnorm.ok(mfi) || !bcent.ok(mfi)) { continue; }
        auto const& nrm = bnorm.const_array(mfi);
        auto const& cen = bcent.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!flg(i,j,k).isSingleValued()) {
                gn(i,j,k,0) = 0.0_rt;
                return;
            }
            Real xb = plo[0] + (Real(i)+Real(0.5)+cen(i,j,k,0))*dx[0];
            Real yb = plo[1] + (Real(j)+Real(0.5)+cen(i,j,k,1))*dx[1];
            Real gx = dphi_dx_exact(xb, yb);
            Real gy = dphi_dy_exact(xb, yb);
            gn(i,j,k,0) = eb_gn_scale_loc * (gx*nrm(i,j,k,0) + gy*nrm(i,j,k,1));
        });
    }
}

void MyTest::setDomainDirichlet()
{
    auto face_type = [&] (int iface) -> int {
        if (bc_xlo_type >= 0 || bc_xhi_type >= 0 || bc_ylo_type >= 0 || bc_yhi_type >= 0) {
            if (iface == 0) { return (bc_xlo_type >= 0) ? bc_xlo_type : 0; }
            if (iface == 1) { return (bc_xhi_type >= 0) ? bc_xhi_type : 1; }
            if (iface == 2) { return (bc_ylo_type >= 0) ? bc_ylo_type : 0; }
            return (bc_yhi_type >= 0) ? bc_yhi_type : 1;
        }
        if (bc_mode == 1) { return 1; }
        return (iface == 0 || iface == 2) ? 0 : 1;
    };

    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box nd_domain = surroundingNodes(geom.Domain());

    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& p = phi.array(mfi);

        for (int iface = 0; iface < 4; ++iface) {
            if (face_type(iface) != 0) { continue; }
            int idim = (iface < 2) ? 0 : 1;
            int idx = (iface == 0 || iface == 2) ? nd_domain.smallEnd(idim) : nd_domain.bigEnd(idim);
            if (idx < bx.smallEnd(idim) || idx > bx.bigEnd(idim)) { continue; }
            Box bface = bx;
            bface.setSmall(idim, idx);
            bface.setBig(idim, idx);
            ParallelFor(bface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                Real x = plo[0] + Real(i)*dx[0];
                Real y = plo[1] + Real(j)*dx[1];
                p(i,j,k) = phi_exact(x,y);
            });
        }

    }
}

void MyTest::fillEBNodalGeom()
{
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box nd_domain = surroundingNodes(geom.Domain());

    int ilo = nd_domain.smallEnd(0), ihi = nd_domain.bigEnd(0);
    int jlo = nd_domain.smallEnd(1), jhi = nd_domain.bigEnd(1);

    for (MFIter mfi(eb_node_geom); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& g = eb_node_geom.array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);

        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                Real xi = plo[0] + Real(i)*dx[0];
                Real yj = plo[1] + Real(j)*dx[1];
                if (yj - eb_line_k*xi - eb_line_b > Real(0.0)) {
                    for (int n = 0; n < 6; ++n) { g(i,j,0,n) = Real(0.0); }
                    continue;
                }

                Real xlo = (i == ilo) ? xi : (xi - 0.5_rt*dx[0]);
                Real xhi = (i == ihi) ? xi : (xi + 0.5_rt*dx[0]);
                Real ylo = (j == jlo) ? yj : (yj - 0.5_rt*dx[1]);
                Real yhi = (j == jhi) ? yj : (yj + 0.5_rt*dx[1]);

                Real a = -eb_line_k;
                Real b =  Real(1.0);
                Real c = -eb_line_b;

                std::vector<P2> poly{{P2{xlo,ylo}, P2{xhi,ylo}, P2{xhi,yhi}, P2{xlo,yhi}}};
                auto cpoly = clip_poly(poly, a, b, c);
                Real V = poly_area(cpoly);
                if (V <= Real(0.0)) {
                    for (int n = 0; n < 6; ++n) { g(i,j,0,n) = Real(0.0); }
                    continue;
                }

                P2 q0{}, q1{};
                Real Axm = 0.0_rt, Axp = 0.0_rt, Aym = 0.0_rt, Ayp = 0.0_rt;
                if (clip_segment({xlo,ylo}, {xlo,yhi}, a*xlo+b*ylo+c, a*xlo+b*yhi+c, q0, q1)) {
                    Axm = std::abs(q1.y-q0.y);
                }
                if (clip_segment({xhi,ylo}, {xhi,yhi}, a*xhi+b*ylo+c, a*xhi+b*yhi+c, q0, q1)) {
                    Axp = std::abs(q1.y-q0.y);
                }
                if (clip_segment({xlo,ylo}, {xhi,ylo}, a*xlo+b*ylo+c, a*xhi+b*ylo+c, q0, q1)) {
                    Aym = std::abs(q1.x-q0.x);
                }
                if (clip_segment({xlo,yhi}, {xhi,yhi}, a*xlo+b*yhi+c, a*xhi+b*yhi+c, q0, q1)) {
                    Ayp = std::abs(q1.x-q0.x);
                }

                std::vector<P2> ip;
                line_rect_intersections(a,b,c,xlo,xhi,ylo,yhi,ip);
                Real Aeb = 0.0_rt;
                if (ip.size() >= 2) {
                    P2 p0 = ip[0], p1 = ip[1];
                    Real dmax = 0.0_rt;
                    for (int ii = 0; ii < static_cast<int>(ip.size()); ++ii) {
                        for (int jj = ii+1; jj < static_cast<int>(ip.size()); ++jj) {
                            Real dxp = ip[ii].x - ip[jj].x;
                            Real dyp = ip[ii].y - ip[jj].y;
                            Real d2 = dxp*dxp + dyp*dyp;
                            if (d2 > dmax) { dmax = d2; p0 = ip[ii]; p1 = ip[jj]; }
                        }
                    }
                    Aeb = std::sqrt(dmax);
                }

                g(i,j,0,0) = V;
                g(i,j,0,1) = Axm;
                g(i,j,0,2) = Axp;
                g(i,j,0,3) = Aym;
                g(i,j,0,4) = Ayp;
                g(i,j,0,5) = Aeb;
            }
        }
    }

    eb_node_geom.FillBoundary(geom.periodicity());
}

void MyTest::solve()
{
    fillProblem();
    fillEBNodalGeom();
    setDomainDirichlet();

    if (!do_solve) {
        dumpGeom();
        return;
    }

    LPInfo info;
    info.setMaxCoarseningLevel(max_coarsening_level);

    Vector<Geometry> pgeom{geom};
    Vector<BoxArray> pgrids{grids};
    Vector<DistributionMapping> pdmap{dmap};
    Vector<EBFArrayBoxFactory const*> pfac{factory.get()};

    MLEBNodeFVLaplacian linop(pgeom, pgrids, pdmap, info, pfac);
    auto face_type = [&] (int iface) -> int {
        if (bc_xlo_type >= 0 || bc_xhi_type >= 0 || bc_ylo_type >= 0 || bc_yhi_type >= 0) {
            if (iface == 0) { return (bc_xlo_type >= 0) ? bc_xlo_type : 0; }
            if (iface == 1) { return (bc_xhi_type >= 0) ? bc_xhi_type : 1; }
            if (iface == 2) { return (bc_ylo_type >= 0) ? bc_ylo_type : 0; }
            return (bc_yhi_type >= 0) ? bc_yhi_type : 1;
        }
        if (bc_mode == 1) { return 1; }
        return (iface == 0 || iface == 2) ? 0 : 1;
    };

    auto to_lbc = [] (int ft) -> LinOpBCType {
        if (ft == 2) { return LinOpBCType::Robin; }
        if (ft == 1) { return LinOpBCType::inhomogNeumann; }
        return LinOpBCType::Dirichlet;
    };

    Array<LinOpBCType,AMREX_SPACEDIM> lobc, hibc;
    for (int idim = 0; idim < 2; ++idim) {
        if (geom.isPeriodic(idim)) {
            lobc[idim] = LinOpBCType::Periodic;
            hibc[idim] = LinOpBCType::Periodic;
        } else {
            int iflo = (idim == 0) ? 0 : 2;
            int ifhi = (idim == 0) ? 1 : 3;
            lobc[idim] = to_lbc(face_type(iflo));
            hibc[idim] = to_lbc(face_type(ifhi));
        }
    }
    linop.setDomainBC(lobc, hibc);
    linop.setSigma({AMREX_D_DECL(sigma,sigma,1.0_rt)});
    linop.setRZ(rz_mode != 0);
    linop.setLevelBC(0, &neumann_bc, &robin_a, &robin_b, &robin_f);
    linop.setEBFVMForce(true);
    linop.setEBInhomogNeumann(0, eb_gn_cc);
    linop.setEBInhomogNeumannLengthMode(eb_len_mode);
    linop.setEBInhomogNeumannFluxScale(eb_flux_scale);
    linop.setEBNodalGeometry(0, 0, eb_node_geom);

    if (eb_fvm_bc_api_smoke) {
        MLEBNodeFVLaplacian api_linop(pgeom, pgrids, pdmap, info, pfac);
        api_linop.setDomainBC(lobc, hibc);
        api_linop.setSigma({AMREX_D_DECL(sigma,sigma,1.0_rt)});
        api_linop.setRZ(rz_mode != 0);
        api_linop.setLevelBC(0, &neumann_bc, &robin_a, &robin_b, &robin_f);
        api_linop.setEBFVMForce(true);
        api_linop.setEBNodalGeometry(0, 0, eb_node_geom);

        MultiFab eb_a_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        MultiFab eb_b_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        MultiFab eb_f_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        eb_a_cc.setVal(Real(0.25));
        eb_b_cc.setVal(Real(1.0));
        eb_f_cc.setVal(Real(0.0));

        AMREX_ALWAYS_ASSERT(!api_linop.hasEBFVMBC());
        api_linop.setEBInhomogNeumann(0, eb_gn_cc);
        AMREX_ALWAYS_ASSERT(api_linop.hasEBFVMBC());
        AMREX_ALWAYS_ASSERT(api_linop.hasEBInhomogNeumann());
        api_linop.clearEBFVMBC(0);
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBFVMBC());
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBInhomogNeumann());

        api_linop.setEBFVMRobin(0, eb_a_cc, eb_b_cc, eb_f_cc);
        AMREX_ALWAYS_ASSERT(api_linop.hasEBFVMBC());
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBInhomogNeumann());
        api_linop.prepareForSolve();
        AMREX_ALWAYS_ASSERT(api_linop.hasEBFVMBC());
        api_linop.clearEBFVMBC(0);
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBFVMBC());

        api_linop.setEBFVMDirichlet(0, eb_f_cc);
        AMREX_ALWAYS_ASSERT(api_linop.hasEBFVMBC());
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBInhomogNeumann());
        api_linop.clearEBFVMBC(0);
        AMREX_ALWAYS_ASSERT(!api_linop.hasEBFVMBC());
        Print() << "eb_fvm_bc_api_smoke: passed\n";
    }

    if (eb_fvm_bc_constant_smoke) {
        MultiFab const_phi(phi.boxArray(), phi.DistributionMap(), 1, 1, MFInfo{}, *factory);
        MultiFab base_apply(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab base_rhs(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab test_apply(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab test_rhs(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab diff_rhs(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab diff_res(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab eb_a_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        MultiFab eb_b_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        MultiFab eb_f_cc(grids, dmap, 1, 0, MFInfo{}, *factory);
        MultiFab const_neumann_bc(neumann_bc.boxArray(), neumann_bc.DistributionMap(),
                                  neumann_bc.nComp(), 0, MFInfo{}, *factory);
        MultiFab const_robin_a(robin_a.boxArray(), robin_a.DistributionMap(),
                               robin_a.nComp(), 0, MFInfo{}, *factory);
        MultiFab const_robin_b(robin_b.boxArray(), robin_b.DistributionMap(),
                               robin_b.nComp(), 0, MFInfo{}, *factory);
        MultiFab const_robin_f(robin_f.boxArray(), robin_f.DistributionMap(),
                               robin_f.nComp(), 0, MFInfo{}, *factory);
        MultiFab smoke_sol(phi.boxArray(), phi.DistributionMap(), 1, 1, MFInfo{}, *factory);
        MultiFab smoke_rhs(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab smoke_err(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);

        Real constexpr cphi = Real(2.75);
        Real constexpr robin_a_const = Real(0.75);
        Real constexpr robin_b_const = Real(1.25);
        const_phi.setVal(cphi);
        const_phi.FillBoundary(geom.periodicity());
        eb_a_cc.setVal(robin_a_const);
        eb_b_cc.setVal(robin_b_const);
        eb_f_cc.setVal(robin_a_const * cphi);
        const_neumann_bc.setVal(Real(0.0));
        const_robin_a.setVal(Real(1.0));
        const_robin_b.setVal(Real(1.0));
        const_robin_f.setVal(cphi);

        auto configure_linop = [&] (MLEBNodeFVLaplacian& op) {
            op.setDomainBC(lobc, hibc);
            op.setSigma({AMREX_D_DECL(sigma,sigma,1.0_rt)});
            op.setRZ(rz_mode != 0);
            op.setLevelBC(0, &const_neumann_bc, &const_robin_a,
                          &const_robin_b, &const_robin_f);
            op.setEBFVMForce(true);
            op.setEBInhomogNeumannLengthMode(eb_len_mode);
            op.setEBInhomogNeumannFluxScale(eb_flux_scale);
            op.setEBNodalGeometry(0, 0, eb_node_geom);
        };

        auto impose_constant_domain_dirichlet = [&] (MultiFab& mf) {
            Box const nd_domain = surroundingNodes(geom.Domain());
            for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                auto const& ma = mf.array(mfi);
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    if (lobc[idim] == LinOpBCType::Dirichlet) {
                        int const idx = nd_domain.smallEnd(idim);
                        if (idx >= bx.smallEnd(idim) && idx <= bx.bigEnd(idim)) {
                            Box bface = bx;
                            bface.setSmall(idim, idx);
                            bface.setBig(idim, idx);
                            ParallelFor(bface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                                ma(i,j,k) = cphi;
                            });
                        }
                    }
                    if (hibc[idim] == LinOpBCType::Dirichlet) {
                        int const idx = nd_domain.bigEnd(idim);
                        if (idx >= bx.smallEnd(idim) && idx <= bx.bigEnd(idim)) {
                            Box bface = bx;
                            bface.setSmall(idim, idx);
                            bface.setBig(idim, idx);
                            ParallelFor(bface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                                ma(i,j,k) = cphi;
                            });
                        }
                    }
                }
            }
            mf.FillBoundary(geom.periodicity());
        };

        auto eval_terms = [&] (MLEBNodeFVLaplacian& op, MultiFab& aphi, MultiFab& brhs) {
            aphi.setVal(Real(0.0));
            brhs.setVal(Real(0.0));
            op.prepareForSolve();
            op.apply(0, 0, aphi, const_phi,
                     MLLinOpT<MultiFab>::BCMode::Inhomogeneous,
                     MLLinOpT<MultiFab>::StateMode::Solution);
            op.diagnosticApplyInhomogNeumannTerm(0, brhs);
            bool const rhs_scaled = op.scaleRHS(0, &brhs);
            ignore_unused(rhs_scaled);
        };

        auto compute_constant_bc_diff = [&] (int bc_type) -> std::array<Real,2> {
            MLEBNodeFVLaplacian base_linop(pgeom, pgrids, pdmap, info, pfac);
            configure_linop(base_linop);
            eval_terms(base_linop, base_apply, base_rhs);

            MLEBNodeFVLaplacian test_linop(pgeom, pgrids, pdmap, info, pfac);
            configure_linop(test_linop);
            if (bc_type == 0) {
                eb_f_cc.setVal(cphi);
                test_linop.setEBFVMDirichlet(0, eb_f_cc);
            } else {
                eb_a_cc.setVal(robin_a_const);
                eb_b_cc.setVal(robin_b_const);
                eb_f_cc.setVal(robin_a_const * cphi);
                test_linop.setEBFVMRobin(0, eb_a_cc, eb_b_cc, eb_f_cc);
            }
            eval_terms(test_linop, test_apply, test_rhs);

            MultiFab::Copy(diff_res, test_apply, 0, 0, 1, 0);
            MultiFab::Subtract(diff_res, base_apply, 0, 0, 1, 0);
            MultiFab::Copy(diff_rhs, test_rhs, 0, 0, 1, 0);
            MultiFab::Subtract(diff_rhs, base_rhs, 0, 0, 1, 0);
            Real const rhs_linf = diff_rhs.norm0(0);
            MultiFab::Subtract(diff_res, diff_rhs, 0, 0, 1, 0);
            Real const residual_linf = diff_res.norm0(0);
            return {residual_linf, rhs_linf};
        };

        auto solve_constant_bc = [&] (int bc_type) -> std::array<Real,2> {
            MLEBNodeFVLaplacian solve_linop(pgeom, pgrids, pdmap, info, pfac);
            configure_linop(solve_linop);
            if (bc_type == 0) {
                eb_f_cc.setVal(cphi);
                solve_linop.setEBFVMDirichlet(0, eb_f_cc);
            } else {
                eb_a_cc.setVal(robin_a_const);
                eb_b_cc.setVal(robin_b_const);
                eb_f_cc.setVal(robin_a_const * cphi);
                solve_linop.setEBFVMRobin(0, eb_a_cc, eb_b_cc, eb_f_cc);
            }

            smoke_sol.setVal(Real(0.0));
            impose_constant_domain_dirichlet(smoke_sol);
            smoke_rhs.setVal(Real(0.0));

            MLMG solve_mlmg(solve_linop);
            solve_mlmg.setVerbose(0);
            solve_mlmg.setBottomVerbose(0);
            solve_mlmg.setMaxIter(max_iter);
            Vector<MultiFab*> psol{&smoke_sol};
            Vector<MultiFab const*> prhs{&smoke_rhs};
            Real const resid = solve_mlmg.solve(psol, prhs, Real(1.0e-12), Real(0.0));

            MultiFab::Copy(smoke_err, smoke_sol, 0, 0, 1, 0);
            auto owner = OwnerMask(smoke_err, geom.periodicity());
            auto const& levset = factory->getLevelSet();
            for (MFIter mfi(smoke_err); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                auto const& ea = smoke_err.array(mfi);
                auto const& oa = owner->const_array(mfi);
                auto const& ls = levset.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    if (oa(i,j,k) == 0 || ls(i,j,k) > Real(0.0)) {
                        ea(i,j,k) = Real(0.0);
                    } else {
                        ea(i,j,k) -= cphi;
                    }
                });
            }
            return {resid, smoke_err.norm0(0)};
        };

        auto const dirichlet_linf = compute_constant_bc_diff(0);
        auto const robin_linf = compute_constant_bc_diff(1);
        auto const dirichlet_solve = solve_constant_bc(0);
        auto const robin_solve = solve_constant_bc(1);
        Real const smoke_tol = Real(1.0e-8);
        bool const check_apply_residual = true;
        Print() << "eb_fvm_bc_constant_smoke: dirichlet(apply_residual=" << dirichlet_linf[0]
                << ", rhs_delta=" << dirichlet_linf[1]
                << ", solve_resid=" << dirichlet_solve[0]
                << ", solve_err=" << dirichlet_solve[1]
                << "), robin(apply_residual=" << robin_linf[0]
                << ", rhs_delta=" << robin_linf[1]
                << ", solve_resid=" << robin_solve[0]
                << ", solve_err=" << robin_solve[1]
                << ")"
                << ", apply_check=" << static_cast<int>(check_apply_residual)
                << ", tol=" << smoke_tol << "\n";
        if (check_apply_residual) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dirichlet_linf[0] <= smoke_tol,
                                             "EB-FVM Dirichlet constant apply smoke failed");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(robin_linf[0] <= smoke_tol,
                                             "EB-FVM Robin constant apply smoke failed");
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dirichlet_linf[1] > smoke_tol,
                                         "EB-FVM Dirichlet constant smoke did not build an EB RHS record");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(robin_linf[1] > smoke_tol,
                                         "EB-FVM Robin constant smoke did not build an EB RHS record");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dirichlet_solve[1] <= smoke_tol,
                                         "EB-FVM Dirichlet constant solve smoke failed");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(robin_solve[1] <= smoke_tol,
                                         "EB-FVM Robin constant solve smoke failed");
    }

    MLMG mlmg(linop);
    mlmg.setVerbose(verbose);
    mlmg.setBottomVerbose(bottom_verbose);
    mlmg.setMaxIter(max_iter);

    Print() << "diag_run_context: n_cell=" << n_cell
            << ", bc_mode=" << bc_mode
            << ", bc_face_types=(" << face_type(0) << "," << face_type(1)
            << "," << face_type(2) << "," << face_type(3) << ")"
            << ", robin_ab=[xlo(" << robin_a_xlo << "," << robin_b_xlo << ")"
            << ", xhi(" << robin_a_xhi << "," << robin_b_xhi << ")"
            << ", ylo(" << robin_a_ylo << "," << robin_b_ylo << ")"
            << ", yhi(" << robin_a_yhi << "," << robin_b_yhi << ")]"
            << ", robin_f_scale=[xlo(" << robin_f_scale_xlo << ")"
            << ", xhi(" << robin_f_scale_xhi << ")"
            << ", ylo(" << robin_f_scale_ylo << ")"
            << ", yhi(" << robin_f_scale_yhi << ")]"
            << ", eb_gn_scale=" << eb_gn_scale
            << ", eb_len_mode=" << eb_len_mode
            << ", eb_flux_scale=" << eb_flux_scale
            << ", diag_only=" << diag_only
            << ", periodic=(" << periodic_x << "," << periodic_y << ")"
            << ", rz_mode=" << rz_mode
            << ", eb_line=(" << eb_line_k << "," << eb_line_b << ")\n";

    if (diag_eb_flux_balance && !periodic_x && !periodic_y) {
        auto const dxc = geom.CellSizeArray();
        auto const plo_diag = geom.ProbLoArray();
        Box const nd_domain_diag = surroundingNodes(geom.Domain());
        int const ilo_diag = nd_domain_diag.smallEnd(0);
        Real q_total_raw = 0.0_rt;
        Real aeb_total = 0.0_rt;
        for (MFIter mfi(eb_gn_cc); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto lo = lbound(bx);
            auto hi = ubound(bx);
            Real const nrm_inv = Real(1.0) / std::sqrt(Real(1.0) + eb_line_k*eb_line_k);
            Real const nx = -eb_line_k * nrm_inv;
            Real const ny = nrm_inv;
            Real const a = -eb_line_k;
            Real const b = Real(1.0);
            Real const c = -eb_line_b;
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    Real const xlo_cell = plo_diag[0] + Real(i) * dxc[0];
                    Real const xhi_cell = xlo_cell + dxc[0];
                    Real const ylo_cell = plo_diag[1] + Real(j) * dxc[1];
                    Real const yhi_cell = ylo_cell + dxc[1];
                    std::vector<P2> ip;
                    line_rect_intersections(a, b, c, xlo_cell, xhi_cell, ylo_cell, yhi_cell, ip);
                    if (ip.size() < 2) { continue; }
                    P2 p0 = ip[0], p1 = ip[1];
                    Real dmax = Real(0.0);
                    for (int ii = 0; ii < static_cast<int>(ip.size()); ++ii) {
                        for (int jj = ii+1; jj < static_cast<int>(ip.size()); ++jj) {
                            Real const dxp = ip[ii].x - ip[jj].x;
                            Real const dyp = ip[ii].y - ip[jj].y;
                            Real const d2 = dxp*dxp + dyp*dyp;
                            if (d2 > dmax) { dmax = d2; p0 = ip[ii]; p1 = ip[jj]; }
                        }
                    }
                    Real const seg_len = std::sqrt(dmax);
                    if (seg_len <= Real(0.0)) { continue; }

                    Real const xc = Real(0.5) * (p0.x + p1.x);
                    Real const yc = Real(0.5) * (p0.y + p1.y);
                    Real const gn = eb_gn_scale * (dphi_dx_exact(xc, yc)*nx + dphi_dy_exact(xc, yc)*ny);
                    aeb_total += seg_len;
                    Real q = -sigma * gn * seg_len * eb_flux_scale;
                    if (rz_mode) {
                        Real const tx = (p1.x - p0.x) / seg_len;
                        Real const half_len = Real(0.5) * seg_len;
                        Real const gauss_absc = Real(0.57735026918962576451);
                        Real r_avg = Real(0.0);
                        for (int iq = 0; iq < 2; ++iq) {
                            Real sign = (iq == 0) ? Real(-1.0) : Real(1.0);
                            Real const xq = xc + sign * half_len * gauss_absc * tx;
                            Real rq = amrex::max(xq, Real(0.25) * dxc[0]);
                            r_avg += Real(0.5) * rq;
                        }
                        q *= r_avg;
                    }
                    q_total_raw += q;
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(q_total_raw);
        ParallelDescriptor::ReduceRealSum(aeb_total);

        MultiFab rhs_all(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_all.setVal(0.0_rt);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_all);

        MultiFab rhs_dom(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_dom.setVal(0.0_rt);
        linop.clearEBInhomogNeumann(0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_dom);
        linop.setEBInhomogNeumann(0, eb_gn_cc);

        MultiFab rhs_eb(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                        MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(rhs_eb, rhs_all, 0, 0, 1, 0);
        MultiFab::Subtract(rhs_eb, rhs_dom, 0, 0, 1, 0);

        MultiFab geom_on_rhs(rhs.boxArray(), rhs.DistributionMap(), 6, 0,
                             MFInfo().SetArena(The_Managed_Arena()));
        geom_on_rhs.ParallelCopy(eb_node_geom, 0, 0, 6);

        Real q_added = 0.0_rt;
        Real sum_vrz_eb_targets = 0.0_rt;
        for (MFIter mfi(rhs_eb); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ra = rhs_eb.const_array(mfi);
            auto const& ga = geom_on_rhs.const_array(mfi);
            auto lo = lbound(bx);
            auto hi = ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    Real V = ga(i,j,0,0);
                    Real const xnode = plo_diag[0] + Real(i) * dxc[0];
                    Real const ynode = plo_diag[1] + Real(j) * dxc[1];
                    if (V <= 0.0_rt || ynode - eb_line_k*xnode - eb_line_b > Real(0.0) ||
                        ra(i,j,0) == 0.0_rt) {
                        continue;
                    }
                    Real Veff = V;
                    if (rz_mode) {
                        Real rnode = plo_diag[0] + Real(i) * dxc[0];
                        Real rcv = (plo_diag[0] == Real(0.0) && i == ilo_diag)
                            ? Real(0.25) * dxc[0]
                            : amrex::max(rnode, Real(0.25) * dxc[0]);
                        Veff *= rcv;
                    }
                    q_added += Veff * ra(i,j,0);
                    sum_vrz_eb_targets += Veff;
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(q_added);
        ParallelDescriptor::ReduceRealSum(sum_vrz_eb_targets);
        Real eps_q_raw = std::abs(q_total_raw-q_added) / amrex::max(1.e-50_rt, std::abs(q_total_raw));
        Print() << "diag_eb_flux_balance: sum_V_RZ_eb_targets=" << sum_vrz_eb_targets
                << ", AEB_total=" << aeb_total
                << ", q_EB_total_raw=" << q_total_raw
                << ", q_EB_added=" << q_added
                << ", q_EB_diff_raw=" << (q_total_raw-q_added)
                << ", eps_q_raw=" << eps_q_raw << "\n";
    }

    ParmParse pp;
    int diag_periodic_folded_rhs = 1;
    int periodic_project_rhs_folded = 0;
    int diag_periodic_a1 = 1;
    int diag_periodic_raw_owner = 1;
    int mlmg_throw_exception = 1;
    pp.query("diag_periodic_folded_rhs", diag_periodic_folded_rhs);
    pp.query("periodic_project_rhs_folded", periodic_project_rhs_folded);
    pp.query("diag_periodic_a1", diag_periodic_a1);
    pp.query("diag_periodic_raw_owner", diag_periodic_raw_owner);
    pp.query("mlmg_throw_exception", mlmg_throw_exception);

    auto owner = OwnerMask(rhs, geom.periodicity());

    struct FoldedRHSStats {
        Real sum_v = 0.0_rt;
        Real sum_vb = 0.0_rt;
        Real sum_vabsb = 0.0_rt;
        Real mean = 0.0_rt;
        Real rel_compat = 0.0_rt;
    };
    auto folded_rhs_stats = [&] () -> FoldedRHSStats
    {
        FoldedRHSStats s;
        const Box nd = surroundingNodes(geom.Domain());
        int const ilo = nd.smallEnd(0);
        int const ihi = nd.bigEnd(0);
        int const jlo = nd.smallEnd(1);
        int const jhi = nd.bigEnd(1);
        int const iowner_hi = periodic_x ? (ihi-1) : ihi;
        int const jowner_hi = periodic_y ? (jhi-1) : jhi;
        Long const nx = static_cast<Long>(iowner_hi - ilo + 1);
        Long const ny = static_cast<Long>(jowner_hi - jlo + 1);
        std::size_t const nall = static_cast<std::size_t>(nx*ny);
        std::vector<Real> vfold(nall, 0.0_rt);
        std::vector<Real> vbfold(nall, 0.0_rt);
        std::vector<Real> vabsbfold(nall, 0.0_rt);

        auto idx = [=] (int i, int j) -> std::size_t {
            return static_cast<std::size_t>((i-ilo) + nx*(j-jlo));
        };

        auto const& levset = factory->getLevelSet();
        for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ra = rhs.const_array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            auto lo = lbound(bx);
            auto hi = ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    Real const V = ga(i,j,0,0);
                    if (V <= 0.0_rt || ls(i,j,0) > 0.0_rt) { continue; }
                    int io = i;
                    int jo = j;
                    if (periodic_x && io == ihi) { io = ilo; }
                    if (periodic_y && jo == jhi) { jo = jlo; }
                    auto const id = idx(io, jo);
                    Real const rv = ra(i,j,0);
                    vfold[id] += V;
                    vbfold[id] += V * rv;
                    vabsbfold[id] += V * std::abs(rv);
                }
            }
        }

        if (nall > 0) {
            ParallelDescriptor::ReduceRealSum(vfold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vbfold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vabsbfold.data(), static_cast<int>(nall));
        }

        for (std::size_t n = 0; n < nall; ++n) {
            if (vfold[n] > 0.0_rt) {
                s.sum_v += vfold[n];
                s.sum_vb += vbfold[n];
                s.sum_vabsb += vabsbfold[n];
            }
        }
        if (s.sum_v > 0.0_rt) {
            s.mean = s.sum_vb / s.sum_v;
        }
        s.rel_compat = std::abs(s.sum_vb) / amrex::max(1.e-50_rt, s.sum_vabsb);
        return s;
    };

    struct FoldedFieldStats {
        Real sum_v = 0.0_rt;
        Real sum_vf = 0.0_rt;
        Real sum_vabsf = 0.0_rt;
        Real linf = 0.0_rt;
        Real l2w = 0.0_rt;
        Real mean = 0.0_rt;
        Real rel_mean = 0.0_rt;
    };
    auto folded_field_stats = [&] (MultiFab const& mf) -> FoldedFieldStats
    {
        FoldedFieldStats s;
        const Box nd = surroundingNodes(geom.Domain());
        int const ilo = nd.smallEnd(0);
        int const ihi = nd.bigEnd(0);
        int const jlo = nd.smallEnd(1);
        int const jhi = nd.bigEnd(1);
        int const iowner_hi = periodic_x ? (ihi-1) : ihi;
        int const jowner_hi = periodic_y ? (jhi-1) : jhi;
        Long const nx = static_cast<Long>(iowner_hi - ilo + 1);
        Long const ny = static_cast<Long>(jowner_hi - jlo + 1);
        std::size_t const nall = static_cast<std::size_t>(nx*ny);
        std::vector<Real> vfold(nall, 0.0_rt);
        std::vector<Real> vffold(nall, 0.0_rt);
        std::vector<Real> vabsffold(nall, 0.0_rt);
        std::vector<Real> vf2fold(nall, 0.0_rt);

        auto idx = [=] (int i, int j) -> std::size_t {
            return static_cast<std::size_t>((i-ilo) + nx*(j-jlo));
        };

        auto const& levset = factory->getLevelSet();
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.const_array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            auto lo = lbound(bx);
            auto hi = ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    Real const V = ga(i,j,0,0);
                    if (V <= 0.0_rt || ls(i,j,0) > 0.0_rt) { continue; }
                    int io = i;
                    int jo = j;
                    if (periodic_x && io == ihi) { io = ilo; }
                    if (periodic_y && jo == jhi) { jo = jlo; }
                    auto const id = idx(io, jo);
                    Real const fv = fa(i,j,0);
                    vfold[id] += V;
                    vffold[id] += V * fv;
                    vabsffold[id] += V * std::abs(fv);
                    vf2fold[id] += V * fv * fv;
                }
            }
        }

        if (nall > 0) {
            ParallelDescriptor::ReduceRealSum(vfold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vffold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vabsffold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vf2fold.data(), static_cast<int>(nall));
        }

        for (std::size_t n = 0; n < nall; ++n) {
            if (vfold[n] > 0.0_rt) {
                s.sum_v += vfold[n];
                s.sum_vf += vffold[n];
                s.sum_vabsf += vabsffold[n];
                s.linf = amrex::max(s.linf, std::abs(vffold[n] / vfold[n]));
                s.l2w += vf2fold[n];
            }
        }
        if (s.sum_v > 0.0_rt) {
            s.mean = s.sum_vf / s.sum_v;
            s.l2w = std::sqrt(s.l2w / s.sum_v);
        }
        s.rel_mean = std::abs(s.sum_vf) / amrex::max(1.e-50_rt, s.sum_vabsf);
        return s;
    };

    struct MeanCompatStats {
        Real sum_v = 0.0_rt;
        Real sum_vf = 0.0_rt;
        Real sum_vabsf = 0.0_rt;
        Real mean = 0.0_rt;
        Real rel_compat = 0.0_rt;
    };
    auto raw_owner_stats = [&] (MultiFab const& mf, bool use_owner) -> MeanCompatStats
    {
        MeanCompatStats s;
        auto const& levset = factory->getLevelSet();
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.const_array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            auto const& oa = owner->const_array(mfi);
            auto lo = lbound(bx);
            auto hi = ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    if (use_owner && oa(i,j,0) == 0) { continue; }
                    Real const V = ga(i,j,0,0);
                    if (V <= 0.0_rt || ls(i,j,0) > 0.0_rt) { continue; }
                    Real const fv = fa(i,j,0);
                    s.sum_v += V;
                    s.sum_vf += V*fv;
                    s.sum_vabsf += V*std::abs(fv);
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(s.sum_v);
        ParallelDescriptor::ReduceRealSum(s.sum_vf);
        ParallelDescriptor::ReduceRealSum(s.sum_vabsf);
        if (s.sum_v > 0.0_rt) {
            s.mean = s.sum_vf / s.sum_v;
        }
        s.rel_compat = std::abs(s.sum_vf) / amrex::max(1.e-50_rt, s.sum_vabsf);
        return s;
    };

    auto print_all_space_stats = [&] (char const* tag, MultiFab const& mf)
    {
        auto const sr = raw_owner_stats(mf, false);
        auto const so = raw_owner_stats(mf, true);
        auto const sf = folded_field_stats(mf);
        Real dx_pair = 0.0_rt;
        Real dy_pair = 0.0_rt;
        if (periodic_x || periodic_y) {
            const Box nd = surroundingNodes(geom.Domain());
            int const ilo = nd.smallEnd(0);
            int const ihi = nd.bigEnd(0);
            int const jlo = nd.smallEnd(1);
            int const jhi = nd.bigEnd(1);
            int const iowner_hi = periodic_x ? (ihi-1) : ihi;
            int const jowner_hi = periodic_y ? (jhi-1) : jhi;
            Long const nx = static_cast<Long>(iowner_hi - ilo + 1);
            Long const ny = static_cast<Long>(jowner_hi - jlo + 1);
            std::vector<Real> xlo_v(ny, 0.0_rt), xhi_v(ny, 0.0_rt);
            std::vector<Real> ylo_v(nx, 0.0_rt), yhi_v(nx, 0.0_rt);
            std::vector<Long> xlo_n(ny, 0), xhi_n(ny, 0), ylo_n(nx, 0), yhi_n(nx, 0);
            auto jidx = [=] (int j) -> std::size_t { return static_cast<std::size_t>(j-jlo); };
            auto iidx = [=] (int i) -> std::size_t { return static_cast<std::size_t>(i-ilo); };
            auto const& levset = factory->getLevelSet();
            for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                auto const& fa = mf.const_array(mfi);
                auto const& ga = eb_node_geom.const_array(mfi);
                auto const& ls = levset.const_array(mfi);
                auto lo = lbound(bx);
                auto hi = ubound(bx);
                for (int j = lo.y; j <= hi.y; ++j) {
                    for (int i = lo.x; i <= hi.x; ++i) {
                        Real const V = ga(i,j,0,0);
                        if (V <= 0.0_rt || ls(i,j,0) > 0.0_rt) { continue; }
                        Real const fv = fa(i,j,0);
                        int io = (periodic_x && i == ihi) ? ilo : i;
                        int jo = (periodic_y && j == jhi) ? jlo : j;
                        if (periodic_x) {
                            if (i == ilo) {
                                auto const jj = jidx(jo);
                                xlo_v[jj] += fv; xlo_n[jj] += 1;
                            } else if (i == ihi) {
                                auto const jj = jidx(jo);
                                xhi_v[jj] += fv; xhi_n[jj] += 1;
                            }
                        }
                        if (periodic_y) {
                            if (j == jlo) {
                                auto const ii = iidx(io);
                                ylo_v[ii] += fv; ylo_n[ii] += 1;
                            } else if (j == jhi) {
                                auto const ii = iidx(io);
                                yhi_v[ii] += fv; yhi_n[ii] += 1;
                            }
                        }
                    }
                }
            }
            if (periodic_x && ny > 0) {
                ParallelDescriptor::ReduceRealSum(xlo_v.data(), static_cast<int>(ny));
                ParallelDescriptor::ReduceRealSum(xhi_v.data(), static_cast<int>(ny));
                ParallelDescriptor::ReduceLongSum(xlo_n.data(), static_cast<int>(ny));
                ParallelDescriptor::ReduceLongSum(xhi_n.data(), static_cast<int>(ny));
                for (std::size_t jj = 0; jj < static_cast<std::size_t>(ny); ++jj) {
                    if (xlo_n[jj] > 0 && xhi_n[jj] > 0) {
                        Real const vlo = xlo_v[jj]/static_cast<Real>(xlo_n[jj]);
                        Real const vhi = xhi_v[jj]/static_cast<Real>(xhi_n[jj]);
                        dx_pair = amrex::max(dx_pair, std::abs(vlo-vhi));
                    }
                }
            }
            if (periodic_y && nx > 0) {
                ParallelDescriptor::ReduceRealSum(ylo_v.data(), static_cast<int>(nx));
                ParallelDescriptor::ReduceRealSum(yhi_v.data(), static_cast<int>(nx));
                ParallelDescriptor::ReduceLongSum(ylo_n.data(), static_cast<int>(nx));
                ParallelDescriptor::ReduceLongSum(yhi_n.data(), static_cast<int>(nx));
                for (std::size_t ii = 0; ii < static_cast<std::size_t>(nx); ++ii) {
                    if (ylo_n[ii] > 0 && yhi_n[ii] > 0) {
                        Real const vlo = ylo_v[ii]/static_cast<Real>(ylo_n[ii]);
                        Real const vhi = yhi_v[ii]/static_cast<Real>(yhi_n[ii]);
                        dy_pair = amrex::max(dy_pair, std::abs(vlo-vhi));
                    }
                }
            }
        }
        Print() << tag
                << ": raw(sumV=" << sr.sum_v << ", sumVf=" << sr.sum_vf
                << ", mean=" << sr.mean << ", rel=" << sr.rel_compat << ")"
                << ", owner(sumV=" << so.sum_v << ", sumVf=" << so.sum_vf
                << ", mean=" << so.mean << ", rel=" << so.rel_compat << ")"
                << ", folded(sumV=" << sf.sum_v << ", sumVf=" << sf.sum_vf
                << ", mean=" << sf.mean << ", rel=" << sf.rel_mean << ")"
                << ", pair(Dx=" << dx_pair << ", Dy=" << dy_pair << ")\n";
    };

    if (periodic_x || periodic_y) {
        auto s0 = folded_rhs_stats();
        if (diag_periodic_folded_rhs) {
            Print() << "diag_periodic_rhs_folded(before): sumV=" << s0.sum_v
                    << ", sumVb=" << s0.sum_vb
                    << ", mean=" << s0.mean
                    << ", rel_compat=" << s0.rel_compat << "\n";
        }
        if (periodic_project_rhs_folded) {
            auto const& levset = factory->getLevelSet();
            Real const mean = s0.mean;
            for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                auto const& ra = rhs.array(mfi);
                auto const& ga = eb_node_geom.const_array(mfi);
                auto const& ls = levset.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    if (ga(i,j,k,0) > 0.0_rt && ls(i,j,k) <= 0.0_rt) {
                        ra(i,j,k) -= mean;
                    }
                });
            }
            auto s1 = folded_rhs_stats();
            Print() << "diag_periodic_rhs_folded(after projection): sumV=" << s1.sum_v
                    << ", sumVb=" << s1.sum_vb
                    << ", mean=" << s1.mean
                    << ", rel_compat=" << s1.rel_compat << "\n";
        }
        if (diag_periodic_raw_owner) {
            print_all_space_stats("diag_periodic_rhs_spaces(before)", rhs);
        }
    }

    // Consistency diagnostic: A(phi_exact)-rhs
    MultiFab ex(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
    MultiFab ap(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(ex); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& a = ex.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real x = plo[0] + Real(i)*dx[0];
            Real y = plo[1] + Real(j)*dx[1];
            a(i,j,k) = phi_exact(x,y);
        });
    }
    ex.FillBoundary(geom.periodicity());
    Vector<MultiFab*> vo{&ap};
    Vector<MultiFab*> vi{&ex};
    mlmg.apply(vo, vi);
    MultiFab::Subtract(ap, rhs, 0, 0, 1, 0);
    Real ainf = ap.norm0(0);
    Print() << "diag_apply_exact: ||A(phi_exact)-rhs||_inf = " << ainf << "\n";

    if ((periodic_x || periodic_y) && diag_periodic_a1) {
        MultiFab one(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab aone(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        auto const& levset = factory->getLevelSet();
        for (MFIter mfi(one); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& oa = one.array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                oa(i,j,k) = (ga(i,j,k,0) > 0.0_rt && ls(i,j,k) <= 0.0_rt) ? 1.0_rt : 0.0_rt;
            });
        }
        Vector<MultiFab*> vo1{&aone};
        Vector<MultiFab*> vi1{&one};
        mlmg.apply(vo1, vi1);
        auto sA1 = folded_field_stats(aone);
        Print() << "diag_periodic_A1_folded: linf=" << sA1.linf
                << ", l2w=" << sA1.l2w
                << ", mean=" << sA1.mean
                << ", rel_mean=" << sA1.rel_mean << "\n";
    }

    if (diag_only) {
        Print() << "diag_only=1: skip MLMG solve after diagnostics.\n";
        return;
    }

    // residual with current initial guess (before solve): r = rhs - A(phi)
    if (periodic_x || periodic_y) {
        MultiFab aphi(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab r0(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        Vector<MultiFab*> vo0{&aphi};
        Vector<MultiFab*> vi0{&phi};
        mlmg.apply(vo0, vi0);
        MultiFab::Copy(r0, rhs, 0, 0, 1, 0);
        MultiFab::Subtract(r0, aphi, 0, 0, 1, 0);
        if (diag_periodic_raw_owner) {
            print_all_space_stats("diag_periodic_residual_spaces(before)", r0);
        }
    }

    Vector<MultiFab*> pphi{&phi};
    Vector<MultiFab const*> prhs{&rhs};
    mlmg.setThrowException(mlmg_throw_exception != 0);
    Real resid = 0.0_rt;
    bool solve_ok = true;
    try {
        resid = mlmg.solve(pphi, prhs, rel_tol, abs_tol);
    } catch (std::exception const& e) {
        solve_ok = false;
        Print() << "mlmg_exception: " << e.what() << "\n";
    }
    if (solve_ok) {
        Print() << "solve residual = " << resid << "\n";
    }
    if (periodic_x || periodic_y) {
        MultiFab aphi(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        MultiFab r1(phi.boxArray(), phi.DistributionMap(), 1, 0, MFInfo{}, *factory);
        Vector<MultiFab*> vo1{&aphi};
        Vector<MultiFab*> vi1{&phi};
        mlmg.apply(vo1, vi1);
        MultiFab::Copy(r1, rhs, 0, 0, 1, 0);
        MultiFab::Subtract(r1, aphi, 0, 0, 1, 0);
        if (diag_periodic_raw_owner) {
            print_all_space_stats("diag_periodic_residual_spaces(after)", r1);
        }
    }
}

void MyTest::dumpGeom() const
{
    Box nd_domain = surroundingNodes(geom.Domain());
    auto const& levset = factory->getLevelSet();

    Long n_all = 0, n_fluid = 0, n_cut = 0;
    Real vmin = 1.e300_rt, vmax = -1.e300_rt;
    Real aeb_sum = 0.0_rt;
    auto dx = geom.CellSizeArray();

    for (MFIter mfi(eb_node_geom); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& g = eb_node_geom.const_array(mfi);
        auto const& ls = levset.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                ++n_all;
                Real V = g(i,j,0,0);
                vmin = amrex::min(vmin, V);
                vmax = amrex::max(vmax, V);
                if (ls(i,j,0) <= 0.0_rt) { ++n_fluid; }
                if (g(i,j,0,5) > 0.0_rt) { ++n_cut; aeb_sum += g(i,j,0,5); }
            }
        }
    }
    ParallelDescriptor::ReduceLongSum(n_all);
    ParallelDescriptor::ReduceLongSum(n_fluid);
    ParallelDescriptor::ReduceLongSum(n_cut);
    ParallelDescriptor::ReduceRealMin(vmin);
    ParallelDescriptor::ReduceRealMax(vmax);
    ParallelDescriptor::ReduceRealSum(aeb_sum);

    Print() << "\n=== NodeEB_Neumann_Mix: geometry dump ===\n";
    Print() << "n_all=" << n_all << ", n_fluid(levset<=0)=" << n_fluid
            << ", n_cut(Aeb>0)=" << n_cut << "\n";
    Print() << "V range = [" << vmin << ", " << vmax << "], sum(Aeb)=" << aeb_sum << "\n";

    if ((n_cell <= 16) && (!do_solve)) {
        auto val_at = [&] (int i, int j, int comp) -> Real
        {
            for (MFIter mfi(eb_node_geom); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                if (!bx.contains(IntVect(i,j))) { continue; }
                auto const& g = eb_node_geom.const_array(mfi);
                if (comp == 0) { return g(i,j,0,0) / (dx[0]*dx[1]); }
                if (comp == 1) { return g(i,j,0,1) / dx[1]; }
                if (comp == 2) { return g(i,j,0,2) / dx[1]; }
                if (comp == 3) { return g(i,j,0,3) / dx[0]; }
                if (comp == 4) { return g(i,j,0,4) / dx[0]; }
                return g(i,j,0,5);
            }
            return 0.0_rt;
        };

        auto print_table = [&] (int comp, char const* name)
        {
            Print() << "\n[" << name << "] (x: columns, y: rows)\n";
            Print() << "y\\x ";
            for (int i = nd_domain.smallEnd(0); i <= nd_domain.bigEnd(0); ++i) {
                Print() << std::setw(10) << i;
            }
            Print() << "\n";

            for (int j = nd_domain.bigEnd(1); j >= nd_domain.smallEnd(1); --j) {
                Print() << std::setw(3) << j << " ";
                for (int i = nd_domain.smallEnd(0); i <= nd_domain.bigEnd(0); ++i) {
                    Print() << std::setw(10) << std::fixed << std::setprecision(4)
                            << val_at(i,j,comp);
                }
                Print() << "\n";
            }
        };

        print_table(0, "V");
        print_table(1, "Axm");
        print_table(2, "Axp");
        print_table(3, "Aym");
        print_table(4, "Ayp");
        print_table(5, "Aeb");
    }

}

void MyTest::checkError() const
{
    if (!do_solve) {
        Print() << "checkError skipped (do_solve=0)\n";
        return;
    }

    MultiFab ex(phi.boxArray(), phi.DistributionMap(), 1, 0,
                MFInfo().SetArena(The_Managed_Arena()), *factory);
    MultiFab err(phi.boxArray(), phi.DistributionMap(), 1, 0,
                 MFInfo().SetArena(The_Managed_Arena()), *factory);

    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(ex); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& a = ex.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real x = plo[0] + Real(i)*dx[0];
            Real y = plo[1] + Real(j)*dx[1];
            a(i,j,k) = phi_exact(x,y);
        });
    }

    MultiFab::Copy(err, phi, 0, 0, 1, 0);
    MultiFab::Subtract(err, ex, 0, 0, 1, 0);

    auto owner = OwnerMask(phi, geom.periodicity());
    auto const& levset = factory->getLevelSet();
    for (MFIter mfi(err); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = err.array(mfi);
        auto const& ra = ex.array(mfi);
        auto const& oa = owner->const_array(mfi);
        auto const& ls = levset.const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (oa(i,j,k) == 0 || ls(i,j,k) > 0.0_rt) {
                ea(i,j,k) = 0.0_rt;
                ra(i,j,k) = 0.0_rt;
            }
        });
    }

    Real err_inf = err.norm0(0);
    Real ref_inf = ex.norm0(0);
    Real rel_inf = err_inf / amrex::max(1.e-50_rt, ref_inf);

    Real err_l2_raw = MultiFab::Dot(err, 0, err, 0, 1, 0);
    Real ref_l2_raw = MultiFab::Dot(ex, 0, ex, 0, 1, 0);
    Real rel_l2_raw = std::sqrt(err_l2_raw) / amrex::max(1.e-50_rt, std::sqrt(ref_l2_raw));

    // Volume-weighted L2 norm on active unknowns: dmsk==0 && V>0.
    Real err_l2_v_num = 0.0_rt;
    Real err_l2_v_den = 0.0_rt;
    Real axis_max_err = 0.0_rt;
    Real local_max_abs_err = -1.0_rt;
    int local_max_i = 0;
    int local_max_j = 0;
    int local_max_dmsk = -999;
    Real local_max_V = 0.0_rt;
    int local_max_category = -1; // 0 interior, 1 phys-bdry, 2 corner, 3 near-EB
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo_nd = nd.smallEnd(0);
    Real const h = amrex::min(dx[0], dx[1]);
    Real const inv_nrm = Real(1.0) / std::sqrt(Real(1.0) + eb_line_k*eb_line_k);
    constexpr int nbucket = 5;
    Long bucket_n[nbucket] = {0,0,0,0,0};
    Real bucket_v[nbucket] = {0.0_rt,0.0_rt,0.0_rt,0.0_rt,0.0_rt};
    Real bucket_e2[nbucket] = {0.0_rt,0.0_rt,0.0_rt,0.0_rt,0.0_rt};
    Real bucket_emax[nbucket] = {0.0_rt,0.0_rt,0.0_rt,0.0_rt,0.0_rt};

    struct ErrPt {
        Real eabs = -1.0_rt;
        int i = 0;
        int j = 0;
        Real x = 0.0_rt;
        Real y = 0.0_rt;
        Real V = 0.0_rt;
        Real d = 0.0_rt;
        int category = -1;
    };
    std::vector<ErrPt> local_pts;
    local_pts.reserve((diag_top_error_points != 0) ? 4096 : 0);
    for (MFIter mfi(err); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = err.const_array(mfi);
        auto const& ra = ex.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                Real x = plo[0] + Real(i)*dx[0];
                Real y = plo[1] + Real(j)*dx[1];
                bool const owner_node =
                    (!periodic_x || i != nd.bigEnd(0)) &&
                    (!periodic_y || j != nd.bigEnd(1));
                if (!owner_node || y - eb_line_k*x - eb_line_b > Real(0.0)) { continue; }
                Real V = ga(i,j,0,0);
                if (V <= 0.0_rt) { continue; }
                Real Veff = V;
                if (rz_mode) {
                    Real rnode = plo[0] + Real(i) * dx[0];
                    Real rcv = (plo[0] == Real(0.0) && i == ilo_nd)
                        ? Real(0.25) * dx[0]
                        : amrex::max(rnode, Real(0.25) * dx[0]);
                    Veff *= rcv;
                }
                Real e = ea(i,j,0);
                Real r = ra(i,j,0);
                err_l2_v_num += Veff * e * e;
                err_l2_v_den += Veff * r * r;

                Real d = std::abs(y - eb_line_k*x - eb_line_b) * inv_nrm;
                int ib = 4;
                if (d < h) { ib = 0; }
                else if (d < 2.0_rt*h) { ib = 1; }
                else if (d < 4.0_rt*h) { ib = 2; }
                else if (d < 8.0_rt*h) { ib = 3; }
                ++bucket_n[ib];
                bucket_v[ib] += Veff;
                Real ae2 = e*e;
                bucket_e2[ib] += Veff * ae2;

                Real ae = std::abs(e);
                if (rz_mode && x < plo[0] + Real(2.0)*dx[0]) {
                    axis_max_err = amrex::max(axis_max_err, ae);
                }
                bucket_emax[ib] = amrex::max(bucket_emax[ib], ae);
                if (ae > local_max_abs_err) {
                    local_max_abs_err = ae;
                    local_max_i = i;
                    local_max_j = j;
                    local_max_dmsk = 0;
                    local_max_V = V;
                    bool on_x = (i == nd.smallEnd(0) || i == nd.bigEnd(0));
                    bool on_y = (j == nd.smallEnd(1) || j == nd.bigEnd(1));
                    bool near_eb = (d < 2.0_rt*h) || (ga(i,j,0,5) > 0.0_rt);
                    if (!near_eb) {
                        int const ni[4] = {i-1, i+1, i, i};
                        int const nj[4] = {j, j, j-1, j+1};
                        for (int n = 0; n < 4; ++n) {
                            int ii = ni[n];
                            int jj = nj[n];
                            if (ii < nd.smallEnd(0) || ii > nd.bigEnd(0) ||
                                jj < nd.smallEnd(1) || jj > nd.bigEnd(1)) { continue; }
                            near_eb = near_eb || (ga(ii,jj,0,5) > 0.0_rt);
                        }
                    }
                    if (near_eb) {
                        local_max_category = 3;
                    } else if (on_x && on_y) {
                        local_max_category = 2;
                    } else if (on_x || on_y) {
                        local_max_category = 1;
                    } else {
                        local_max_category = 0;
                    }
                }

                if (diag_top_error_points) {
                    bool on_x = (i == nd.smallEnd(0) || i == nd.bigEnd(0));
                    bool on_y = (j == nd.smallEnd(1) || j == nd.bigEnd(1));
                    int cat = 0;
                    if (d < 2.0_rt*h || ga(i,j,0,5) > 0.0_rt) {
                        cat = 3;
                    } else if (on_x && on_y) {
                        cat = 2;
                    } else if (on_x || on_y) {
                        cat = 1;
                    }
                    local_pts.push_back(ErrPt{ae, i, j, x, y, V, d, cat});
                }
            }
        }
    }
    ParallelDescriptor::ReduceRealSum(err_l2_v_num);
    ParallelDescriptor::ReduceRealSum(err_l2_v_den);
    ParallelDescriptor::ReduceRealMax(axis_max_err);
    Real rel_l2_v = std::sqrt(err_l2_v_num) / amrex::max(1.e-50_rt, std::sqrt(err_l2_v_den));
    for (int b = 0; b < nbucket; ++b) {
        ParallelDescriptor::ReduceLongSum(bucket_n[b]);
        ParallelDescriptor::ReduceRealSum(bucket_v[b]);
        ParallelDescriptor::ReduceRealSum(bucket_e2[b]);
        ParallelDescriptor::ReduceRealMax(bucket_emax[b]);
    }

    // Global max-error location and metadata.
    Real global_max_abs_err = local_max_abs_err;
    ParallelDescriptor::ReduceRealMax(global_max_abs_err);
    int owner_rank = -1;
    int myproc = ParallelDescriptor::MyProc();
    if (global_max_abs_err >= 0.0_rt &&
        std::abs(local_max_abs_err - global_max_abs_err) <= 1.e-20_rt) {
        owner_rank = myproc;
    }
    ParallelDescriptor::ReduceIntMax(owner_rank);
    std::array<Real,9> max_payload{{0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, 0.0_rt, -999.0_rt, -1.0_rt, 0.0_rt}};
    if (myproc == owner_rank) {
        Real x = plo[0] + Real(local_max_i)*dx[0];
        Real y = plo[1] + Real(local_max_j)*dx[1];
        Real d = std::abs(y - eb_line_k*x - eb_line_b) * inv_nrm;
        max_payload = {{Real(local_max_i), Real(local_max_j), x, y, local_max_abs_err, local_max_V,
                        Real(local_max_dmsk), Real(local_max_category), d}};
    }
    ParallelDescriptor::Bcast(max_payload.data(), static_cast<int>(max_payload.size()),
                              owner_rank >= 0 ? owner_rank : ParallelDescriptor::IOProcessorNumber());

    auto category_name = [] (int c) -> const char*
    {
        if (c == 0) return "interior";
        if (c == 1) return "phys_boundary";
        if (c == 2) return "corner";
        if (c == 3) return "near_EB";
        return "unknown";
    };

    Print() << "relLinf = " << rel_inf << "\n";
    Print() << "relL2_raw = " << rel_l2_raw << "\n";
    Print() << "relL2_V   = " << rel_l2_v << "\n";
    if (rz_mode) {
        Print() << "relL2_Vr = " << rel_l2_v << "\n";
        Print() << "diag_axis_error: max_abs_r_lt_2h=" << axis_max_err << "\n";
    }
    // Keep legacy key for existing scripts.
    Print() << "relL2   = " << rel_l2_raw << "\n";
    Real boverh = eb_line_b / h;
    Real phase = boverh - std::floor(boverh);
    Print() << "diag_eb_phase: h=" << h
            << ", eb_line_k=" << eb_line_k
            << ", eb_line_b=" << eb_line_b
            << ", b_over_h=" << boverh
            << ", frac(b_over_h)=" << phase << "\n";
    Print() << "diag_max_error: |e|max=" << max_payload[4]
            << ", i=" << static_cast<int>(max_payload[0])
            << ", j=" << static_cast<int>(max_payload[1])
            << ", x=" << max_payload[2]
            << ", y=" << max_payload[3]
            << ", V=" << max_payload[5]
            << ", d=" << max_payload[8]
            << ", dmsk=" << static_cast<int>(max_payload[6])
            << ", category=" << category_name(static_cast<int>(max_payload[7])) << "\n";

    if (diag_eb_error_buckets) {
        Print() << "diag_eb_error_buckets: denom(sum V e^2)=" << err_l2_v_num << "\n";
        auto bname = [] (int b) -> const char*
        {
            if (b == 0) return "[0,h)";
            if (b == 1) return "[h,2h)";
            if (b == 2) return "[2h,4h)";
            if (b == 3) return "[4h,8h)";
            return "[8h,inf)";
        };
        for (int b = 0; b < nbucket; ++b) {
            Real contrib = (err_l2_v_num > 0.0_rt) ? (bucket_e2[b] / err_l2_v_num) : 0.0_rt;
            Real l2b = std::sqrt(amrex::max(bucket_e2[b], 0.0_rt));
            Print() << "  bucket " << bname(b)
                    << ": N=" << bucket_n[b]
                    << ", Vsum=" << bucket_v[b]
                    << ", L2V_bucket=" << l2b
                    << ", contribution=" << contrib
                    << ", max|e|=" << bucket_emax[b] << "\n";
        }
    }

    if (diag_top_error_points) {
        int topn = amrex::max(1, diag_top_error_n);
        std::vector<int> used(local_pts.size(), 0);
        Print() << "diag_top_error_points: topN=" << topn << "\n";
        for (int it = 0; it < topn; ++it) {
            int lidx = -1;
            Real le = -std::numeric_limits<Real>::infinity();
            for (int m = 0; m < static_cast<int>(local_pts.size()); ++m) {
                if (!used[m] && local_pts[m].eabs > le) {
                    le = local_pts[m].eabs;
                    lidx = m;
                }
            }
            Real ge = le;
            ParallelDescriptor::ReduceRealMax(ge);
            if (!(ge > 0.0_rt)) { break; }
            int wrank = -1;
            if (lidx >= 0 && std::abs(le-ge) <= 1.e-20_rt) { wrank = myproc; }
            ParallelDescriptor::ReduceIntMax(wrank);
            std::array<Real,8> p{{-1.0_rt,-1.0_rt,0.0_rt,0.0_rt,0.0_rt,0.0_rt,0.0_rt,-1.0_rt}};
            if (myproc == wrank && lidx >= 0) {
                auto const& q = local_pts[lidx];
                p = {{Real(q.i), Real(q.j), q.x, q.y, q.eabs, q.V, q.d, Real(q.category)}};
                used[lidx] = 1;
            }
            ParallelDescriptor::Bcast(p.data(), static_cast<int>(p.size()),
                                      wrank >= 0 ? wrank : ParallelDescriptor::IOProcessorNumber());
            Print() << "  #" << (it+1)
                    << ": i=" << static_cast<int>(p[0])
                    << ", j=" << static_cast<int>(p[1])
                    << ", x=" << p[2]
                    << ", y=" << p[3]
                    << ", |e|=" << p[4]
                    << ", V=" << p[5]
                    << ", d=" << p[6]
                    << ", category=" << category_name(static_cast<int>(p[7])) << "\n";
        }
    }
}
