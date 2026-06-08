#include "MyTest.H"

#include <AMReX.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Arena.H>
#include <AMReX_BLassert.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Union.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuControl.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MLEBNodeFVLaplacian.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

using namespace amrex;

namespace {

Real overlap (Real alo, Real ahi, Real blo, Real bhi) noexcept
{
    return amrex::max(Real(0.0), amrex::min(ahi,bhi) - amrex::max(alo,blo));
}

bool contains (Real lo, Real hi, Real x, Real eps) noexcept
{
    return x >= lo-eps && x <= hi+eps;
}

std::string fmt (Real v)
{
    std::ostringstream os;
    os << std::scientific << std::setprecision(12) << v;
    return os.str();
}

} // namespace

void
MyTest::run ()
{
    readParameters();
    checkInputs();
    buildGeometry();
    if (hall_verbosity >= 2) {
        printSummary();
    }
    if (check_eb2 || hall_verbosity >= 2) {
        checkEB2CutCells();
    }
    if (hall_diag_coarse) {
        printCoarseDiagnostics();
    }
    if (print_geometry) {
        printMaps();
    }
    if (do_solve) {
        solveMMS();
    }
}

void
MyTest::readParameters ()
{
    ParmParse pp;
    pp.query("n_cell_r", nr);
    pp.query("n_cell_z", nz);
    pp.query("r_lo", rlo);
    pp.query("r_hi", rhi);
    pp.query("z_lo", zlo);
    pp.query("z_hi", zhi);
    pp.query("hall_out", out);
    pp.query("hall_lob", lob);
    pp.query("hall_hib", hib);
    pp.query("hall_print_geometry", print_geometry);
    pp.query("hall_check_eb2", check_eb2);
    pp.query("hall_align_tol", align_tol);
    pp.query("do_solve", do_solve);
    pp.query("max_grid_size", max_grid_size);
    pp.query("max_coarsening_level", max_coarsening_level);
    pp.query("do_semicoarsening", do_semicoarsening);
    pp.query("max_semicoarsening_level", max_semicoarsening_level);
    pp.query("semicoarsening_direction", semicoarsening_direction);
    pp.query("verbose", verbose);
    pp.query("bottom_verbose", bottom_verbose);
    pp.query("hall_verbosity", hall_verbosity);
    pp.query("max_iter", max_iter);
    pp.query("rel_tol", rel_tol);
    pp.query("abs_tol", abs_tol);
    pp.query("sigma", sigma);
    pp.query("eb_gn_scale", eb_gn_scale);
    pp.query("eb_len_mode", eb_len_mode);
    pp.query("eb_flux_scale", eb_flux_scale);
    pp.query("hall_eb_bc_type", hall_eb_bc_type);
    pp.query("hall_eb_robin_a0", hall_eb_robin_a0);
    pp.query("hall_eb_robin_a1", hall_eb_robin_a1);
    pp.query("hall_eb_robin_b0", hall_eb_robin_b0);
    pp.query("hall_eb_robin_b1", hall_eb_robin_b1);
    pp.query("diag_eb_flux_balance", diag_eb_flux_balance);
    pp.query("hall_diag_coarse", hall_diag_coarse);
    pp.query("hall_diag_coarse_max_level", hall_diag_coarse_max_level);
    pp.query("hall_use_analytic_coarse_geom", hall_use_analytic_coarse_geom);
    pp.query("hall_robin_zhi", hall_robin_zhi);
    pp.query("hall_robin_rhi", hall_robin_rhi);
    pp.query("hall_robin_a_zhi", hall_robin_a_zhi);
    pp.query("hall_robin_b_zhi", hall_robin_b_zhi);
    pp.query("hall_robin_a_rhi", hall_robin_a_rhi);
    pp.query("hall_robin_b_rhi", hall_robin_b_rhi);
    pp.query("hall_mms_case", hall_mms_case);
    pp.query("hall_mms_phi_c", hall_mms_phi_c);
    pp.query("hall_mms_A_r", hall_mms_A_r);
    pp.query("hall_mms_A_z", hall_mms_A_z);
    pp.query("hall_mms_A_rz", hall_mms_A_rz);
    pp.query("hall_mms_A_s", hall_mms_A_s);
    pp.query("hall_mms_A_e", hall_mms_A_e);
    pp.query("hall_mms_w_e", hall_mms_w_e);
    pp.query("hall_mms_A_p", hall_mms_A_p);
    pp.query("hall_mms_z_c", hall_mms_z_c);
    pp.query("hall_mms_rho_c", hall_mms_rho_c);
    pp.query("hall_mms_lambda_z", hall_mms_lambda_z);
    pp.query("hall_mms_lambda_r", hall_mms_lambda_r);
    pp.query("hall_mms_A_c", hall_mms_A_c);
    pp.query("hall_mms_delta_r", hall_mms_delta_r);
    pp.query("hall_mms_delta_z", hall_mms_delta_z);
    pp.query("hall_pic_source_smoke", hall_pic_source_smoke);
    pp.query("hall_source_mode", hall_source_mode);
    pp.query("hall_source_amp", hall_source_amp);
    pp.query("hall_source_lambda_r", hall_source_lambda_r);
    pp.query("hall_source_lambda_z", hall_source_lambda_z);
    pp.query("hall_source_exit_lambda", hall_source_exit_lambda);
    pp.query("hall_repeat_solve", hall_repeat_solve);
    pp.query("hall_repeat_count", hall_repeat_count);
    pp.query("hall_vary_source", hall_vary_source);
    pp.query("hall_source_alpha", hall_source_alpha);
    pp.query("hall_source_period", hall_source_period);
    pp.query("hall_vary_eb_robin", hall_vary_eb_robin);
    pp.query("hall_eb_robin_vary_a_amp", hall_eb_robin_vary_a_amp);
    pp.query("hall_eb_robin_vary_b_amp", hall_eb_robin_vary_b_amp);
    pp.query("hall_eb_robin_vary_period", hall_eb_robin_vary_period);
    pp.query("hall_apply_exact_diag", hall_apply_exact_diag);
    pp.query("hall_apply_exact_diag_only", hall_apply_exact_diag_only);
    pp.query("hall_tol_ref_diag", hall_tol_ref_diag);
    pp.query("hall_ref_tol", hall_ref_tol);
}

void
MyTest::checkInputs ()
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nr > 0 && nz > 0, "n_cell_r/n_cell_z must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rlo == Real(0.0), "Hall RZ geometry expects r_lo = 0 in this stage");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rhi > rlo && zhi > zlo, "Invalid domain bounds");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(zlo < out && out < zhi, "hall_out must be inside z domain");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rlo < lob && lob < hib && hib < rhi,
                                     "Require 0=r_lo < hall_lob < hall_hib < r_hi");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_mms_case >= 0 && hall_mms_case <= 3,
                                     "hall_mms_case must be in [0,3]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_mode >= 0 && hall_source_mode <= 3,
                                     "hall_source_mode must be in [0,3]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_mms_w_e > Real(0.0) &&
                                     hall_mms_lambda_z > Real(0.0) &&
                                     hall_mms_lambda_r > Real(0.0) &&
                                     hall_mms_delta_r > Real(0.0) &&
                                     hall_mms_delta_z > Real(0.0),
                                     "Hall MMS widths must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_lambda_r > Real(0.0) &&
                                     hall_source_lambda_z > Real(0.0) &&
                                     hall_source_exit_lambda > Real(0.0),
                                     "Hall source widths must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_repeat_count > 0,
                                     "hall_repeat_count must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_period > 0,
                                     "hall_source_period must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_vary_period > 0,
                                     "hall_eb_robin_vary_period must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_eb_robin_vary_a_amp) < Real(1.0) &&
                                     std::abs(hall_eb_robin_vary_b_amp) < Real(1.0),
                                     "Hall EB Robin vary amplitudes must satisfy |amp|<1");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_ref_tol > Real(0.0),
                                     "hall_ref_tol must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_bc_type >= 0 && hall_eb_bc_type <= 2,
                                     "hall_eb_bc_type must be 0, 1, or 2");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hall_pic_source_smoke || hall_eb_bc_type == 0,
                                     "hall_pic_source_smoke currently supports only EB Neumann");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hall_vary_eb_robin || hall_eb_bc_type == 2,
                                     "hall_vary_eb_robin requires hall_eb_bc_type=2");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(hall_vary_eb_robin && hall_pic_source_smoke),
                                     "hall_vary_eb_robin uses the MMS exact solution, not PIC smoke mode");
    if (hall_eb_bc_type == 2) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_a0 > Real(0.0) &&
                                         std::abs(hall_eb_robin_a1) < Real(1.0),
                                         "Hall EB Robin requires a0>0 and |a1|<1");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_b0 > Real(0.0) &&
                                         std::abs(hall_eb_robin_b1) < Real(1.0),
                                         "Hall EB Robin requires b0>0 and |b1|<1");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_semicoarsening_level >= 0,
                                     "max_semicoarsening_level must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(semicoarsening_direction >= -1 &&
                                     semicoarsening_direction < AMREX_SPACEDIM,
                                     "semicoarsening_direction must be -1 or a valid AMReX direction");

    dr = (rhi-rlo)/Real(nr);
    dz = (zhi-zlo)/Real(nz);

    auto integer_index = [this] (Real x, Real x0, Real dx, char const* name) -> int {
        Real idx = (x-x0)/dx;
        Real ridx = std::round(idx);
        Real err = std::abs(idx-ridx);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(err < align_tol,
            std::string(name) + " is not aligned with cell faces: index=" + fmt(idx));
        return static_cast<int>(ridx);
    };

    ilob = integer_index(lob, rlo, dr, "hall_lob");
    ihib = integer_index(hib, rlo, dr, "hall_hib");
    jout = integer_index(out, zlo, dz, "hall_out");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(0 < ilob && ilob < ihib && ihib < nr,
                                     "Invalid aligned lob/hib cell-face indices");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(0 < jout && jout < nz,
                                     "Invalid aligned out cell-face index");
}

void
MyTest::buildGeometry ()
{
    nodes.assign((nr+1)*(nz+1), NodeGeom{});
    cell_type.assign(nr*nz, 'X');

    buildCellMap();
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            computeNode(i,j);
        }
    }
    computeSegments();
}

int
MyTest::classifyEBSegment (Real r, Real z) const noexcept
{
    Real eps = Real(32.0) * std::numeric_limits<Real>::epsilon();
    eps = amrex::max(eps, Real(1.e-9)*amrex::max(dr,dz));
    if (std::abs(r-lob) < eps && z >= zlo-eps && z <= out+eps) { return 0; }
    if (std::abs(r-hib) < eps && z >= zlo-eps && z <= out+eps) { return 1; }
    if (std::abs(z-out) < eps && r >= rlo-eps && r <= lob+eps) { return 2; }
    if (std::abs(z-out) < eps && r >= hib-eps && r <= rhi+eps) { return 3; }
    return -1;
}

int
MyTest::classifyPhysicalBoundaryEB (Real r, Real z) const noexcept
{
    Real eps = Real(32.0) * std::numeric_limits<Real>::epsilon();
    eps = amrex::max(eps, Real(1.e-9)*amrex::max(dr,dz));
    if (std::abs(r-rlo) < eps) { return 0; }
    if (std::abs(r-rhi) < eps) { return 1; }
    if (std::abs(z-zlo) < eps) { return 2; }
    if (std::abs(z-zhi) < eps) { return 3; }
    return -1;
}

Real
MyTest::expectedNormalDot (int seg, Real nr_in, Real nz_in) const noexcept
{
    if (seg == 0) { return -nr_in; }
    if (seg == 1) { return  nr_in; }
    if (seg == 2 || seg == 3) { return -nz_in; }
    return Real(0.0);
}

Real
MyTest::eb2BoxGrow () const noexcept
{
    return amrex::max(rhi-rlo, zhi-zlo);
}

void
MyTest::buildEB2IndexSpace () const
{
    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)},
                   {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)},
                    {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    if (do_semicoarsening == 0) {
        EB2::Build(gshop, geom, 0, max_coarsening_level);
    } else {
        Vector<Geometry> mg_geoms;
        mg_geoms.push_back(geom);

        Geometry cgeom = geom;
        Box cdom = geom.Domain();
        IntVect const full_ratio(AMREX_D_DECL(2, 2, 2));
        IntVect const min_width(AMREX_D_DECL(4, 4, 4));
        int const nsc_max = (max_semicoarsening_level > 0)
            ? max_semicoarsening_level : max_coarsening_level;
        int numsclevs = 0;
        for (int lev = 0; lev < max_coarsening_level; ++lev) {
            IntVect rr_level = full_ratio;
            bool const do_semicoarsening_level = numsclevs < nsc_max;
            if (do_semicoarsening_level && semicoarsening_direction != -1) {
                rr_level[semicoarsening_direction] = 1;
            }

            IntVect is_coarsenable(AMREX_D_DECL(0, 0, 0));
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                IntVect rr_dir(AMREX_D_DECL(1, 1, 1));
                rr_dir[idim] = rr_level[idim];
                is_coarsenable[idim] = cdom.coarsenable(rr_dir, min_width) ? 1 : 0;
                if (!is_coarsenable[idim] && do_semicoarsening_level &&
                    semicoarsening_direction == -1)
                {
                    is_coarsenable[idim] = 1;
                    rr_level[idim] = 1;
                }
            }
            if (is_coarsenable != IntVect(AMREX_D_DECL(1, 1, 1)) ||
                rr_level == IntVect(AMREX_D_DECL(1, 1, 1)))
            {
                break;
            }
            if (do_semicoarsening_level && semicoarsening_direction == -1) {
                int n_ones = 0;
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    if (rr_level[idim] == 1) { ++n_ones; }
                }
                if (n_ones > 1) { break; }
            }
            if (rr_level != full_ratio) {
                ++numsclevs;
            }

            cgeom = amrex::coarsen(cgeom, rr_level);
            cdom = cgeom.Domain();
            mg_geoms.push_back(cgeom);
        }
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_eb2_semicoarsening_geoms: nlevels="
                    << mg_geoms.size() << "\n";
        }
        EB2::Build(gshop, mg_geoms);
    }
}

void
MyTest::checkEB2CutCells () const
{
    if (!check_eb2) { return; }
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        Print() << "\n[EB2 cut-cell check]\n"
                << "skipped in GPU launch region; HallRZ tests use analytic geometry checks on GPU\n";
        return;
    }
#endif

    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry geom;
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr-1,nz-1,0)});
    geom.define(domain);

    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)}, {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)}, {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    EB2::Build(gshop, geom, 0, 0, 16);

    BoxArray ba(domain);
    ba.maxSize(amrex::max(nr,nz));
    DistributionMapping dm(ba);
    EBFArrayBoxFactory factory(EB2::IndexSpace::top().getLevel(geom), geom, ba, dm,
                               Vector<int>{2,2,2}, EBSupport::full);

    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& vfrac = factory.getVolFrac();
    auto const& barea = factory.getBndryArea();
    auto const& bcent = factory.getBndryCent();
    auto const& bnorm = factory.getBndryNormal();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();

    Vector<char> eb2_map(nr*nz, '?');
    int n_regular = 0, n_covered = 0, n_single = 0, n_multi = 0;
    std::array<Real,4> a2d{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> arz{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> mindot{{1.0,1.0,1.0,1.0}};
    std::array<int,4> nseg{{0,0,0,0}};
    std::array<Real,4> phys_eb_area{{0.0,0.0,0.0,0.0}};
    int n_sv_vf1_area = 0;

    Print() << "\n[EB2 cut-cell check]\n";
    Print() << "covered boxes are grown outside physical domain by delta_box=" << grow << "\n";
    Print() << "singleValued cells: i j volfrac bndryArea bndryCent(x,y) bndryNormal(x,y) seg dot(expected)\n";

    for (MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& flg = flags.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);
        auto const& ba_arr = barea.const_array(mfi);
        auto const& bc_arr = bcent.const_array(mfi);
        auto const& bn_arr = bnorm.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                auto const f = flg(i,j,0);
                char t = '?';
                if (f.isRegular()) { t = 'R'; ++n_regular; }
                else if (f.isCovered()) { t = 'X'; ++n_covered; }
                else if (f.isSingleValued()) { t = 'S'; ++n_single; }
                else if (f.isMultiValued()) { t = 'M'; ++n_multi; }
                eb2_map[cidx(i,j)] = t;

                if (!f.isSingleValued()) { continue; }
                Real area_frac = ba_arr(i,j,0);
                Real area_phys = area_frac * amrex::min(dx[0], dx[1]);
                Real fx = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,0)));
                Real fy = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,1)));
                Real rb = plo[0] + (Real(i)+fx)*dx[0];
                Real zb = plo[1] + (Real(j)+fy)*dx[1];
                int seg = classifyEBSegment(rb, zb);
                Real dot = expectedNormalDot(seg, bn_arr(i,j,0,0), bn_arr(i,j,0,1));
                if (seg >= 0) {
                    a2d[seg] += area_phys;
                    arz[seg] += rb * area_phys;
                    mindot[seg] = amrex::min(mindot[seg], dot);
                    ++nseg[seg];
                } else {
                    int pseg = classifyPhysicalBoundaryEB(rb, zb);
                    if (pseg >= 0) { phys_eb_area[pseg] += area_phys; }
                }
                if (std::abs(vf(i,j,0)-Real(1.0)) < Real(1.e-12) && area_phys > Real(0.0)) {
                    ++n_sv_vf1_area;
                }
                Print() << "  " << i << " " << j
                        << " " << vf(i,j,0)
                        << " " << area_phys
                        << " (" << bc_arr(i,j,0,0) << "," << bc_arr(i,j,0,1) << ")"
                        << " (" << bn_arr(i,j,0,0) << "," << bn_arr(i,j,0,1) << ")"
                        << " " << seg << " " << dot << "\n";
            }
        }
    }

    Print() << "EB2 flag counts: regular=" << n_regular << ", covered=" << n_covered
            << ", singleValued=" << n_single << ", multiValued=" << n_multi << "\n";
    Print() << "singleValued with volfrac~1 and bndryArea>0: " << n_sv_vf1_area << "\n";

    printEB2FlagMap(eb2_map);

    Print() << "\n[EB2 physical-boundary EB contamination check]\n";
    Print() << "AEB on r=0      = " << phys_eb_area[0] << "\n";
    Print() << "AEB on r=rmax   = " << phys_eb_area[1] << "\n";
    Print() << "AEB on z=zmin   = " << phys_eb_area[2] << "\n";
    Print() << "AEB on z=zmax   = " << phys_eb_area[3] << "\n";

    Print() << "\n[EB2 segment bndryArea/normal check]\n";
    Print() << "seg name                 count        A2D_EB2        A2D_exact        diff"
            << "        ARZ_EB2        ARZ_exact        diff      min_dot\n";
    for (int s = 0; s < 4; ++s) {
        Print() << std::setw(3) << s << " " << std::left << std::setw(20) << segments[s].name << std::right
                << std::setw(6) << nseg[s]
                << " " << std::setw(15) << a2d[s]
                << " " << std::setw(15) << segments[s].a2d_exact
                << " " << std::setw(12) << a2d[s]-segments[s].a2d_exact
                << " " << std::setw(15) << arz[s]
                << " " << std::setw(15) << segments[s].arz_exact
                << " " << std::setw(12) << arz[s]-segments[s].arz_exact
                << " " << std::setw(12) << mindot[s] << "\n";
    }
}

void
MyTest::compareLevelGeometry (int lev, int nr_l, int nz_l,
                              Vector<std::array<Real,6> > const& geom_l) const
{
    auto exact = analyticLevelGeometry(nr_l, nz_l);
    Real linf[6] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
    Real l2[6] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
    int maxi[6] = {0,0,0,0,0,0};
    int maxj[6] = {0,0,0,0,0,0};
    auto idx = [nr_l] (int i, int j) noexcept { return i + (nr_l+1)*j; };
    Long active_mismatch_1 = 0;
    Long active_mismatch_2 = 0;

    for (int j = 0; j <= nz_l; ++j) {
        for (int i = 0; i <= nr_l; ++i) {
            auto const k = idx(i,j);
            bool const active_coarsened = geom_l[k][0] > Real(0.0);
            bool const active_exact = exact[k][0] > Real(0.0);
            if (active_coarsened && !active_exact) { ++active_mismatch_1; }
            if (!active_coarsened && active_exact) { ++active_mismatch_2; }
            for (int n = 0; n < 6; ++n) {
                Real const e = geom_l[k][n] - exact[k][n];
                l2[n] += e*e;
                if (std::abs(e) > linf[n]) {
                    linf[n] = std::abs(e);
                    maxi[n] = i;
                    maxj[n] = j;
                }
            }
        }
    }
    static char const* names[6] = {"V", "Ar-", "Ar+", "Az-", "Az+", "AEB"};
    Print() << "diag_hall_geom_compare: lev=" << lev
            << " nr=" << nr_l << " nz=" << nz_l
            << " active_extra=" << active_mismatch_1
            << " active_missing=" << active_mismatch_2 << "\n";
    for (int n = 0; n < 6; ++n) {
        Print() << "  " << names[n]
                << " linf=" << linf[n]
                << " l2=" << std::sqrt(l2[n])
                << " max_at=(" << maxi[n] << "," << maxj[n] << ")\n";
    }
}

void
MyTest::printCoarseEB2Flags (int lev, int nr_l, int nz_l) const
{
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        Print() << "diag_hall_coarse_eb2: lev=" << lev
                << " skipped in GPU launch region\n";
        return;
    }
#endif

    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr_l-1,nz_l-1,0)});
    Geometry geom_l(domain);

    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)}, {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)}, {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    EB2::Build(gshop, geom_l, 0, 0, 16);

    BoxArray ba(domain);
    ba.maxSize(amrex::max(nr_l,nz_l));
    DistributionMapping dm(ba);
    EBFArrayBoxFactory fac(EB2::IndexSpace::top().getLevel(geom_l), geom_l, ba, dm,
                           Vector<int>{2,2,2}, EBSupport::full);
    auto const& flags = fac.getMultiEBCellFlagFab();
    auto const& vfrac = fac.getVolFrac();
    auto const& barea = fac.getBndryArea();
    auto const& bcent = fac.getBndryCent();
    auto dx = geom_l.CellSizeArray();
    auto plo = geom_l.ProbLoArray();

    int n_regular = 0, n_covered = 0, n_single = 0, n_multi = 0, n_sv_vf1_area = 0;
    std::array<Real,4> phys_eb_area{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> seg_a2d{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> seg_arz{{0.0,0.0,0.0,0.0}};
    for (MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& flg = flags.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);
        auto const& ba_arr = barea.const_array(mfi);
        auto const& bc_arr = bcent.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                auto const f = flg(i,j,0);
                if (f.isRegular()) { ++n_regular; }
                else if (f.isCovered()) { ++n_covered; }
                else if (f.isSingleValued()) { ++n_single; }
                else if (f.isMultiValued()) { ++n_multi; }
                if (!f.isSingleValued()) { continue; }
                Real const area_phys = ba_arr(i,j,0) * amrex::min(dx[0], dx[1]);
                Real const fx = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,0)));
                Real const fy = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,1)));
                Real const rb = plo[0] + (Real(i)+fx)*dx[0];
                Real const zb = plo[1] + (Real(j)+fy)*dx[1];
                int const seg = classifyEBSegment(rb, zb);
                if (seg >= 0) {
                    seg_a2d[seg] += area_phys;
                    seg_arz[seg] += rb * area_phys;
                } else {
                    int const pseg = classifyPhysicalBoundaryEB(rb, zb);
                    if (pseg >= 0) { phys_eb_area[pseg] += area_phys; }
                }
                if (std::abs(vf(i,j,0)-Real(1.0)) < Real(1.e-12) && area_phys > Real(0.0)) {
                    ++n_sv_vf1_area;
                }
            }
        }
    }
    Print() << "diag_hall_eb2_flags: lev=" << lev
            << " R=" << n_regular << " S=" << n_single
            << " X=" << n_covered << " M=" << n_multi
            << " SV_vf1_area=" << n_sv_vf1_area << "\n";
    Print() << "  physical_AEB rlo=" << phys_eb_area[0]
            << " rhi=" << phys_eb_area[1]
            << " zlo=" << phys_eb_area[2]
            << " zhi=" << phys_eb_area[3] << "\n";
    for (int s = 0; s < 4; ++s) {
        Print() << "  seg=" << s
                << " A2D=" << seg_a2d[s]
                << " exact=" << segments[s].a2d_exact
                << " diff=" << seg_a2d[s]-segments[s].a2d_exact
                << " ARZ=" << seg_arz[s]
                << " exact=" << segments[s].arz_exact
                << " diff=" << seg_arz[s]-segments[s].arz_exact << "\n";
    }
}

void
MyTest::printCoarseDiagnostics () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    Print() << "\n[HallRZ coarse-level diagnostics]\n";
    Print() << "This is diagnostic only; it does not change MLMG coarsening.\n";

    int const max_possible = static_cast<int>(std::floor(std::log2(Real(amrex::min(nr,nz)))));
    int const maxlev = amrex::min(hall_diag_coarse_max_level, max_possible);
    auto geom_l = analyticLevelGeometry(nr, nz);
    int cur_nr = nr;
    int cur_nz = nz;
    for (int lev = 0; lev <= maxlev; ++lev) {
        Real const dr_l = (rhi-rlo) / Real(cur_nr);
        Real const dz_l = (zhi-zlo) / Real(cur_nz);
        Real const idx_lob = (lob-rlo)/dr_l;
        Real const idx_hib = (hib-rlo)/dr_l;
        Real const idx_out = (out-zlo)/dz_l;
        auto fracdist = [] (Real x) noexcept {
            return std::abs(x - std::round(x));
        };
        bool const aligned = fracdist(idx_lob) < align_tol
                          && fracdist(idx_hib) < align_tol
                          && fracdist(idx_out) < align_tol;
        Print() << "diag_hall_mglev: lev=" << lev
                << " nr=" << cur_nr << " nz=" << cur_nz
                << " dr=" << dr_l << " dz=" << dz_l
                << " idx_lob=" << idx_lob << " frac=" << fracdist(idx_lob)
                << " idx_hib=" << idx_hib << " frac=" << fracdist(idx_hib)
                << " idx_out=" << idx_out << " frac=" << fracdist(idx_out)
                << " aligned=" << (aligned ? 1 : 0) << "\n";
        compareLevelGeometry(lev, cur_nr, cur_nz, geom_l);
        printCoarseEB2Flags(lev, cur_nr, cur_nz);

        if (lev == maxlev || (cur_nr % 2) != 0 || (cur_nz % 2) != 0) {
            break;
        }
        geom_l = coarsenLevelGeometry(geom_l, cur_nr, cur_nz);
        cur_nr /= 2;
        cur_nz /= 2;
    }
}

void
MyTest::buildCellMap ()
{
    for (int j = 0; j < nz; ++j) {
        Real zc = zlo + (Real(j)+Real(0.5))*dz;
        for (int i = 0; i < nr; ++i) {
            Real rc = rlo + (Real(i)+Real(0.5))*dr;
            char t = 'X';
            if (zc < out) {
                if (rc < lob) {
                    t = 'L'; // low-r covered block
                } else if (rc > hib) {
                    t = 'H'; // high-r covered block
                } else {
                    t = 'C'; // channel fluid
                }
            } else {
                t = 'P'; // plume fluid
            }
            cell_type[cidx(i,j)] = t;
        }
    }
}

Real
MyTest::rectArea (Rect const& a, Rect const& b) const noexcept
{
    return overlap(a.rlo,a.rhi,b.rlo,b.rhi) * overlap(a.zlo,a.zhi,b.zlo,b.zhi);
}

Real
MyTest::rectRZVolume (Rect const& a, Rect const& b) const noexcept
{
    Real rrlo = amrex::max(a.rlo,b.rlo);
    Real rrhi = amrex::min(a.rhi,b.rhi);
    Real zz = overlap(a.zlo,a.zhi,b.zlo,b.zhi);
    if (rrhi <= rrlo || zz <= Real(0.0)) { return Real(0.0); }
    return Real(0.5)*(rrhi*rrhi - rrlo*rrlo)*zz;
}

Real
MyTest::verticalFluidLength (Real r, Real za, Real zb) const noexcept
{
    Real len = 0.0;
    if (contains(lob, hib, r, align_tol)) {
        len += overlap(za, zb, zlo, out);
    }
    if (contains(rlo, rhi, r, align_tol)) {
        len += overlap(za, zb, out, zhi);
    }
    return len;
}

Real
MyTest::horizontalFluidLength (Real z, Real ra, Real rb) const noexcept
{
    Real len = 0.0;
    if (contains(zlo, out, z, align_tol)) {
        len += overlap(ra, rb, lob, hib);
    }
    if (contains(out, zhi, z, align_tol)) {
        len += overlap(ra, rb, rlo, rhi);
    }
    return len;
}

Real
MyTest::ebLengthInNode (int seg, Rect const& d) const noexcept
{
    if (seg == 0) { // r=lob, zlo..out
        return contains(d.rlo, d.rhi, lob, align_tol) ? overlap(d.zlo,d.zhi,zlo,out) : Real(0.0);
    } else if (seg == 1) { // r=hib, zlo..out
        return contains(d.rlo, d.rhi, hib, align_tol) ? overlap(d.zlo,d.zhi,zlo,out) : Real(0.0);
    } else if (seg == 2) { // z=out, rlo..lob
        return contains(d.zlo, d.zhi, out, align_tol) ? overlap(d.rlo,d.rhi,rlo,lob) : Real(0.0);
    } else { // z=out, hib..rhi
        return contains(d.zlo, d.zhi, out, align_tol) ? overlap(d.rlo,d.rhi,hib,rhi) : Real(0.0);
    }
}

Real
MyTest::ebRZMeasureInNode (int seg, Rect const& d) const noexcept
{
    if (seg == 0) {
        return lob * ebLengthInNode(seg, d);
    } else if (seg == 1) {
        return hib * ebLengthInNode(seg, d);
    } else if (seg == 2) {
        Real a = amrex::max(d.rlo, rlo);
        Real b = amrex::min(d.rhi, lob);
        return (contains(d.zlo,d.zhi,out,align_tol) && b > a) ? Real(0.5)*(b*b-a*a) : Real(0.0);
    } else {
        Real a = amrex::max(d.rlo, hib);
        Real b = amrex::min(d.rhi, rhi);
        return (contains(d.zlo,d.zhi,out,align_tol) && b > a) ? Real(0.5)*(b*b-a*a) : Real(0.0);
    }
}

Real
MyTest::ebBoundaryCellAverage (int i, int j, int quantity, int step) const noexcept
{
    Real const r0 = rlo + Real(i)*dr;
    Real const r1 = r0 + dr;
    Real const z0c = zlo + Real(j)*dz;
    Real const z1c = z0c + dz;

    Real len_sum = Real(0.0);
    Real val_sum = Real(0.0);
    auto add_segment = [&] (Real len, Real rb, Real zb,
                            Real nrn, Real nzn) noexcept
    {
        if (len <= Real(0.0)) { return; }
        Real const gn = dPhiDr(rb,zb)*nrn + dPhiDz(rb,zb)*nzn;
        Real val = Real(0.0);
        if (quantity == 0) {
            val = eb_gn_scale * gn;
        } else if (quantity == 1) {
            val = phiExact(rb, zb);
        } else if (quantity == 2) {
            val = ebRobinA(rb, zb, step);
        } else if (quantity == 3) {
            val = ebRobinB(rb, zb, step);
        } else {
            Real const a = ebRobinA(rb, zb, step);
            Real const b = ebRobinB(rb, zb, step);
            val = a * phiExact(rb, zb) + b * gn;
        }
        len_sum += len;
        val_sum += len * val;
    };

    if (contains(r0, r1, lob, align_tol)) {
        Real const a = amrex::max(z0c, zlo);
        Real const b = amrex::min(z1c, out);
        add_segment(b-a, lob, Real(0.5)*(a+b), Real(-1.0), Real(0.0));
    }
    if (contains(r0, r1, hib, align_tol)) {
        Real const a = amrex::max(z0c, zlo);
        Real const b = amrex::min(z1c, out);
        add_segment(b-a, hib, Real(0.5)*(a+b), Real(1.0), Real(0.0));
    }
    if (contains(z0c, z1c, out, align_tol)) {
        Real a = amrex::max(r0, rlo);
        Real b = amrex::min(r1, lob);
        add_segment(b-a, Real(0.5)*(a+b), out, Real(0.0), Real(-1.0));

        a = amrex::max(r0, hib);
        b = amrex::min(r1, rhi);
        add_segment(b-a, Real(0.5)*(a+b), out, Real(0.0), Real(-1.0));
    }

    return (len_sum > Real(0.0)) ? val_sum / len_sum : Real(0.0);
}

Real
MyTest::ebNormalDerivativeCellAverage (int i, int j) const noexcept
{
    return ebBoundaryCellAverage(i, j, 0);
}

Real
MyTest::ebDirichletCellAverage (int i, int j) const noexcept
{
    return ebBoundaryCellAverage(i, j, 1);
}

Real
MyTest::ebRobinACellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 2, step);
}

Real
MyTest::ebRobinBCellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 3, step);
}

Real
MyTest::ebRobinFCellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 4, step);
}

Real
MyTest::analyticEBFluxRZIntegral () const noexcept
{
    if (hall_pic_source_smoke) { return Real(0.0); }

    Real q_total = Real(0.0);
    auto add_record = [&] (Real rz_measure, Real rb, Real zb,
                           Real nrn, Real nzn) noexcept
    {
        if (rz_measure <= Real(0.0)) { return; }
        Real const gn = eb_gn_scale * (dPhiDr(rb,zb)*nrn + dPhiDz(rb,zb)*nzn);
        q_total += -sigma * gn * rz_measure * eb_flux_scale;
    };

    for (int j = 0; j < jout; ++j) {
        Real const za = zlo + Real(j)*dz;
        Real const zb = za + dz;
        Real const zc = Real(0.5)*(za+zb);
        add_record(lob*dz, lob, zc, Real(-1.0), Real(0.0));
        add_record(hib*dz, hib, zc, Real(1.0), Real(0.0));
    }
    for (int i = 0; i < ilob; ++i) {
        Real const ra = rlo + Real(i)*dr;
        Real const rb = ra + dr;
        Real const rc = Real(0.5)*(ra+rb);
        add_record(Real(0.5)*(rb*rb-ra*ra), rc, out, Real(0.0), Real(-1.0));
    }
    for (int i = ihib; i < nr; ++i) {
        Real const ra = rlo + Real(i)*dr;
        Real const rb = ra + dr;
        Real const rc = Real(0.5)*(ra+rb);
        add_record(Real(0.5)*(rb*rb-ra*ra), rc, out, Real(0.0), Real(-1.0));
    }

    return q_total;
}

bool
MyTest::hostOwnerNode (BoxArray const& ba, int box_index, int i, int j) const noexcept
{
    IntVect const iv(AMREX_D_DECL(i,j,0));
    for (int n = 0; n < box_index; ++n) {
        if (ba[n].contains(iv)) { return false; }
    }
    return true;
}

bool
MyTest::isPhysicalBoundaryNode (int i, int j) const noexcept
{
    return i == 0 || i == nr || j == 0 || j == nz;
}

bool
MyTest::isEBNode (NodeGeom const& g) const noexcept
{
    return g.aeb > Real(100.0)*std::numeric_limits<Real>::epsilon();
}

Real
MyTest::physicalBoundaryMeasure (int face) const noexcept
{
    if (face == 0) { // r-lo axis: only plume side is active in this Hall geometry.
        return zhi - out;
    } else if (face == 1) { // r-hi open boundary: only plume side is active.
        return zhi - out;
    } else if (face == 2) { // z-lo inlet: only channel opening is active.
        return hib - lob;
    } else { // z-hi plume far field: full radial span is active.
        return rhi - rlo;
    }
}

int
MyTest::physicalBoundaryActiveNodeCount (int face) const noexcept
{
    int n = 0;
    if (face == 0) {
        for (int j = 0; j <= nz; ++j) { n += nodes[nidx(0,j)].v2d > Real(0.0); }
    } else if (face == 1) {
        for (int j = 0; j <= nz; ++j) { n += nodes[nidx(nr,j)].v2d > Real(0.0); }
    } else if (face == 2) {
        for (int i = 0; i <= nr; ++i) { n += nodes[nidx(i,0)].v2d > Real(0.0); }
    } else {
        for (int i = 0; i <= nr; ++i) { n += nodes[nidx(i,nz)].v2d > Real(0.0); }
    }
    return n;
}

void
MyTest::computeNode (int i, int j)
{
    Real r = rlo + Real(i)*dr;
    Real z = zlo + Real(j)*dz;
    Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
           amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};

    Rect channel{lob, hib, zlo, out};
    Rect plume{rlo, rhi, out, zhi};

    NodeGeom g;
    g.v2d = rectArea(d, channel) + rectArea(d, plume);
    g.vrz = rectRZVolume(d, channel) + rectRZVolume(d, plume);
    g.arm = verticalFluidLength(d.rlo, d.zlo, d.zhi);
    g.arp = verticalFluidLength(d.rhi, d.zlo, d.zhi);
    g.azm = horizontalFluidLength(d.zlo, d.rlo, d.rhi);
    g.azp = horizontalFluidLength(d.zhi, d.rlo, d.rhi);
    for (int s = 0; s < 4; ++s) {
        g.aeb += ebLengthInNode(s, d);
    }

    if (isEBNode(g)) {
        g.type = 'E';
    } else if (isPhysicalBoundaryNode(i,j) && g.v2d > Real(0.0)) {
        g.type = 'B';
    } else if (g.v2d > Real(0.0)) {
        g.type = 'A';
    } else {
        g.type = 'X';
    }
    nodes[nidx(i,j)] = g;
}

MyTest::NodeGeom
MyTest::analyticNodeGeom (int nr_l, int nz_l, int i, int j) const noexcept
{
    Real const dr_l = (rhi-rlo) / Real(nr_l);
    Real const dz_l = (zhi-zlo) / Real(nz_l);
    Real const r = rlo + Real(i)*dr_l;
    Real const z = zlo + Real(j)*dz_l;
    Rect d{amrex::max(rlo,r-Real(0.5)*dr_l), amrex::min(rhi,r+Real(0.5)*dr_l),
           amrex::max(zlo,z-Real(0.5)*dz_l), amrex::min(zhi,z+Real(0.5)*dz_l)};

    Rect channel{lob, hib, zlo, out};
    Rect plume{rlo, rhi, out, zhi};

    NodeGeom g;
    g.v2d = rectArea(d, channel) + rectArea(d, plume);
    g.vrz = rectRZVolume(d, channel) + rectRZVolume(d, plume);
    g.arm = verticalFluidLength(d.rlo, d.zlo, d.zhi);
    g.arp = verticalFluidLength(d.rhi, d.zlo, d.zhi);
    g.azm = horizontalFluidLength(d.zlo, d.rlo, d.rhi);
    g.azp = horizontalFluidLength(d.zhi, d.rlo, d.rhi);
    for (int s = 0; s < 4; ++s) {
        g.aeb += ebLengthInNode(s, d);
    }
    if (isEBNode(g)) {
        g.type = 'E';
    } else if ((i == 0 || i == nr_l || j == 0 || j == nz_l) && g.v2d > Real(0.0)) {
        g.type = 'B';
    } else if (g.v2d > Real(0.0)) {
        g.type = 'A';
    } else {
        g.type = 'X';
    }
    return g;
}

Vector<std::array<Real,6> >
MyTest::analyticLevelGeometry (int nr_l, int nz_l) const
{
    Vector<std::array<Real,6> > g((nr_l+1)*(nz_l+1));
    auto idx = [nr_l] (int i, int j) noexcept { return i + (nr_l+1)*j; };
    for (int j = 0; j <= nz_l; ++j) {
        for (int i = 0; i <= nr_l; ++i) {
            NodeGeom const ng = analyticNodeGeom(nr_l, nz_l, i, j);
            g[idx(i,j)] = {{ng.v2d, ng.arm, ng.arp, ng.azm, ng.azp, ng.aeb}};
        }
    }
    return g;
}

Vector<std::array<Real,6> >
MyTest::coarsenLevelGeometry (Vector<std::array<Real,6> > const& fine,
                              int nf_r, int nf_z) const
{
    int const nc_r = nf_r / 2;
    int const nc_z = nf_z / 2;
    Vector<std::array<Real,6> > coarse((nc_r+1)*(nc_z+1));
    auto fidx = [nf_r] (int i, int j) noexcept { return i + (nf_r+1)*j; };
    auto cidx_l = [nc_r] (int i, int j) noexcept { return i + (nc_r+1)*j; };
    auto get = [&] (int i, int j, int n) noexcept -> Real {
        if (i < 0 || i > nf_r || j < 0 || j > nf_z) { return Real(0.0); }
        return fine[fidx(i,j)][n];
    };
    auto overlap_1d = [] (Real a0, Real a1, Real b0, Real b1) noexcept -> Real {
        Real lo = amrex::max(a0, b0);
        Real hi = amrex::min(a1, b1);
        return amrex::max(Real(0.0), hi-lo);
    };

    for (int J = 0; J <= nc_z; ++J) {
        for (int I = 0; I <= nc_r; ++I) {
            int const ic = 2*I;
            int const jc = 2*J;
            Real const cx0 = amrex::max(Real(ic)-Real(1.0), Real(0.0));
            Real const cx1 = amrex::min(Real(ic)+Real(1.0), Real(nf_r));
            Real const cy0 = amrex::max(Real(jc)-Real(1.0), Real(0.0));
            Real const cy1 = amrex::min(Real(jc)+Real(1.0), Real(nf_z));

            Real wx[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real wy[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fxfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fyfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            for (int oi = -1; oi <= 1; ++oi) {
                int const ip = ic + oi;
                Real const fx0 = amrex::max(Real(ip)-Real(0.5), Real(0.0));
                Real const fx1 = amrex::min(Real(ip)+Real(0.5), Real(nf_r));
                wx[oi+1] = overlap_1d(cx0, cx1, fx0, fx1);
                Real const lx = amrex::max(Real(0.0), fx1-fx0);
                fxfrac[oi+1] = (lx > Real(0.0)) ? (wx[oi+1]/lx) : Real(0.0);
            }
            for (int oj = -1; oj <= 1; ++oj) {
                int const jp = jc + oj;
                Real const fy0 = amrex::max(Real(jp)-Real(0.5), Real(0.0));
                Real const fy1 = amrex::min(Real(jp)+Real(0.5), Real(nf_z));
                wy[oj+1] = overlap_1d(cy0, cy1, fy0, fy1);
                Real const ly = amrex::max(Real(0.0), fy1-fy0);
                fyfrac[oj+1] = (ly > Real(0.0)) ? (wy[oj+1]/ly) : Real(0.0);
            }

            std::array<Real,6> cg{{Real(0.0), Real(0.0), Real(0.0),
                                   Real(0.0), Real(0.0), Real(0.0)}};
            for (int oj = -1; oj <= 1; ++oj) {
                for (int oi = -1; oi <= 1; ++oi) {
                    Real const w = fxfrac[oi+1] * fyfrac[oj+1];
                    if (w > Real(0.0)) {
                        cg[0] += w * get(ic+oi, jc+oj, 0);
                    }
                }
            }
            for (int oj = -1; oj <= 1; ++oj) {
                Real const wyj = fyfrac[oj+1];
                if (wyj > Real(0.0)) {
                    cg[1] += wyj * get(ic, jc+oj, 1);
                    cg[2] += wyj * get(ic, jc+oj, 2);
                }
            }
            for (int oi = -1; oi <= 1; ++oi) {
                Real const wxi = fxfrac[oi+1];
                if (wxi > Real(0.0)) {
                    cg[3] += wxi * get(ic+oi, jc, 3);
                    cg[4] += wxi * get(ic+oi, jc, 4);
                }
            }
            for (int jj = 0; jj < 2; ++jj) {
                for (int ii = 0; ii < 2; ++ii) {
                    cg[5] += get(2*I+ii, 2*J+jj, 5);
                }
            }
            coarse[cidx_l(I,J)] = cg;
        }
    }
    return coarse;
}

void
MyTest::computeSegments ()
{
    segments.clear();
    segments.push_back({"Gamma1 r=lob", {{-1.0,0.0}}, out-zlo, lob*(out-zlo), 0.0, 0.0});
    segments.push_back({"Gamma2 r=hib", {{ 1.0,0.0}}, out-zlo, hib*(out-zlo), 0.0, 0.0});
    segments.push_back({"Gamma3 z=out low", {{0.0,-1.0}}, lob-rlo, Real(0.5)*(lob*lob-rlo*rlo), 0.0, 0.0});
    segments.push_back({"Gamma4 z=out high", {{0.0,-1.0}}, rhi-hib, Real(0.5)*(rhi*rhi-hib*hib), 0.0, 0.0});

    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            Real r = rlo + Real(i)*dr;
            Real z = zlo + Real(j)*dz;
            Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
                   amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};
            for (int s = 0; s < 4; ++s) {
                segments[s].a2d_nodal += ebLengthInNode(s, d);
                segments[s].arz_nodal += ebRZMeasureInNode(s, d);
            }
        }
    }
}

void
MyTest::printSummary () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }

    Real sum_v2d = 0.0, sum_vrz = 0.0, sum_aeb = 0.0;
    int n_active = 0, n_covered = 0, n_eb = 0, n_phys = 0;
    for (auto const& g : nodes) {
        sum_v2d += g.v2d;
        sum_vrz += g.vrz;
        sum_aeb += g.aeb;
        if (g.v2d > Real(0.0)) { ++n_active; } else { ++n_covered; }
        if (g.type == 'E') { ++n_eb; }
        if (g.type == 'B') { ++n_phys; }
    }

    Real area_exact = (hib-lob)*(out-zlo) + (rhi-rlo)*(zhi-out);
    Real vrz_exact = Real(0.5)*(hib*hib-lob*lob)*(out-zlo)
                   + Real(0.5)*(rhi*rhi-rlo*rlo)*(zhi-out);
    Real aeb_exact = Real(2.0)*(out-zlo) + (lob-rlo) + (rhi-hib);
    Real aeb_rz_exact = (lob+hib)*(out-zlo)
                      + Real(0.5)*(lob*lob-rlo*rlo)
                      + Real(0.5)*(rhi*rhi-hib*hib);
    Real aeb_rz_nodal = 0.0;
    for (auto const& s : segments) { aeb_rz_nodal += s.arz_nodal; }

    Print() << "\n[HallRZ geometry-only]\n";
    Print() << "domain r=[" << rlo << ", " << rhi << "], z=[" << zlo << ", " << zhi << "]\n";
    Print() << "nr=" << nr << ", nz=" << nz << ", dr=" << dr << ", dz=" << dz << "\n";
    Print() << "lob=" << lob << " (i=" << ilob << "), hib=" << hib << " (i=" << ihib
            << "), out=" << out << " (j=" << jout << ")\n";
    Print() << "hall_mms_case=" << hall_mms_case
            << ", max_coarsening_level=" << max_coarsening_level
            << ", do_semicoarsening=" << do_semicoarsening
            << ", max_semicoarsening_level=" << max_semicoarsening_level
            << ", semicoarsening_direction=" << semicoarsening_direction
            << ", hall_use_analytic_coarse_geom=" << hall_use_analytic_coarse_geom << "\n";
    Print() << "rz_metric_mode=1, rz_geom_weighted=0 (planar geometry is generated here)\n";
    Print() << "node counts: active(V2D>0)=" << n_active << ", covered=" << n_covered
            << ", EB nodes=" << n_eb << ", physical-boundary nodes=" << n_phys << "\n";
    Print() << "active-set consistency placeholders: N(V2D>0 but levset>0)=0, "
            << "N(V2D=0 but levset<=0)=0 (analytic self-check; EB2/levset not constructed yet)\n";

    Print() << std::scientific << std::setprecision(16);
    Print() << "\n[analytic checks]\n";
    Print() << "sum V2D          = " << sum_v2d << ", exact area      = " << area_exact
            << ", diff = " << sum_v2d-area_exact << "\n";
    Print() << "sum VRZ exact    = " << sum_vrz << ", exact RZ volume = " << vrz_exact
            << ", diff = " << sum_vrz-vrz_exact << "\n";
    Print() << "sum AEB2D nodal  = " << sum_aeb << ", exact EB length = " << aeb_exact
            << ", diff = " << sum_aeb-aeb_exact << "\n";
    Print() << "sum AEBRZ nodal  = " << aeb_rz_nodal << ", exact EB RZ     = " << aeb_rz_exact
            << ", diff = " << aeb_rz_nodal-aeb_rz_exact << "\n";

    Print() << "\n[EB segment summary]\n";
    Print() << "name                 normal_r normal_z       A2D_exact       A2D_nodal       ARZ_exact       ARZ_nodal\n";
    for (auto const& s : segments) {
        Print() << std::left << std::setw(20) << s.name << std::right
                << std::setw(9) << s.normal[0] << " " << std::setw(8) << s.normal[1]
                << " " << std::setw(16) << s.a2d_exact
                << " " << std::setw(16) << s.a2d_nodal
                << " " << std::setw(16) << s.arz_exact
                << " " << std::setw(16) << s.arz_nodal << "\n";
    }

    Print() << "\n[physical boundary summary]\n";
    Print() << "face    role                                      active_nodes  active_measure_2D\n";
    Print() << "r-lo    axis homogeneous Neumann regularity       " << std::setw(8)
            << physicalBoundaryActiveNodeCount(0) << "  " << std::setw(18)
            << physicalBoundaryMeasure(0) << "\n";
    Print() << "r-hi    open boundary placeholder                 " << std::setw(8)
            << physicalBoundaryActiveNodeCount(1) << "  " << std::setw(18)
            << physicalBoundaryMeasure(1) << "\n";
    Print() << "z-lo    inlet, active only on channel opening      " << std::setw(8)
            << physicalBoundaryActiveNodeCount(2) << "  " << std::setw(18)
            << physicalBoundaryMeasure(2) << "\n";
    Print() << "z-hi    plume far-field placeholder               " << std::setw(8)
            << physicalBoundaryActiveNodeCount(3) << "  " << std::setw(18)
            << physicalBoundaryMeasure(3) << "\n";
}

void
MyTest::printCellMap () const
{
    Print() << "\n[cell type map] rows=i(r) descending, columns=j(z) ascending; L=low covered, C=channel fluid, H=high covered, P=plume fluid\n";
    for (int i = nr-1; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j < nz; ++j) {
            Print() << cell_type[cidx(i,j)] << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printNodeMap () const
{
    Print() << "\n[node type map] rows=i(r) descending, columns=j(z) ascending; E=EB node, B=physical boundary, A=active, X=covered/inactive\n";
    for (int i = nr; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j <= nz; ++j) {
            Print() << nodes[nidx(i,j)].type << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printEB2FlagMap (Vector<char> const& eb2_map) const
{
    Print() << "\n[EB2 cell flag map] rows=i(r) descending, columns=j(z) ascending; R=regular, S=singleValued, X=covered, M=multiValued\n";
    for (int i = nr-1; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j < nz; ++j) {
            Print() << eb2_map[cidx(i,j)] << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printScalarNodeMap (std::string const& name, Vector<Real> const& values) const
{
    Print() << "\n[" << name << "] rows=i(r) descending, columns=j(z) ascending\n";
    Print() << std::fixed << std::setprecision(4);
    for (int i = nr; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << " ";
        for (int j = 0; j <= nz; ++j) {
            Print() << ' ' << std::setw(11) << values[nidx(i,j)];
        }
        Print() << "\n";
    }
    Print() << std::scientific << std::setprecision(16);
}

void
MyTest::printMaps () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    printCellMap();
    printNodeMap();

    Vector<Real> v(nodes.size()), armap(nodes.size()), arpmap(nodes.size());
    Vector<Real> azmmap(nodes.size()), azpmap(nodes.size()), aebmap(nodes.size());
    Vector<Real> vrzratio(nodes.size());
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            auto const& g = nodes[nidx(i,j)];
            v[nidx(i,j)] = g.v2d / (dr*dz);
            armap[nidx(i,j)] = g.arm / dz;
            arpmap[nidx(i,j)] = g.arp / dz;
            azmmap[nidx(i,j)] = g.azm / dr;
            azpmap[nidx(i,j)] = g.azp / dr;
            aebmap[nidx(i,j)] = g.aeb / amrex::min(dr,dz);

            Real r = rlo + Real(i)*dr;
            Real z = zlo + Real(j)*dz;
            Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
                   amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};
            Real vreg = Real(0.5)*(d.rhi*d.rhi-d.rlo*d.rlo)*(d.zhi-d.zlo);
            vrzratio[nidx(i,j)] = (vreg > Real(0.0)) ? g.vrz/vreg : Real(0.0);
        }
    }

    printScalarNodeMap("V2D/(dr*dz)", v);
    printScalarNodeMap("Ar- / dz", armap);
    printScalarNodeMap("Ar+ / dz", arpmap);
    printScalarNodeMap("Az- / dr", azmmap);
    printScalarNodeMap("Az+ / dr", azpmap);
    printScalarNodeMap("AEB2D / min(dr,dz)", aebmap);
    printScalarNodeMap("VRZ_exact / VRZ_regular", vrzratio);
}

void
MyTest::printRobinSummary () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    auto count_face = [this] (int face) {
        int n = 0;
        if (face == 1) {
            for (int j = 0; j <= nz; ++j) {
                if (nodes[nidx(nr,j)].v2d > Real(0.0)) { ++n; }
            }
        } else if (face == 3) {
            for (int i = 0; i <= nr; ++i) {
                if (nodes[nidx(i,nz)].v2d > Real(0.0)) { ++n; }
            }
        }
        return n;
    };

    Print() << "diag_robin_summary: face=rhi active=" << (hall_robin_rhi ? 1 : 0)
            << " active_nodes=" << count_face(1)
            << " a_min=" << hall_robin_a_rhi << " a_max=" << hall_robin_a_rhi
            << " b_min=" << hall_robin_b_rhi << " b_max=" << hall_robin_b_rhi
            << " min_abs_a_plus_b=" << std::abs(hall_robin_a_rhi)+std::abs(hall_robin_b_rhi)
            << "\n";
    Print() << "diag_robin_summary: face=zhi active=" << (hall_robin_zhi ? 1 : 0)
            << " active_nodes=" << count_face(3)
            << " a_min=" << hall_robin_a_zhi << " a_max=" << hall_robin_a_zhi
            << " b_min=" << hall_robin_b_zhi << " b_max=" << hall_robin_b_zhi
            << " min_abs_a_plus_b=" << std::abs(hall_robin_a_zhi)+std::abs(hall_robin_b_zhi)
            << "\n";
    if (hall_robin_rhi) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_robin_a_rhi)+std::abs(hall_robin_b_rhi) > Real(0.0),
                                         "r-hi Robin requires |a|+|b| > 0");
    }
    if (hall_robin_zhi) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_robin_a_zhi)+std::abs(hall_robin_b_zhi) > Real(0.0),
                                         "z-hi Robin requires |a|+|b| > 0");
    }
}

Real
MyTest::phiExact (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = hall_mms_phi_c
        + hall_mms_A_r*x*x
        + hall_mms_A_z*y*y
        + hall_mms_A_rz*x*x*y
        + hall_mms_A_s*x*x*std::sin(pi*y);

    if (hall_mms_case == 1) {
        value += hall_mms_A_e*x*x*std::tanh((z-out)/hall_mms_w_e);
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        value += hall_mms_A_p*g;
    } else if (hall_mms_case == 3) {
        auto corner = [this,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            return x*x*g;
        };
        value += hall_mms_A_c*(corner(lob) + corner(hib));
    }
    return value;
}

Real
MyTest::dPhiDr (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = (Real(2.0)*hall_mms_A_r*x
        + Real(2.0)*hall_mms_A_rz*x*y
        + Real(2.0)*hall_mms_A_s*x*std::sin(pi*y)) / R;

    if (hall_mms_case == 1) {
        value += Real(2.0)*hall_mms_A_e*x*std::tanh((z-out)/hall_mms_w_e) / R;
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        Real const a = -Real(4.0)*x*(rho-hall_mms_rho_c) /
                       (hall_mms_lambda_r*hall_mms_lambda_r*R);
        value += hall_mms_A_p*g*a;
    } else if (hall_mms_case == 3) {
        auto corner_dr = [this,R,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            Real const a = -Real(2.0)*drc/(hall_mms_delta_r*hall_mms_delta_r);
            return g*(Real(2.0)*x/R + x*x*a);
        };
        value += hall_mms_A_c*(corner_dr(lob) + corner_dr(hib));
    }
    return value;
}

Real
MyTest::dPhiDz (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = (Real(2.0)*hall_mms_A_z*y
        + hall_mms_A_rz*x*x
        + hall_mms_A_s*x*x*pi*std::cos(pi*y)) / Z;

    if (hall_mms_case == 1) {
        Real const t = std::tanh((z-out)/hall_mms_w_e);
        Real const sech2 = Real(1.0)-t*t;
        value += hall_mms_A_e*x*x*sech2/hall_mms_w_e;
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        Real const b = -Real(2.0)*dzp/(hall_mms_lambda_z*hall_mms_lambda_z);
        value += hall_mms_A_p*g*b;
    } else if (hall_mms_case == 3) {
        auto corner_z = [this,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            Real const b = -Real(2.0)*dzc/(hall_mms_delta_z*hall_mms_delta_z);
            return x*x*g*b;
        };
        value += hall_mms_A_c*(corner_z(lob) + corner_z(hib));
    }
    return value;
}

Real
MyTest::lapRZ (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value =
        Real(4.0)*hall_mms_A_r/(R*R)
        + Real(4.0)*hall_mms_A_rz*y/(R*R)
        + Real(4.0)*hall_mms_A_s*std::sin(pi*y)/(R*R)
        + Real(2.0)*hall_mms_A_z/(Z*Z)
        - hall_mms_A_s*x*x*pi*pi*std::sin(pi*y)/(Z*Z);

    if (hall_mms_case == 1) {
        Real const t = std::tanh((z-out)/hall_mms_w_e);
        Real const sech2 = Real(1.0)-t*t;
        value += Real(4.0)*hall_mms_A_e*t/(R*R)
               - Real(2.0)*hall_mms_A_e*x*x*sech2*t/
                 (hall_mms_w_e*hall_mms_w_e);
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const lr2 = hall_mms_lambda_r*hall_mms_lambda_r;
        Real const lz2 = hall_mms_lambda_z*hall_mms_lambda_z;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/lr2
                                -(dzp*dzp)/lz2);
        Real const a = -Real(4.0)*x*(rho-hall_mms_rho_c)/(lr2*R);
        Real const ap = -Real(4.0)*(Real(3.0)*x*x-hall_mms_rho_c)/(lr2*R*R);
        Real const gr = g*a;
        Real const grr = g*(a*a + ap);
        Real const gr_over_r = (std::abs(r) > Real(1.e-30))
            ? gr/r
            : g*Real(4.0)*hall_mms_rho_c/(lr2*R*R);
        Real const b = -Real(2.0)*dzp/lz2;
        Real const gzz = g*(b*b - Real(2.0)/lz2);
        value += hall_mms_A_p*(grr + gr_over_r + gzz);
    } else if (hall_mms_case == 3) {
        auto corner_lap = [this,R,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const dr2 = hall_mms_delta_r*hall_mms_delta_r;
            Real const dz2 = hall_mms_delta_z*hall_mms_delta_z;
            Real const g = std::exp(-(drc*drc)/dr2 -(dzc*dzc)/dz2);
            Real const f = x*x;
            Real const fr = Real(2.0)*r/(R*R);
            Real const frr = Real(2.0)/(R*R);
            Real const a = -Real(2.0)*drc/dr2;
            Real const grr_over_g = a*a - Real(2.0)/dr2;
            Real const hr = fr*g + f*g*a;
            Real const hrr = frr*g + Real(2.0)*fr*g*a + f*g*grr_over_g;
            Real const hr_over_r = (std::abs(r) > Real(1.e-30)) ? hr/r : Real(2.0)*g/(R*R);
            Real const b = -Real(2.0)*dzc/dz2;
            Real const hzz = f*g*(b*b - Real(2.0)/dz2);
            return hrr + hr_over_r + hzz;
        };
        value += hall_mms_A_c*(corner_lap(lob) + corner_lap(hib));
    }
    return value;
}

Real
MyTest::ebRobinA (Real, Real z, int step) const noexcept
{
    Real const eta = (z-zlo) / (zhi-zlo);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const base = hall_eb_robin_a0 * (Real(1.0) + hall_eb_robin_a1*std::sin(pi*eta));
    if (!hall_vary_eb_robin) {
        return base;
    }
    Real const phase = Real(2.0) * pi * Real(step) / Real(hall_eb_robin_vary_period);
    return base * (Real(1.0) + hall_eb_robin_vary_a_amp*std::sin(phase));
}

Real
MyTest::ebRobinB (Real r, Real, int step) const noexcept
{
    Real const xi = (r-rlo) / (rhi-rlo);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const base = hall_eb_robin_b0 * (Real(1.0) + hall_eb_robin_b1*std::cos(pi*xi));
    if (!hall_vary_eb_robin) {
        return base;
    }
    Real const phase = Real(2.0) * pi * Real(step) / Real(hall_eb_robin_vary_period);
    return base * (Real(1.0) + hall_eb_robin_vary_b_amp*std::cos(phase));
}

Real
MyTest::sourceRHS (Real r, Real z, int step) const noexcept
{
    Real const rc = Real(0.5)*(lob+hib);
    Real const zc = Real(0.5)*(zlo+out);
    Real const rp = Real(0.030);
    Real const zp = Real(0.060);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const phase = hall_vary_source
        ? Real(2.0)*pi*Real(step)/Real(hall_source_period)
        : Real(0.0);
    auto gaussian = [] (Real x, Real xc, Real l) noexcept {
        Real const a = (x-xc)/l;
        return std::exp(-a*a);
    };

    Real src = Real(0.0);
    if (hall_source_mode == 0) {
        src = hall_source_amp
            * gaussian(r, rc, hall_source_lambda_r)
            * gaussian(z, zc, hall_source_lambda_z);
    } else if (hall_source_mode == 1) {
        src = hall_source_amp * gaussian(z, out, hall_source_exit_lambda);
        if (hall_vary_source) {
            src *= Real(1.0) + hall_source_alpha*std::sin(phase);
        }
    } else if (hall_source_mode == 2) {
        src = hall_source_amp
            * gaussian(r, rp, hall_source_lambda_r)
            * gaussian(z, zp, hall_source_lambda_z);
    } else {
        Real const smooth = hall_source_amp
            * (Real(0.6)*gaussian(r, rc, hall_source_lambda_r)*gaussian(z, zc, hall_source_lambda_z)
               + Real(0.4)*gaussian(r, rp, hall_source_lambda_r)*gaussian(z, zp, hall_source_lambda_z));
        Real const eta = Real(0.10)*std::sin(Real(12.0)*pi*r/rhi + phase)
                       * std::sin(Real(10.0)*pi*z/zhi)
                       + Real(0.05)*std::cos(Real(7.0)*pi*r/rhi + Real(9.0)*pi*z/zhi + phase);
        src = smooth * (Real(1.0)+eta);
    }
    return src;
}

void
MyTest::initSolverData ()
{
    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr-1,nz-1,0)});
    geom.define(domain);
    grids.define(domain);
    grids.maxSize(max_grid_size);
    dmap.define(grids);

    buildEB2IndexSpace();
    factory = std::make_unique<EBFArrayBoxFactory>(
        EB2::IndexSpace::top().getLevel(geom), geom, grids, dmap,
        Vector<int>{2,2,2}, EBSupport::full);

    BoxArray nba = amrex::convert(grids, IntVect::TheNodeVector());
    phi.define(nba, dmap, 1, 1, MFInfo().SetArena(The_Managed_Arena()), *factory);
    rhs.define(nba, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    neumann_bc.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                      MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_a.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_b.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_f.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_gn_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_phi_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_a_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_b_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_f_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_node_geom.define(nba, dmap, 6, 1, MFInfo().SetArena(The_Managed_Arena()));

    phi.setVal(0.0);
    rhs.setVal(0.0);
    neumann_bc.setVal(0.0);
    robin_a.setVal(0.0);
    robin_b.setVal(0.0);
    robin_f.setVal(0.0);
    eb_gn_cc.setVal(0.0);
    eb_phi_cc.setVal(0.0);
    eb_robin_a_cc.setVal(0.0);
    eb_robin_b_cc.setVal(0.0);
    eb_robin_f_cc.setVal(0.0);
    eb_node_geom.setVal(0.0);
}

void
MyTest::fillProblem ()
{
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& rarr = rhs.array(mfi);
        auto const& narr = neumann_bc.array(mfi);
        auto const& parr = phi.array(mfi);
        auto const& ra = robin_a.array(mfi);
        auto const& rb = robin_b.array(mfi);
        auto const& rf = robin_f.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real r = plo[0] + Real(i)*dx[0];
                Real z = plo[1] + Real(j)*dx[1];
                rarr(i,j,0) = hall_pic_source_smoke ? sourceRHS(r,z,0) : sigma * lapRZ(r,z);
                // MLNodeLinOp physical face data use positive coordinate
                // derivatives, not outward-normal derivatives.
                if (i == nd.smallEnd(0)) {
                    narr(i,j,0,0) = hall_pic_source_smoke ? Real(0.0) : dPhiDr(r,z);
                }
                if (hall_robin_rhi && i == nd.bigEnd(0)) {
                    ra(i,j,0,1) = hall_robin_a_rhi;
                    rb(i,j,0,1) = hall_robin_b_rhi;
                    rf(i,j,0,1) = hall_pic_source_smoke ? Real(0.0)
                        : hall_robin_a_rhi * phiExact(r,z)
                        + hall_robin_b_rhi * dPhiDr(r,z);
                }
                if (hall_robin_zhi && j == nd.bigEnd(1)) {
                    ra(i,j,0,3) = hall_robin_a_zhi;
                    rb(i,j,0,3) = hall_robin_b_zhi;
                    rf(i,j,0,3) = hall_pic_source_smoke ? Real(0.0)
                        : hall_robin_a_zhi * phiExact(r,z)
                        + hall_robin_b_zhi * dPhiDz(r,z);
                }
                bool is_dirichlet = ((i == nd.bigEnd(0) && !hall_robin_rhi) ||
                                     j == nd.smallEnd(1) ||
                                     (j == nd.bigEnd(1) && !hall_robin_zhi));
                if (is_dirichlet) {
                    parr(i,j,0) = hall_pic_source_smoke ? Real(0.0) : phiExact(r,z);
                }
            }
        }
    }

    for (MFIter mfi(eb_gn_cc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& gn = eb_gn_cc.array(mfi);
        auto const& ep = eb_phi_cc.array(mfi);
        auto const& ea = eb_robin_a_cc.array(mfi);
        auto const& eb = eb_robin_b_cc.array(mfi);
        auto const& ef = eb_robin_f_cc.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                // EB-FVM cut-cell data use the EB normal from fluid to covered.
                gn(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebNormalDerivativeCellAverage(i,j);
                ep(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebDirichletCellAverage(i,j);
                ea(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinACellAverage(i,j);
                eb(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinBCellAverage(i,j);
                ef(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinFCellAverage(i,j);
            }
        }
    }

    if (hall_verbosity >= 1) {
        printRobinSummary();
    }
}

void
MyTest::fillEBRobinBC (int step)
{
    for (MFIter mfi(eb_robin_a_cc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = eb_robin_a_cc.array(mfi);
        auto const& eb = eb_robin_b_cc.array(mfi);
        auto const& ef = eb_robin_f_cc.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                ea(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinACellAverage(i,j,step);
                eb(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinBCellAverage(i,j,step);
                ef(i,j,0) = hall_pic_source_smoke ? Real(0.0)
                    : ebRobinFCellAverage(i,j,step);
            }
        }
    }
}

void
MyTest::fillPicSourceRHS (int step)
{
    AMREX_ALWAYS_ASSERT(hall_pic_source_smoke);

    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& rarr = rhs.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real const r = plo[0] + Real(i)*dx[0];
                Real const z = plo[1] + Real(j)*dx[1];
                rarr(i,j,0) = sourceRHS(r,z,step);
            }
        }
    }
}

void
MyTest::fillEBNodalGeom ()
{
    for (MFIter mfi(eb_node_geom); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& g = eb_node_geom.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                NodeGeom const& ng = nodes[nidx(i,j)];
                g(i,j,0,0) = ng.v2d;
                g(i,j,0,1) = ng.arm;
                g(i,j,0,2) = ng.arp;
                g(i,j,0,3) = ng.azm;
                g(i,j,0,4) = ng.azp;
                g(i,j,0,5) = ng.aeb;
            }
        }
    }
    eb_node_geom.FillBoundary(geom.periodicity());
    if (hall_verbosity >= 1) {
        Print() << "diag_active_set: analytic nodal geometry filled from HallRZ masks\n";
    }
}

void
MyTest::setAnalyticCoarseGeometry (MLEBNodeFVLaplacian& linop)
{
    if (!hall_use_analytic_coarse_geom) { return; }

    int nr_l = nr;
    int nz_l = nz;
    for (int lev = 1; lev <= max_coarsening_level; ++lev) {
        if ((nr_l % 2) != 0 || (nz_l % 2) != 0) { break; }
        nr_l /= 2;
        nz_l /= 2;
        Real const dr_l = (rhi-rlo) / Real(nr_l);
        Real const dz_l = (zhi-zlo) / Real(nz_l);
        Real const idx_lob = (lob-rlo)/dr_l;
        Real const idx_hib = (hib-rlo)/dr_l;
        Real const idx_out = (out-zlo)/dz_l;
        auto fracdist = [] (Real x) noexcept {
            return std::abs(x - std::round(x));
        };
        if (fracdist(idx_lob) >= align_tol ||
            fracdist(idx_hib) >= align_tol ||
            fracdist(idx_out) >= align_tol) {
            if (hall_verbosity >= 1) {
                Print() << "diag_hall_analytic_coarse_geom: stop before lev=" << lev
                        << " because Hall faces are not aligned on this candidate level\n";
            }
            break;
        }

        IntVect const ratio(AMREX_D_DECL(1 << lev, 1 << lev, 1));
        BoxArray cba = amrex::coarsen(grids, ratio);
        DistributionMapping cdm(cba);
        BoxArray nba = amrex::convert(cba, IntVect::TheNodeVector());
        MultiFab cgeom(nba, cdm, 6, 1, MFInfo().SetArena(The_Managed_Arena()));
        cgeom.setVal(Real(0.0));
        for (MFIter mfi(cgeom); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ga = cgeom.array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    NodeGeom const ng = analyticNodeGeom(nr_l, nz_l, i, j);
                    ga(i,j,0,0) = ng.v2d;
                    ga(i,j,0,1) = ng.arm;
                    ga(i,j,0,2) = ng.arp;
                    ga(i,j,0,3) = ng.azm;
                    ga(i,j,0,4) = ng.azp;
                    ga(i,j,0,5) = ng.aeb;
                }
            }
        }
        cgeom.FillBoundary(geom.periodicity());
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_analytic_coarse_geom: set mglev=" << lev
                    << " nr=" << nr_l << " nz=" << nz_l << "\n";
        }
        linop.setEBNodalGeometry(0, lev, cgeom);
    }
}

void
MyTest::solveMMS ()
{
    initSolverData();
    fillProblem();
    fillEBNodalGeom();

    LPInfo info;
    info.setMaxCoarseningLevel(max_coarsening_level);
    if (do_semicoarsening != 0) {
        int const nsc = (max_semicoarsening_level > 0)
            ? max_semicoarsening_level : max_coarsening_level;
        info.setSemicoarsening(true);
        info.setMaxSemicoarseningLevel(nsc);
        info.setSemicoarseningDirection(semicoarsening_direction);
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_semicoarsening: enabled max_level=" << nsc
                    << " direction=" << semicoarsening_direction << "\n";
        }
    }

    Vector<Geometry> pgeom{geom};
    Vector<BoxArray> pgrids{grids};
    Vector<DistributionMapping> pdmap{dmap};
    Vector<EBFArrayBoxFactory const*> pfac{factory.get()};

    MLEBNodeFVLaplacian linop(pgeom, pgrids, pdmap, info, pfac);
    Array<LinOpBCType,AMREX_SPACEDIM> lobc{
        AMREX_D_DECL(LinOpBCType::inhomogNeumann, LinOpBCType::Dirichlet, LinOpBCType::Dirichlet)};
    Array<LinOpBCType,AMREX_SPACEDIM> hibc{
        AMREX_D_DECL(hall_robin_rhi ? LinOpBCType::Robin : LinOpBCType::Dirichlet,
                     hall_robin_zhi ? LinOpBCType::Robin : LinOpBCType::Dirichlet,
                     LinOpBCType::Dirichlet)};
    linop.setDomainBC(lobc, hibc);
    linop.setSigma({AMREX_D_DECL(sigma,sigma,1.0_rt)});
    linop.setRZ(true);
    linop.setLevelBC(0, &neumann_bc, &robin_a, &robin_b, &robin_f);
    linop.setEBFVMForce(true);
    if (hall_eb_bc_type == 0) {
        linop.setEBInhomogNeumann(0, eb_gn_cc);
    } else if (hall_eb_bc_type == 1) {
        linop.setEBFVMDirichlet(0, eb_phi_cc);
    } else {
        linop.setEBFVMRobin(0, eb_robin_a_cc, eb_robin_b_cc, eb_robin_f_cc);
    }
    linop.setEBInhomogNeumannLengthMode(eb_len_mode);
    linop.setEBInhomogNeumannFluxScale(eb_flux_scale);
    linop.setEBNodalGeometry(0, 0, eb_node_geom);
    setAnalyticCoarseGeometry(linop);

    if (hall_verbosity >= 1) {
        Print() << "diag_hall_eb_bc: type=" << hall_eb_bc_type
                << ", robin_a0=" << hall_eb_robin_a0
                << ", robin_a1=" << hall_eb_robin_a1
                << ", robin_b0=" << hall_eb_robin_b0
                << ", robin_b1=" << hall_eb_robin_b1 << "\n";
    }

    if (diag_eb_flux_balance && hall_eb_bc_type == 0) {
        auto dx = geom.CellSizeArray();
        auto plo = geom.ProbLoArray();
        Real q_total = ParallelDescriptor::IOProcessor()
            ? analyticEBFluxRZIntegral() : Real(0.0);
        ParallelDescriptor::ReduceRealSum(q_total);

        MultiFab rhs_all(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_all.setVal(0.0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_all);
        MultiFab rhs_dom(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_dom.setVal(0.0);
        linop.clearEBInhomogNeumann(0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_dom);
        linop.setEBInhomogNeumann(0, eb_gn_cc);
        MultiFab rhs_eb(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                        MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(rhs_eb, rhs_all, 0, 0, 1, 0);
        MultiFab::Subtract(rhs_eb, rhs_dom, 0, 0, 1, 0);

        Real q_added = 0.0;
        Box const nd = surroundingNodes(geom.Domain());
        int const ilo = nd.smallEnd(0);
        auto const& owner_ba = rhs_eb.boxArray();
        for (MFIter mfi(rhs_eb); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ra = rhs_eb.const_array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            int const owner_box = mfi.index();
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Real V = ga(i,j,0,0);
                    if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                        continue;
                    }
                    Real rnode = plo[0] + Real(i)*dx[0];
                    Real rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                    q_added += V * rcv * ra(i,j,0);
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(q_added);
        Real eps_q = std::abs(q_total-q_added) / amrex::max(Real(1.e-50), std::abs(q_total));
        last_q_eb_total = q_total;
        last_q_eb_added = q_added;
        last_q_eb_diff = q_total - q_added;
        last_q_eb_eps = eps_q;
        if (hall_verbosity >= 1) {
            Print() << "diag_eb_flux_balance: q_EB_total_RZ=" << q_total
                    << ", q_EB_added_RZ=" << q_added
                    << ", q_EB_diff_RZ=" << last_q_eb_diff
                    << ", eps_q=" << eps_q << "\n";
        }
    } else if (diag_eb_flux_balance && hall_verbosity >= 1) {
        Print() << "diag_eb_flux_balance: skipped for hall_eb_bc_type="
                << hall_eb_bc_type << "\n";
    }

    MLMG mlmg(linop);
    mlmg.setVerbose(verbose);
    mlmg.setBottomVerbose(bottom_verbose);
    mlmg.setMaxIter(max_iter);

    if (hall_apply_exact_diag) {
        MultiFab exact(phi.boxArray(), phi.DistributionMap(), 1, 1,
                       MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab aexact(phi.boxArray(), phi.DistributionMap(), 1, 0,
                        MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab rhs_work(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                          MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab diff(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                      MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab sum(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                     MFInfo().SetArena(The_Managed_Arena()), *factory);
        auto dx = geom.CellSizeArray();
        auto plo = geom.ProbLoArray();
        for (MFIter mfi(exact); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ea = exact.array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Real const r = plo[0] + Real(i)*dx[0];
                    Real const z = plo[1] + Real(j)*dx[1];
                    ea(i,j,0) = phiExact(r,z);
                }
            }
        }
        exact.FillBoundary(geom.periodicity());
        aexact.setVal(Real(0.0));
        mlmg.prepareForSolve(Vector<MultiFab*>{&phi}, Vector<MultiFab const*>{&rhs});
        linop.apply(0, 0, aexact, exact,
                    MLLinOpT<MultiFab>::BCMode::Inhomogeneous,
                    MLLinOpT<MultiFab>::StateMode::Solution);

        MultiFab::Copy(rhs_work, rhs, 0, 0, 1, 0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_work);
        bool const rhs_scaled = linop.scaleRHS(0, &rhs_work);
        ignore_unused(rhs_scaled);

        MultiFab::Copy(diff, aexact, 0, 0, 1, 0);
        MultiFab::Subtract(diff, rhs_work, 0, 0, 1, 0);
        MultiFab::Copy(sum, aexact, 0, 0, 1, 0);
        MultiFab::Add(sum, rhs_work, 0, 0, 1, 0);
        Real const linf = diff.norm0(0);
        Real const linf_plus = sum.norm0(0);
        Real const anorm = aexact.norm0(0);
        Real const rnorm = rhs_work.norm0(0);
        Print() << "diag_hall_apply_exact: linf=" << linf
                << ", linf_plus=" << linf_plus
                << ", apply_norm=" << anorm
                << ", rhs_norm=" << rnorm
                << ", eb_bc_type=" << hall_eb_bc_type
                << ", rhs_scaled=" << static_cast<int>(rhs_scaled) << "\n";
        if (hall_apply_exact_diag_only) {
            return;
        }
    }

    Vector<MultiFab*> pphi{&phi};
    Vector<MultiFab const*> prhs{&rhs};
    if (hall_pic_source_smoke && hall_tol_ref_diag) {
        Print() << "diag_tol_ref_begin: source_mode=" << hall_source_mode
                << ", ref_tol=" << hall_ref_tol << "\n";
        phi.setVal(Real(0.0));
        Real ref_resid = mlmg.solve(pphi, prhs, hall_ref_tol, abs_tol);
        Print() << "diag_tol_ref_reference: tol=" << hall_ref_tol
                << ", residual=" << ref_resid << "\n";
        checkSmokeDiagnostics(-1, nullptr);

        MultiFab ref_phi(phi.boxArray(), phi.DistributionMap(), 1, 1,
                         MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(ref_phi, phi, 0, 0, 1, 0);
        ref_phi.FillBoundary(geom.periodicity());

        std::array<Real,5> const tols{{Real(1.e-6), Real(1.e-7), Real(1.e-8),
                                       Real(1.e-9), Real(1.e-10)}};
        for (Real tol : tols) {
            phi.setVal(Real(0.0));
            Print() << "diag_tol_ref_solve: tol=" << tol << "\n";
            Real resid = mlmg.solve(pphi, prhs, tol, abs_tol);
            Print() << "diag_tol_ref_residual: tol=" << tol
                    << ", residual=" << resid << "\n";
            checkSmokeDiagnostics(0, nullptr);
            compareToReference(ref_phi, tol);
        }
        return;
    }

    int const nsolve = hall_repeat_solve ? hall_repeat_count : 1;
    MultiFab prev_phi(phi.boxArray(), phi.DistributionMap(), 1, 0,
                      MFInfo().SetArena(The_Managed_Arena()));
    Real solve_time_total = Real(0.0);
    Real solve_time_min = std::numeric_limits<Real>::max();
    Real solve_time_max = Real(0.0);
    Long iter_total = 0;
    for (int k = 0; k < nsolve; ++k) {
        if (hall_pic_source_smoke && hall_vary_source) {
            fillPicSourceRHS(k);
        }
        if (hall_vary_eb_robin) {
            fillEBRobinBC(k);
            linop.setEBFVMRobin(0, eb_robin_a_cc, eb_robin_b_cc, eb_robin_f_cc);
        }
        if (hall_pic_source_smoke && k > 0) {
            MultiFab::Copy(prev_phi, phi, 0, 0, 1, 0);
        }
        Real const solve_start = amrex::second();
        Real resid = mlmg.solve(pphi, prhs, rel_tol, abs_tol);
        Real const solve_time = amrex::second() - solve_start;
        last_solve_iter = mlmg.getNumIters();
        last_solve_resid = resid;
        solve_time_total += solve_time;
        solve_time_min = amrex::min(solve_time_min, solve_time);
        solve_time_max = amrex::max(solve_time_max, solve_time);
        iter_total += last_solve_iter;
        if (hall_verbosity >= 1) {
            Print() << "MLMG final residual = " << resid << "\n";
        }
        if (hall_vary_eb_robin) {
            Print() << "diag_changing_eb_robin_solve: step=" << k
                    << ", solve_time_s=" << solve_time
                    << ", iter=" << last_solve_iter
                    << ", residual=" << resid << "\n";
        }
        if (hall_pic_source_smoke) {
            checkSmokeDiagnostics(k, (k > 0) ? &prev_phi : nullptr);
        } else {
            checkError();
        }
    }
    if (hall_vary_eb_robin) {
        Print() << "diag_changing_eb_robin_summary: nsolve=" << nsolve
                << ", total_solve_time_s=" << solve_time_total
                << ", avg_solve_time_s=" << solve_time_total / Real(nsolve)
                << ", min_solve_time_s=" << solve_time_min
                << ", max_solve_time_s=" << solve_time_max
                << ", avg_iter=" << Real(iter_total) / Real(nsolve)
                << ", last_residual=" << last_solve_resid << "\n";
    }
}

void
MyTest::checkError () const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab ex(phi.boxArray(), phi.DistributionMap(), 1, 0,
                MFInfo().SetArena(The_Managed_Arena()));
    MultiFab err(phi.boxArray(), phi.DistributionMap(), 1, 0,
                 MFInfo().SetArena(The_Managed_Arena()));
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(ex); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = ex.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real r = plo[0] + Real(i)*dx[0];
                Real z = plo[1] + Real(j)*dx[1];
                ea(i,j,0) = phiExact(r,z);
            }
        }
    }
    MultiFab::Copy(err, sol, 0, 0, 1, 0);
    MultiFab::Subtract(err, ex, 0, 0, 1, 0);
    auto const& owner_ba = err.boxArray();
    Real err_inf = 0.0;
    Real ref_inf = 0.0;
    Real num = 0.0;
    Real den = 0.0;
    Real axis_max = 0.0;
    Real phi_min = std::numeric_limits<Real>::max();
    Real phi_max = -std::numeric_limits<Real>::max();
    Real er_min = std::numeric_limits<Real>::max();
    Real er_max = -std::numeric_limits<Real>::max();
    Real ez_min = std::numeric_limits<Real>::max();
    Real ez_max = -std::numeric_limits<Real>::max();
    Real er_num = 0.0;
    Real er_den = 0.0;
    Real ez_num = 0.0;
    Real ez_den = 0.0;
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);
    for (MFIter mfi(err); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& er = err.const_array(mfi);
        auto const& ref = ex.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                err_inf = amrex::max(err_inf, std::abs(er(i,j,0)));
                ref_inf = amrex::max(ref_inf, std::abs(ref(i,j,0)));
                Real rnode = plo[0] + Real(i)*dx[0];
                Real rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real Veff = V * rcv;
                phi_min = amrex::min(phi_min, pa(i,j,0));
                phi_max = amrex::max(phi_max, pa(i,j,0));
                num += Veff * er(i,j,0) * er(i,j,0);
                den += Veff * ref(i,j,0) * ref(i,j,0);
                if (i <= ilo + 1) {
                    axis_max = amrex::max(axis_max, std::abs(er(i,j,0)));
                }

                bool have_er = false;
                Real er_numval = Real(0.0);
                if (i > ilo && i < ihi && active(i-1,j) && active(i+1,j)) {
                    er_numval = -(pa(i+1,j,0)-pa(i-1,j,0))/(Real(2.0)*dx[0]);
                    have_er = true;
                } else if (i == ilo && active(i+1,j)) {
                    er_numval = -(pa(i+1,j,0)-pa(i,j,0))/dx[0];
                    have_er = true;
                } else if (i == ihi && active(i-1,j)) {
                    er_numval = -(pa(i,j,0)-pa(i-1,j,0))/dx[0];
                    have_er = true;
                }
                if (have_er) {
                    Real const er_ex = -dPhiDr(rnode, plo[1] + Real(j)*dx[1]);
                    er_min = amrex::min(er_min, er_numval);
                    er_max = amrex::max(er_max, er_numval);
                    er_num += Veff * (er_numval-er_ex) * (er_numval-er_ex);
                    er_den += Veff * er_ex * er_ex;
                }

                bool have_ez = false;
                Real ez_numval = Real(0.0);
                if (j > jlo && j < jhi && active(i,j-1) && active(i,j+1)) {
                    ez_numval = -(pa(i,j+1,0)-pa(i,j-1,0))/(Real(2.0)*dx[1]);
                    have_ez = true;
                } else if (j == jlo && active(i,j+1)) {
                    ez_numval = -(pa(i,j+1,0)-pa(i,j,0))/dx[1];
                    have_ez = true;
                } else if (j == jhi && active(i,j-1)) {
                    ez_numval = -(pa(i,j,0)-pa(i,j-1,0))/dx[1];
                    have_ez = true;
                }
                if (have_ez) {
                    Real const ez_ex = -dPhiDz(rnode, plo[1] + Real(j)*dx[1]);
                    ez_min = amrex::min(ez_min, ez_numval);
                    ez_max = amrex::max(ez_max, ez_numval);
                    ez_num += Veff * (ez_numval-ez_ex) * (ez_numval-ez_ex);
                    ez_den += Veff * ez_ex * ez_ex;
                }
            }
        }
    }
    ParallelDescriptor::ReduceRealMax(err_inf);
    ParallelDescriptor::ReduceRealMax(ref_inf);
    ParallelDescriptor::ReduceRealSum(num);
    ParallelDescriptor::ReduceRealSum(den);
    ParallelDescriptor::ReduceRealMax(axis_max);
    ParallelDescriptor::ReduceRealMin(phi_min);
    ParallelDescriptor::ReduceRealMax(phi_max);
    ParallelDescriptor::ReduceRealMin(er_min);
    ParallelDescriptor::ReduceRealMax(er_max);
    ParallelDescriptor::ReduceRealMin(ez_min);
    ParallelDescriptor::ReduceRealMax(ez_max);
    ParallelDescriptor::ReduceRealSum(er_num);
    ParallelDescriptor::ReduceRealSum(er_den);
    ParallelDescriptor::ReduceRealSum(ez_num);
    ParallelDescriptor::ReduceRealSum(ez_den);
    Real rel_inf = err_inf / amrex::max(Real(1.e-50), ref_inf);
    Real rel_l2_vr = std::sqrt(num) / amrex::max(Real(1.e-50), std::sqrt(den));
    Real rel_l2_er = std::sqrt(er_num) / amrex::max(Real(1.e-50), std::sqrt(er_den));
    Real rel_l2_ez = std::sqrt(ez_num) / amrex::max(Real(1.e-50), std::sqrt(ez_den));
    Print() << "relLinf = " << rel_inf << "\n";
    Print() << "relL2_Vr = " << rel_l2_vr << "\n";
    Print() << "diag_axis_error: max_abs_r_lt_2h=" << axis_max << "\n";
    Print() << "diag_phi_range: min=" << phi_min << ", max=" << phi_max << "\n";
    Print() << "diag_E_range: Er_min=" << er_min << ", Er_max=" << er_max
            << ", Ez_min=" << ez_min << ", Ez_max=" << ez_max << "\n";
    Print() << "relL2_Er_Vr = " << rel_l2_er << "\n";
    Print() << "relL2_Ez_Vr = " << rel_l2_ez << "\n";
}

void
MyTest::checkSmokeDiagnostics (int repeat_iter, MultiFab const* prev_phi) const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab prev;
    if (prev_phi != nullptr) {
        prev.define(phi.boxArray(), phi.DistributionMap(), 1, 1,
                    MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(prev, *prev_phi, 0, 0, 1, 0);
        prev.FillBoundary(geom.periodicity());
    }

    auto const& owner_ba = sol.boxArray();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);

    Real phi_min = std::numeric_limits<Real>::max();
    Real phi_max = -std::numeric_limits<Real>::max();
    Real phi_sum = Real(0.0);
    Real vol_sum = Real(0.0);
    Real er_min = std::numeric_limits<Real>::max();
    Real er_max = -std::numeric_limits<Real>::max();
    Real ez_min = std::numeric_limits<Real>::max();
    Real ez_max = -std::numeric_limits<Real>::max();
    Real maxE_channel = Real(0.0);
    Real maxE_plume = Real(0.0);
    Real maxE_nearEB = Real(0.0);
    Real maxE_nearAxis = Real(0.0);
    Real dphi_num = Real(0.0);
    Real dphi_den = Real(0.0);
    Real dE_num = Real(0.0);
    Real dE_den = Real(0.0);
    Long nan_count = 0;
    Long inf_count = 0;

    for (MFIter mfi(sol); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        Array4<Real const> pprev;
        if (prev_phi != nullptr) {
            pprev = prev.const_array(mfi);
        }
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        auto er_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (ii > ilo && ii < ihi && active(ii-1,jj) && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii-1,jj,0))/(Real(2.0)*dx[0]);
            }
            if (ii == ilo && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii,jj,0))/dx[0];
            }
            if (ii == ihi && active(ii-1,jj)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii-1,jj,0))/dx[0];
            }
            return Real(0.0);
        };
        auto ez_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (jj > jlo && jj < jhi && active(ii,jj-1) && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj-1,0))/(Real(2.0)*dx[1]);
            }
            if (jj == jlo && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj,0))/dx[1];
            }
            if (jj == jhi && active(ii,jj-1)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii,jj-1,0))/dx[1];
            }
            return Real(0.0);
        };

        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                Real const rval = pa(i,j,0);
                if (std::isnan(rval)) { ++nan_count; continue; }
                if (!std::isfinite(rval)) { ++inf_count; continue; }
                Real const rnode = plo[0] + Real(i)*dx[0];
                Real const znode = plo[1] + Real(j)*dx[1];
                Real const rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real const Veff = V * rcv;
                phi_min = amrex::min(phi_min, rval);
                phi_max = amrex::max(phi_max, rval);
                phi_sum += Veff * rval;
                vol_sum += Veff;
                dphi_den += Veff * rval * rval;
                if (prev_phi != nullptr) {
                    Real const d = rval - pprev(i,j,0);
                    dphi_num += Veff * d * d;
                }

                bool okr = false, okz = false;
                Real const er = er_at(pa, i, j, okr);
                Real const ez = ez_at(pa, i, j, okz);
                if (!okr || !okz || !std::isfinite(er) || !std::isfinite(ez)) {
                    if ((okr && !std::isfinite(er)) || (okz && !std::isfinite(ez))) { ++inf_count; }
                    continue;
                }
                er_min = amrex::min(er_min, er);
                er_max = amrex::max(er_max, er);
                ez_min = amrex::min(ez_min, ez);
                ez_max = amrex::max(ez_max, ez);
                Real const emag = std::sqrt(er*er + ez*ez);
                if (znode < out && rnode > lob && rnode < hib) {
                    maxE_channel = amrex::max(maxE_channel, emag);
                }
                if (znode >= out) {
                    maxE_plume = amrex::max(maxE_plume, emag);
                }
                Real const deb = amrex::min(amrex::min(std::abs(rnode-lob), std::abs(rnode-hib)),
                                            std::abs(znode-out));
                if (deb < Real(2.0)*amrex::max(dx[0],dx[1])) {
                    maxE_nearEB = amrex::max(maxE_nearEB, emag);
                }
                if (rnode < Real(2.0)*dx[0]) {
                    maxE_nearAxis = amrex::max(maxE_nearAxis, emag);
                }
                dE_den += Veff * emag * emag;
                if (prev_phi != nullptr) {
                    bool okr0 = false, okz0 = false;
                    Real const er0 = er_at(pprev, i, j, okr0);
                    Real const ez0 = ez_at(pprev, i, j, okz0);
                    if (okr0 && okz0 && std::isfinite(er0) && std::isfinite(ez0)) {
                        dE_num += Veff * ((er-er0)*(er-er0) + (ez-ez0)*(ez-ez0));
                    }
                }
            }
        }
    }

    ParallelDescriptor::ReduceRealMin(phi_min);
    ParallelDescriptor::ReduceRealMax(phi_max);
    ParallelDescriptor::ReduceRealSum(phi_sum);
    ParallelDescriptor::ReduceRealSum(vol_sum);
    ParallelDescriptor::ReduceRealMin(er_min);
    ParallelDescriptor::ReduceRealMax(er_max);
    ParallelDescriptor::ReduceRealMin(ez_min);
    ParallelDescriptor::ReduceRealMax(ez_max);
    ParallelDescriptor::ReduceRealMax(maxE_channel);
    ParallelDescriptor::ReduceRealMax(maxE_plume);
    ParallelDescriptor::ReduceRealMax(maxE_nearEB);
    ParallelDescriptor::ReduceRealMax(maxE_nearAxis);
    ParallelDescriptor::ReduceRealSum(dphi_num);
    ParallelDescriptor::ReduceRealSum(dphi_den);
    ParallelDescriptor::ReduceRealSum(dE_num);
    ParallelDescriptor::ReduceRealSum(dE_den);
    ParallelDescriptor::ReduceLongSum(nan_count);
    ParallelDescriptor::ReduceLongSum(inf_count);

    Real const phi_mean = phi_sum / amrex::max(Real(1.e-50), vol_sum);
    Real const rel_dphi = (prev_phi == nullptr) ? Real(0.0)
        : std::sqrt(dphi_num) / amrex::max(Real(1.e-50), std::sqrt(dphi_den));
    Real const rel_dE = (prev_phi == nullptr) ? Real(0.0)
        : std::sqrt(dE_num) / amrex::max(Real(1.e-50), std::sqrt(dE_den));
    if (hall_verbosity == 0) {
        Real const emax = amrex::max(amrex::max(maxE_channel, maxE_plume),
                                    amrex::max(maxE_nearEB, maxE_nearAxis));
        Print() << "pic_smoke_summary: step=" << repeat_iter
                << ", iter=" << last_solve_iter
                << ", residual=" << last_solve_resid
                << ", q_EB_diff_RZ=" << last_q_eb_diff
                << ", phi_min=" << phi_min
                << ", phi_max=" << phi_max
                << ", E_max=" << emax
                << ", nan_count=" << nan_count
                << ", inf_count=" << inf_count
                << ", rel_delta_phi=" << rel_dphi
                << ", rel_delta_E=" << rel_dE << "\n";
        return;
    }
    Print() << "diag_pic_smoke: repeat=" << repeat_iter
            << ", phi_min=" << phi_min
            << ", phi_max=" << phi_max
            << ", phi_mean=" << phi_mean
            << ", Er_min=" << er_min
            << ", Er_max=" << er_max
            << ", Ez_min=" << ez_min
            << ", Ez_max=" << ez_max
            << ", maxE_channel=" << maxE_channel
            << ", maxE_plume=" << maxE_plume
            << ", maxE_nearEB=" << maxE_nearEB
            << ", maxE_nearAxis=" << maxE_nearAxis
            << ", nan_count=" << nan_count
            << ", inf_count=" << inf_count
            << ", rel_delta_phi=" << rel_dphi
            << ", rel_delta_E=" << rel_dE << "\n";
}

void
MyTest::compareToReference (MultiFab const& ref_phi, Real tol) const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab ref(ref_phi.boxArray(), ref_phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(ref, ref_phi, 0, 0, 1, 1);
    ref.FillBoundary(geom.periodicity());

    auto const& owner_ba = sol.boxArray();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);

    Real dphi_num = Real(0.0);
    Real phi_den = Real(0.0);
    Real der_num = Real(0.0);
    Real er_den = Real(0.0);
    Real dez_num = Real(0.0);
    Real ez_den = Real(0.0);
    Real maxDE_channel = Real(0.0);
    Real maxDE_plume = Real(0.0);
    Real maxDE_nearEB = Real(0.0);
    Real maxDE_nearAxis = Real(0.0);

    for (MFIter mfi(sol); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& pr = ref.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        auto er_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (ii > ilo && ii < ihi && active(ii-1,jj) && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii-1,jj,0))/(Real(2.0)*dx[0]);
            }
            if (ii == ilo && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii,jj,0))/dx[0];
            }
            if (ii == ihi && active(ii-1,jj)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii-1,jj,0))/dx[0];
            }
            return Real(0.0);
        };
        auto ez_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (jj > jlo && jj < jhi && active(ii,jj-1) && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj-1,0))/(Real(2.0)*dx[1]);
            }
            if (jj == jlo && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj,0))/dx[1];
            }
            if (jj == jhi && active(ii,jj-1)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii,jj-1,0))/dx[1];
            }
            return Real(0.0);
        };

        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                Real const rnode = plo[0] + Real(i)*dx[0];
                Real const znode = plo[1] + Real(j)*dx[1];
                Real const rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real const Veff = V * rcv;
                Real const dp = pa(i,j,0) - pr(i,j,0);
                dphi_num += Veff * dp * dp;
                phi_den += Veff * pr(i,j,0) * pr(i,j,0);

                bool okr = false, okz = false, okrr = false, okzr = false;
                Real const er = er_at(pa, i, j, okr);
                Real const ez = ez_at(pa, i, j, okz);
                Real const err = er_at(pr, i, j, okrr);
                Real const ezr = ez_at(pr, i, j, okzr);
                if (!(okr && okz && okrr && okzr)) { continue; }
                Real const der = er-err;
                Real const dez = ez-ezr;
                der_num += Veff * der * der;
                er_den += Veff * err * err;
                dez_num += Veff * dez * dez;
                ez_den += Veff * ezr * ezr;
                Real const dE = std::sqrt(der*der + dez*dez);
                if (znode < out && rnode > lob && rnode < hib) {
                    maxDE_channel = amrex::max(maxDE_channel, dE);
                }
                if (znode >= out) {
                    maxDE_plume = amrex::max(maxDE_plume, dE);
                }
                Real const deb = amrex::min(amrex::min(std::abs(rnode-lob), std::abs(rnode-hib)),
                                            std::abs(znode-out));
                if (deb < Real(2.0)*amrex::max(dx[0],dx[1])) {
                    maxDE_nearEB = amrex::max(maxDE_nearEB, dE);
                }
                if (rnode < Real(2.0)*dx[0]) {
                    maxDE_nearAxis = amrex::max(maxDE_nearAxis, dE);
                }
            }
        }
    }

    ParallelDescriptor::ReduceRealSum(dphi_num);
    ParallelDescriptor::ReduceRealSum(phi_den);
    ParallelDescriptor::ReduceRealSum(der_num);
    ParallelDescriptor::ReduceRealSum(er_den);
    ParallelDescriptor::ReduceRealSum(dez_num);
    ParallelDescriptor::ReduceRealSum(ez_den);
    ParallelDescriptor::ReduceRealMax(maxDE_channel);
    ParallelDescriptor::ReduceRealMax(maxDE_plume);
    ParallelDescriptor::ReduceRealMax(maxDE_nearEB);
    ParallelDescriptor::ReduceRealMax(maxDE_nearAxis);

    Print() << "diag_tol_ref_compare: tol=" << tol
            << ", rel_delta_phi=" << std::sqrt(dphi_num)/amrex::max(Real(1.e-50), std::sqrt(phi_den))
            << ", rel_delta_Er=" << std::sqrt(der_num)/amrex::max(Real(1.e-50), std::sqrt(er_den))
            << ", rel_delta_Ez=" << std::sqrt(dez_num)/amrex::max(Real(1.e-50), std::sqrt(ez_den))
            << ", max_deltaE_channel=" << maxDE_channel
            << ", max_deltaE_plume=" << maxDE_plume
            << ", max_deltaE_nearEB=" << maxDE_nearEB
            << ", max_deltaE_nearAxis=" << maxDE_nearAxis << "\n";
}
