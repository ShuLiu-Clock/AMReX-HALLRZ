#ifndef MYTEST_H_
#define MYTEST_H_

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <array>
#include <memory>
#include <string>

namespace amrex {
class MLEBNodeFVLaplacian;
}

class MyTest
{
public:
    void run ();

private:
    struct Rect {
        amrex::Real rlo, rhi, zlo, zhi;
    };

    struct NodeGeom {
        amrex::Real v2d = 0.0;
        amrex::Real arm = 0.0;
        amrex::Real arp = 0.0;
        amrex::Real azm = 0.0;
        amrex::Real azp = 0.0;
        amrex::Real aeb = 0.0;
        amrex::Real vrz = 0.0;
        char type = 'X';
    };

    struct SegmentSummary {
        std::string name;
        std::array<amrex::Real,2> normal{{0.0,0.0}};
        amrex::Real a2d_exact = 0.0;
        amrex::Real arz_exact = 0.0;
        amrex::Real a2d_nodal = 0.0;
        amrex::Real arz_nodal = 0.0;
    };

    int nr = 8;
    int nz = 8;
    amrex::Real rlo = 0.0;
    amrex::Real rhi = 1.0;
    amrex::Real zlo = 0.0;
    amrex::Real zhi = 1.0;
    amrex::Real out = 0.5;
    amrex::Real lob = 0.25;
    amrex::Real hib = 0.75;
    bool print_geometry = true;
    bool check_eb2 = true;
    int do_solve = 0;
    int max_grid_size = 64;
    int max_coarsening_level = 30;
    int do_semicoarsening = 0;
    int max_semicoarsening_level = 0;
    int semicoarsening_direction = -1;
    int verbose = 2;
    int bottom_verbose = 0;
    int bottom_solver_type = -1;
    int bottom_max_iter = -1;
    int bottom_smooth = -1;
    int final_smooth = -1;
    int hall_verbosity = 2;
    int max_iter = 200;
    amrex::Real rel_tol = 1.e-12;
    amrex::Real abs_tol = 0.0;
    amrex::Real bottom_rel_tol = -1.0;
    amrex::Real bottom_abs_tol = -1.0;
    amrex::Real sigma = 1.0;
    amrex::Real eb_gn_scale = 1.0;
    int eb_len_mode = 1;
    amrex::Real eb_flux_scale = 1.0;
    // EB-FVM BC type: 0 = exact Neumann, 1 = exact Dirichlet, 2 = exact Robin.
    int hall_eb_bc_type = 0;
    amrex::Real hall_eb_robin_a0 = 1.0;
    amrex::Real hall_eb_robin_a1 = 0.25;
    amrex::Real hall_eb_robin_b0 = 1.0;
    amrex::Real hall_eb_robin_b1 = 0.10;
    int diag_eb_flux_balance = 1;
    int hall_diag_coarse = 0;
    int hall_diag_coarse_max_level = 8;
    int hall_diag_mg_chain = 0;
    int hall_diag_mg_chain_max_level = 10;
    int hall_diag_mg_chain_topn = 8;
    amrex::Real hall_diag_mg_chain_warn_vratio = 1.e-2;
    amrex::Real hall_diag_mg_chain_tiny_vratio = 1.e-3;
    int hall_use_analytic_coarse_geom = 0;
    int hall_robin_zhi = 0;
    int hall_robin_rhi = 0;
    amrex::Real hall_robin_a_zhi = 1.0;
    amrex::Real hall_robin_b_zhi = 1.0;
    amrex::Real hall_robin_a_rhi = 1.0;
    amrex::Real hall_robin_b_rhi = 1.0;
    int hall_mms_case = 0;
    amrex::Real hall_mms_phi_c = 200.0;
    amrex::Real hall_mms_A_r = 20.0;
    amrex::Real hall_mms_A_z = -30.0;
    amrex::Real hall_mms_A_rz = 15.0;
    amrex::Real hall_mms_A_s = 5.0;
    amrex::Real hall_mms_A_e = 20.0;
    amrex::Real hall_mms_w_e = 0.003;
    amrex::Real hall_mms_A_p = 15.0;
    amrex::Real hall_mms_z_c = 0.060;
    amrex::Real hall_mms_rho_c = 0.1836734693877551;
    amrex::Real hall_mms_lambda_z = 0.006;
    amrex::Real hall_mms_lambda_r = 0.15;
    amrex::Real hall_mms_A_c = 10.0;
    amrex::Real hall_mms_delta_r = 0.002;
    amrex::Real hall_mms_delta_z = 0.002;
    int hall_pic_source_smoke = 0;
    int hall_warpx_repro = 0;
    amrex::Real hall_inlet_phi = 0.0;
    amrex::Real hall_phi_inf = 0.0;
    amrex::Real hall_cathode_rmin = -1.0;
    amrex::Real hall_cathode_rmax = -1.0;
    amrex::Real hall_cathode_potential = 0.0;
    int hall_source_mode = 0;
    amrex::Real hall_source_amp = 1.0;
    amrex::Real hall_source_lambda_r = 0.004;
    amrex::Real hall_source_lambda_z = 0.006;
    amrex::Real hall_source_exit_lambda = 0.003;
    int hall_repeat_solve = 0;
    int hall_repeat_count = 1;
    int hall_vary_source = 0;
    amrex::Real hall_source_alpha = 0.02;
    int hall_source_period = 50;
    int hall_vary_eb_robin = 0;
    amrex::Real hall_eb_robin_vary_a_amp = 0.10;
    amrex::Real hall_eb_robin_vary_b_amp = 0.05;
    int hall_eb_robin_vary_period = 7;
    int hall_apply_exact_diag = 0;
    int hall_apply_exact_diag_only = 0;
    int hall_diag_rap = 0;
    int hall_diag_rap_only = 0;
    int hall_diag_rap_fmglev = 6;
    int hall_diag_rap_smooth_iters = 8;
    int hall_diag_tail = 0;
    int hall_diag_tail_only = 0;
    int hall_diag_tail_exact = 0;
    int hall_diag_tail_exact_only = 0;
    int hall_diag_tail_exact_level_L = -1;
    int hall_diag_tail_exact_build_matrix = 1;
    int hall_diag_tail_exact_dump_matrix_stats = 1;
    int hall_diag_tail_exact_dump_residual_split = 1;
    int hall_diag_tail_exact_dump_nullspace = 1;
    int hall_diag_tail_exact_dump_column_influence = 1;
    int hall_diag_tail_harmonic = 0;
    int hall_diag_tail_harmonic_protect_topn = 32;
    int hall_diag_tail_harmonic_boundary_width = 2;
    int hall_diag_tail_harmonic_nullspace_support_topn = 8;
    int hall_diag_tail_harmonic_normalize_p1 = 1;
    int hall_diag_level_harmonic = 0;
    int hall_diag_level_harmonic_boundary_width = 1;
    int hall_diag_level_harmonic_protect_eb = 1;
    int hall_diag_level_harmonic_protect_sliver = 1;
    int hall_diag_level_harmonic_normalize_p1 = 0;
    int hall_diag_level_harmonic_particular = 1;
    int hall_diag_level_harmonic_krylov = 1;
    int hall_diag_level_harmonic_mf_krylov = 1;
    int hall_diag_level_harmonic_construct_blocks = 0;
    int hall_diag_level_harmonic_krylov_max_iter = 2000;
    amrex::Real hall_diag_level_harmonic_krylov_tol = 1.e-10;
    int hall_diag_tail_exact_disable_mg_solve = 1;
    int hall_diag_tail_exact_max_dof_dense = 2000;
    int hall_diag_tail_exact_max_iter = 10000;
    int hall_diag_tail_exact_topn = 20;
    int hall_diag_tail_exact_nullspace_max_modes = 8;
    amrex::Real hall_diag_tail_exact_tol = 1.e-12;
    amrex::Real hall_diag_tail_exact_pivot_tol_scale = 1.e-13;
    amrex::Real hall_diag_tail_harmonic_metric_floor = 1.e-14;
    amrex::Real hall_diag_tail_harmonic_null_support_rel = 1.e-8;
    std::string hall_diag_tail_exact_solve = "dense_lu";
    std::string hall_diag_tail_exact_report;
    int hall_tol_ref_diag = 0;
    amrex::Real hall_ref_tol = 1.e-10;
    amrex::Real align_tol = 1.e-12;
    mutable int last_solve_iter = -1;
    mutable amrex::Real last_solve_resid = 0.0;
    mutable amrex::Real last_q_eb_total = 0.0;
    mutable amrex::Real last_q_eb_added = 0.0;
    mutable amrex::Real last_q_eb_diff = 0.0;
    mutable amrex::Real last_q_eb_eps = 0.0;

    amrex::Vector<NodeGeom> nodes;
    amrex::Vector<char> cell_type;
    amrex::Vector<SegmentSummary> segments;
    amrex::Geometry geom;
    amrex::BoxArray grids;
    amrex::DistributionMapping dmap;
    std::unique_ptr<amrex::EBFArrayBoxFactory> factory;
    amrex::MultiFab phi;
    amrex::MultiFab rhs;
    amrex::MultiFab neumann_bc;
    amrex::MultiFab robin_a;
    amrex::MultiFab robin_b;
    amrex::MultiFab robin_f;
    amrex::MultiFab eb_gn_cc;
    amrex::MultiFab eb_phi_cc;
    amrex::MultiFab eb_robin_a_cc;
    amrex::MultiFab eb_robin_b_cc;
    amrex::MultiFab eb_robin_f_cc;
    amrex::MultiFab eb_node_geom;

    int ilob = -1;
    int ihib = -1;
    int jout = -1;
    amrex::Real dr = 0.0;
    amrex::Real dz = 0.0;

    [[nodiscard]] int nidx (int i, int j) const noexcept { return i + (nr+1)*j; }
    [[nodiscard]] int cidx (int i, int j) const noexcept { return i + nr*j; }

    void readParameters ();
    void checkInputs ();
    void buildGeometry ();
    void buildEB2IndexSpace () const;
    void checkEB2CutCells () const;
    void printCoarseDiagnostics () const;
    void printMGChainDiagnostics () const;
    void initSolverData ();
    void fillProblem ();
    void fillEBRobinBC (int step);
    void fillEBNodalGeom ();
    void setAnalyticCoarseGeometry (amrex::MLEBNodeFVLaplacian& linop);
    void runRAPDiagnostics (amrex::MLEBNodeFVLaplacian& linop);
    void runTailDiagnostics (amrex::MLEBNodeFVLaplacian& linop);
    void runTailExactDiagnostics (amrex::MLEBNodeFVLaplacian& linop);
    void solveMMS ();
    void checkError () const;
    void buildCellMap ();
    void computeNode (int i, int j);
    void computeSegments ();
    void printSummary () const;
    void printMaps () const;
    void printRobinSummary () const;

    [[nodiscard]] amrex::Real rectArea (Rect const& a, Rect const& b) const noexcept;
    [[nodiscard]] amrex::Real rectRZVolume (Rect const& a, Rect const& b) const noexcept;
    [[nodiscard]] amrex::Real verticalFluidLength (amrex::Real r, amrex::Real za, amrex::Real zb) const noexcept;
    [[nodiscard]] amrex::Real horizontalFluidLength (amrex::Real z, amrex::Real ra, amrex::Real rb) const noexcept;
    [[nodiscard]] amrex::Real ebLengthInNode (int seg, Rect const& d) const noexcept;
    [[nodiscard]] amrex::Real ebRZMeasureInNode (int seg, Rect const& d) const noexcept;
    [[nodiscard]] amrex::Real ebBoundaryCellAverage (int i, int j,
                                                      int quantity,
                                                      int step = 0) const noexcept;
    [[nodiscard]] amrex::Real ebNormalDerivativeCellAverage (int i, int j) const noexcept;
    [[nodiscard]] amrex::Real ebDirichletCellAverage (int i, int j) const noexcept;
    [[nodiscard]] amrex::Real ebRobinACellAverage (int i, int j,
                                                   int step = 0) const noexcept;
    [[nodiscard]] amrex::Real ebRobinBCellAverage (int i, int j,
                                                   int step = 0) const noexcept;
    [[nodiscard]] amrex::Real ebRobinFCellAverage (int i, int j,
                                                   int step = 0) const noexcept;
    [[nodiscard]] amrex::Real analyticEBFluxRZIntegral () const noexcept;
    [[nodiscard]] bool hostOwnerNode (amrex::BoxArray const& ba, int box_index,
                                      int i, int j) const noexcept;
    [[nodiscard]] bool isPhysicalBoundaryNode (int i, int j) const noexcept;
    [[nodiscard]] bool isEBNode (NodeGeom const& g) const noexcept;
    [[nodiscard]] amrex::Real physicalBoundaryMeasure (int face) const noexcept;
    [[nodiscard]] int physicalBoundaryActiveNodeCount (int face) const noexcept;
    [[nodiscard]] amrex::Real eb2BoxGrow () const noexcept;
    [[nodiscard]] amrex::Real phiExact (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] amrex::Real dPhiDr (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] amrex::Real dPhiDz (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] amrex::Real lapRZ (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] amrex::Real warpxDomainRobinA (int face, amrex::Real r,
                                                 amrex::Real z) const noexcept;
    void warpxEBRobin (amrex::Real r, amrex::Real z, amrex::Real& a,
                       amrex::Real& b, amrex::Real& f) const noexcept;
    [[nodiscard]] amrex::Real ebRobinA (amrex::Real r, amrex::Real z,
                                        int step = 0) const noexcept;
    [[nodiscard]] amrex::Real ebRobinB (amrex::Real r, amrex::Real z,
                                        int step = 0) const noexcept;
    [[nodiscard]] amrex::Real sourceRHS (amrex::Real r, amrex::Real z,
                                         int step = 0) const noexcept;
    [[nodiscard]] NodeGeom analyticNodeGeom (int nr_l, int nz_l, int i, int j) const noexcept;
    [[nodiscard]] amrex::Vector<std::array<amrex::Real,6> >
        analyticLevelGeometry (int nr_l, int nz_l) const;
    [[nodiscard]] amrex::Vector<std::array<amrex::Real,6> >
        coarsenLevelGeometry (amrex::Vector<std::array<amrex::Real,6> > const& fine,
                              int nf_r, int nf_z) const;
    void compareLevelGeometry (int lev, int nr_l, int nz_l,
                               amrex::Vector<std::array<amrex::Real,6> > const& geom_l) const;
    void printCoarseEB2Flags (int lev, int nr_l, int nz_l) const;

    void printCellMap () const;
    void printNodeMap () const;
    void printScalarNodeMap (std::string const& name,
                             amrex::Vector<amrex::Real> const& values) const;
    void printEB2FlagMap (amrex::Vector<char> const& eb2_map) const;
    void checkSmokeDiagnostics (int repeat_iter,
                                amrex::MultiFab const* prev_phi = nullptr) const;
    void compareToReference (amrex::MultiFab const& ref_phi, amrex::Real tol) const;
    void fillPicSourceRHS (int step);

    [[nodiscard]] int classifyEBSegment (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] int classifyPhysicalBoundaryEB (amrex::Real r, amrex::Real z) const noexcept;
    [[nodiscard]] amrex::Real expectedNormalDot (int seg, amrex::Real nr, amrex::Real nz) const noexcept;
};

#endif
