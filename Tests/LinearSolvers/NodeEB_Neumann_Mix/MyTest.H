#ifndef NODE_EB_NEUMANN_SIMPLE_MYTEST_H_
#define NODE_EB_NEUMANN_SIMPLE_MYTEST_H_

#include <AMReX_EBFabFactory.H>
#include <AMReX_MLEBNodeFVLaplacian.H>
#include <AMReX_MLMG.H>

class MyTest
{
public:
    MyTest();
    void solve();
    void checkError() const;

private:
    void readParameters();
    void initGrids();
    void initEB();
    void initData();
    void fillProblem();
    void fillEBNodalGeom();
    void setDomainDirichlet();
    void dumpGeom() const;

    int n_cell = 64;
    int max_grid_size = 32;
    amrex::Real sigma = 1.0;

    amrex::Real x_lo = 0.0;
    amrex::Real x_hi = 1.0;
    amrex::Real y_lo = 0.0;
    amrex::Real y_hi = 1.0;

    amrex::Real eb_line_k = 0.25;
    amrex::Real eb_line_b = 0.35;
    amrex::Real eb_gn_scale = 1.0;
    int eb_len_mode = 1;
    amrex::Real eb_flux_scale = 1.0;
    int diag_eb_flux_balance = 1;
    int max_coarsening_level = 30;
    int do_solve = 0;
    int diag_only = 0;
    // Legacy selector:
    // 0: mixed (xlo/ylo Dirichlet, xhi/yhi inhomog Neumann)
    // 1: all-Neumann (non-periodic directions)
    // >=2 can be overridden by face-wise bc_*_type below.
    int bc_mode = 0;
    // Face-wise physical BC type override (non-periodic faces only):
    // 0: Dirichlet, 1: inhomogeneous Neumann, 2: Robin.
    // If any value >=0 is provided, face-wise types are used instead of bc_mode.
    int bc_xlo_type = -1;
    int bc_xhi_type = -1;
    int bc_ylo_type = -1;
    int bc_yhi_type = -1;
    // Robin coefficients for each physical face (a*phi + b*dphi/ds = f),
    // where ds is coordinate-positive direction (+x/+y).
    amrex::Real robin_a_xlo = 1.0;
    amrex::Real robin_b_xlo = 1.0;
    amrex::Real robin_f_scale_xlo = 1.0;
    amrex::Real robin_a_xhi = 1.0;
    amrex::Real robin_b_xhi = 1.0;
    amrex::Real robin_f_scale_xhi = 1.0;
    amrex::Real robin_a_ylo = 1.0;
    amrex::Real robin_b_ylo = 1.0;
    amrex::Real robin_f_scale_ylo = 1.0;
    amrex::Real robin_a_yhi = 1.0;
    amrex::Real robin_b_yhi = 1.0;
    amrex::Real robin_f_scale_yhi = 1.0;
    int periodic_x = 0;
    int periodic_y = 0;
    int rz_mode = 0;
    int eb_fvm_rz_metric_mode = 1;
    int eb_fvm_rz_geom_weighted = 0;

    int verbose = 2;
    int bottom_verbose = 0;
    int max_iter = 200;
    amrex::Real rel_tol = 1.0e-11;
    amrex::Real abs_tol = 0.0;
    int diag_eb_error_buckets = 0;
    int diag_top_error_points = 0;
    int diag_top_error_n = 10;

    amrex::Geometry geom;
    amrex::BoxArray grids;
    amrex::DistributionMapping dmap;
    std::unique_ptr<amrex::EBFArrayBoxFactory> factory;

    amrex::MultiFab phi;
    amrex::MultiFab rhs;
    amrex::MultiFab neumann_bc; // face-based nodal data: [xlo,xhi,ylo,yhi]
    amrex::MultiFab robin_a;    // face-based nodal data: [xlo,xhi,ylo,yhi]
    amrex::MultiFab robin_b;    // face-based nodal data: [xlo,xhi,ylo,yhi]
    amrex::MultiFab robin_f;    // face-based nodal data: [xlo,xhi,ylo,yhi]
    amrex::MultiFab eb_gn_cc;   // cell-centered EB dphi/dn (fluid->covered)
    amrex::MultiFab eb_node_geom; // [V, Axm, Axp, Aym, Ayp, Aeb]
};

#endif
