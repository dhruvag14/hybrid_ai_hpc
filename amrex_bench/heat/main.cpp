// AMReX baseline for the fidelity paper (D-077): the same explicit FTCS heat
// kernel as slhlb_sim (5-point stencil, T' = T + r (T_W + T_E + T_S + T_N - 4T)),
// written the idiomatic AMReX way (MultiFab, ParallelFor, FillBoundary), on a
// uniform grid of n_cell^2 cells split into max_grid_size^2 boxes. Built twice
// with GNU make: PRECISION=DOUBLE and PRECISION=FLOAT (AMReX's only way to use
// single precision: the whole program, fixed at compile time).
//
// Inputs (ParmParse, e.g. on the command line): n_cell, max_grid_size, nsteps,
// r (diffusion number, <= 1/4), warmup (untimed steps).
// Output: METRIC_* lines in the format of slhlb_sim, so the campaign script
// reads both with the same parser.
#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <utility>

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        using amrex::Real;
        int n_cell = 3072, max_grid_size = 128, nsteps = 600, warmup = 10;
        Real r = 0.2;
        {
            amrex::ParmParse pp;
            pp.query("n_cell", n_cell);
            pp.query("max_grid_size", max_grid_size);
            pp.query("nsteps", nsteps);
            pp.query("warmup", warmup);
            pp.query("r", r);
        }

        amrex::Box domain(amrex::IntVect(0), amrex::IntVect(n_cell - 1));
        amrex::BoxArray ba(domain);
        ba.maxSize(max_grid_size);
        amrex::DistributionMapping dm(ba);   // AMReX default: space-filling curve
        amrex::Geometry geom(domain,
                             amrex::RealBox({AMREX_D_DECL(Real(0), Real(0), Real(0))},
                                            {AMREX_D_DECL(Real(1), Real(1), Real(1))}),
                             amrex::CoordSys::cartesian, {AMREX_D_DECL(1, 1, 1)});
        auto const prob_lo = geom.ProbLoArray();
        auto const dx = geom.CellSizeArray();

        amrex::MultiFab t_old(ba, dm, 1, 1), t_new(ba, dm, 1, 1);
        // Gaussian bump of amplitude 800 on 300, like slhlb_sim's heat init
        auto const& ini = t_new.arrays();
        amrex::ParallelFor(t_new, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
        {
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0] - Real(0.5);
            Real y = prob_lo[1] + (j + Real(0.5)) * dx[1] - Real(0.5);
            ini[b](i, j, k) = Real(300) + Real(800) * std::exp(-(x * x + y * y) / Real(0.01));
        });

        auto step = [&] () {
            std::swap(t_old, t_new);
            t_old.FillBoundary(geom.periodicity());
            auto const& po = t_old.const_arrays();
            auto const& pn = t_new.arrays();
            amrex::ParallelFor(t_new, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
            {
                auto const& a = po[b];
                pn[b](i, j, k) = a(i, j, k) + r * (a(i - 1, j, k) + a(i + 1, j, k)
                                                 + a(i, j - 1, k) + a(i, j + 1, k) - Real(4) * a(i, j, k));
            });
        };

        for (int s = 0; s < warmup; ++s) step();
        amrex::ParallelDescriptor::Barrier();
        double t0 = amrex::ParallelDescriptor::second();
        for (int s = 0; s < nsteps; ++s) step();
        amrex::ParallelDescriptor::Barrier();
        double wall = amrex::ParallelDescriptor::second() - t0;

        Real tmax = t_new.max(0), tsum = t_new.sum(0);
        amrex::Print() << "METRIC_WALL_TIME: " << wall << "\n"
                       << "METRIC_CELL_UPDATES: " << (long long)n_cell * n_cell * nsteps << "\n"
                       << "METRIC_THROUGHPUT: " << (double)n_cell * n_cell * nsteps / wall << " cells/sec\n"
                       << "METRIC_PRECISION: " << (sizeof(Real) == 8 ? "fp64" : "fp32") << "\n"
                       << "METRIC_RANKS: " << amrex::ParallelDescriptor::NProcs() << "\n"
                       << "METRIC_BOXES: " << ba.size() << "\n"
                       << "METRIC_FIELD_MAX: " << tmax << "\n"
                       << "METRIC_FIELD_SUM: " << tsum << "\n";
    }
    amrex::Finalize();
    return 0;
}
