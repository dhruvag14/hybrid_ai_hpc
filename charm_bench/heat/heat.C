// Charm++ baseline for the fidelity paper (D-082).
//
// The same uniform FTCS heat problem as slhlb_sim --max-level 0 and the AMReX
// baseline (amrex_bench/heat): T' = T + r (T_W + T_E + T_S + T_N - 4T) on
// n_cell^2 cells, periodic, Gaussian bump of 800 on 300, split into
// bc^2-cell blocks. Here each block is a migratable chare; Charm++'s own load
// balancers (+balancer GreedyLB, RefineLB, ...) move blocks between PEs from
// measured object loads at AtSync points every lbperiod steps.
//
// Arguments: n_cell bc nsteps [warmup=10] [lbperiod=50] [r=0.2]
// Runtime: +balancer <Strategy> (none given: no load balancing).
// Output: METRIC_* lines in the format of slhlb_sim and the AMReX baseline,
// plus METRIC_PLACEMENT_COUNTS (blocks per PE at the end) and
// METRIC_ECORE_BLOCKS (blocks on E-core PEs, from /sys/devices/cpu_atom/cpus).
#include <sched.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef HEAT_FP32
typedef float real_t;
#else
typedef double real_t;
#endif

#include "heat.decl.h"

/* readonly */ CProxy_Main mainProxy;
/* readonly */ CProxy_Block blockProxy;
/* readonly */ int nb, bc, nsteps, warmup, lbperiod;
/* readonly */ double rcoef;

enum { W = 0, E = 1, S = 2, N = 3 };

// Is the CPU this PE runs on an E-core? Intel hybrid kernels list the E-cores
// in /sys/devices/cpu_atom/cpus ("16-23" style ranges); absent file: no.
static bool on_ecore()
{
    std::ifstream f("/sys/devices/cpu_atom/cpus");
    std::string s;
    if (!(f >> s)) return false;
    int cpu = sched_getcpu();
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        int a, b;
        if (sscanf(t.c_str(), "%d-%d", &a, &b) == 2) { if (cpu >= a && cpu <= b) return true; }
        else if (sscanf(t.c_str(), "%d", &a) == 1 && cpu == a) return true;
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return false;
}

class Main : public CBase_Main {
    double t0 = 0, wall = 0, fsum = 0, fmax = 0;
    int pending = 3;
    long long ncell;
public:
    Main(CkArgMsg* m)
    {
        if (m->argc < 4) CkAbort("usage: heat n_cell bc nsteps [warmup] [lbperiod] [r]");
        ncell = atoll(m->argv[1]);
        bc = atoi(m->argv[2]);
        nsteps = atoi(m->argv[3]);
        warmup = m->argc > 4 ? atoi(m->argv[4]) : 10;
        lbperiod = m->argc > 5 ? atoi(m->argv[5]) : 50;
        rcoef = m->argc > 6 ? atof(m->argv[6]) : 0.2;
        if (ncell % bc) CkAbort("n_cell must be a multiple of bc");
        nb = (int)(ncell / bc);
        delete m;
        mainProxy = thisProxy;
        blockProxy = CProxy_Block::ckNew(nb, nb);   // default map: blocked over PEs
        blockProxy.run(0);
    }
    void warmed()
    {
        t0 = CkWallTimer();
        blockProxy.run(1);
    }
    void doneSum(double s) { if (wall == 0) wall = CkWallTimer() - t0; fsum = s; maybeReport(); }
    void doneMax(double m) { if (wall == 0) wall = CkWallTimer() - t0; fmax = m; maybeReport(); }
    void maybeReport()
    {
        if (--pending == 1) blockProxy.report();
    }
    void placed(int n, int* c)
    {
        int npe = CkNumPes(), maxb = 0, minb = 1 << 30, ecb = 0, ecpe = 0;
        std::string s;
        for (int i = 0; i < npe; i++) {
            maxb = std::max(maxb, c[i]); minb = std::min(minb, c[i]);
            s += (i ? "," : "") + std::to_string(c[i]);
            if (c[npe + i]) { ecb += c[i]; ecpe++; }
        }
        double cu = (double)ncell * ncell * nsteps;
        CkPrintf("METRIC_WALL_TIME: %.6f\n", wall);
        CkPrintf("METRIC_CELL_UPDATES: %.0f\n", cu);
        CkPrintf("METRIC_THROUGHPUT: %.6e cells/sec\n", cu / wall);
        CkPrintf("METRIC_PRECISION: %s\n", sizeof(real_t) == 8 ? "fp64" : "fp32");
        CkPrintf("METRIC_RANKS: %d\n", npe);
        CkPrintf("METRIC_BOXES: %d\n", nb * nb);
        CkPrintf("METRIC_FIELD_MAX: %.10g\n", fmax);
        CkPrintf("METRIC_FIELD_SUM: %.10g\n", fsum);
        CkPrintf("METRIC_LB_PERIOD: %d\n", lbperiod);
        CkPrintf("METRIC_PLACEMENT_COUNTS: %s\n", s.c_str());
        CkPrintf("METRIC_PLACEMENT_MINMAX: %d %d\n", minb, maxb);
        CkPrintf("METRIC_ECORE_BLOCKS: %d of %d on %d E-core PEs\n", ecb, nb * nb, ecpe);
        CkExit();
    }
};

class Block : public CBase_Block {
    Block_SDAG_CODE
    int iter = 0, got = 0, stepno = 0, nit = 0, ph = 0;
    int ld;                       // leading dimension, bc + 2
    std::vector<real_t> a, b;     // current and next field with ghost ring

    real_t& at(std::vector<real_t>& v, int i, int j) { return v[(size_t)j * ld + i]; }

public:
    Block()
    {
        usesAtSync = true;
        ld = bc + 2;
        a.assign((size_t)ld * ld, 0);
        b.assign((size_t)ld * ld, 0);
        double h = 1.0 / ((double)nb * bc);
        for (int j = 1; j <= bc; j++)
            for (int i = 1; i <= bc; i++) {
                double x = ((double)thisIndex.x * bc + (i - 1) + 0.5) * h - 0.5;
                double y = ((double)thisIndex.y * bc + (j - 1) + 0.5) * h - 0.5;
                at(a, i, j) = (real_t)(300.0 + 800.0 * std::exp(-(x * x + y * y) / 0.01));
            }
    }
    Block(CkMigrateMessage*) {}

    void pup(PUP::er& p)
    {
        p | iter; p | got; p | stepno; p | nit; p | ph; p | ld;
        p | a; p | b;
        __sdag_pup(p);
    }

    void setPhase(int phase) { ph = phase; nit = phase == 0 ? warmup : nsteps; }

    // load balance after every lbperiod timed steps, except after the last one
    bool lbNow() const
    {
        return ph == 1 && lbperiod > 0 && (iter + 1) % lbperiod == 0 && iter + 1 < nsteps;
    }

    void sendGhosts()
    {
        int x = thisIndex.x, y = thisIndex.y;
        int xm = (x + nb - 1) % nb, xp = (x + 1) % nb, ym = (y + nb - 1) % nb, yp = (y + 1) % nb;
        std::vector<real_t> g(bc);
        for (int j = 1; j <= bc; j++) g[j - 1] = at(a, 1, j);     // my west column -> west neighbour's east ghost
        thisProxy(xm, y).ghost(stepno, E, bc, g.data());
        for (int j = 1; j <= bc; j++) g[j - 1] = at(a, bc, j);    // east column -> east neighbour's west ghost
        thisProxy(xp, y).ghost(stepno, W, bc, g.data());
        thisProxy(x, ym).ghost(stepno, N, bc, &at(a, 1, 1));      // south row -> south neighbour's north ghost
        thisProxy(x, yp).ghost(stepno, S, bc, &at(a, 1, bc));     // north row -> north neighbour's south ghost
    }

    void putGhost(int dir, int n, real_t* g)
    {
        switch (dir) {
            case W: for (int j = 1; j <= n; j++) at(a, 0, j) = g[j - 1]; break;
            case E: for (int j = 1; j <= n; j++) at(a, bc + 1, j) = g[j - 1]; break;
            case S: memcpy(&at(a, 1, 0), g, n * sizeof(real_t)); break;
            case N: memcpy(&at(a, 1, bc + 1), g, n * sizeof(real_t)); break;
        }
    }

    void compute()
    {
        const real_t r = (real_t)rcoef, four = 4;
        for (int j = 1; j <= bc; j++) {
            const real_t* up = &a[(size_t)(j + 1) * ld];
            const real_t* mid = &a[(size_t)j * ld];
            const real_t* dn = &a[(size_t)(j - 1) * ld];
            real_t* out = &b[(size_t)j * ld];
            for (int i = 1; i <= bc; i++)
                out[i] = mid[i] + r * (mid[i - 1] + mid[i + 1] + dn[i] + up[i] - four * mid[i]);
        }
        a.swap(b);
    }

    void ResumeFromSync() { thisProxy(thisIndex.x, thisIndex.y).resumeLB(); }

    void finish(int phase)
    {
        if (phase == 0) {
            contribute(CkCallback(CkReductionTarget(Main, warmed), mainProxy));
            return;
        }
        double s = 0, m = -1e300;
        for (int j = 1; j <= bc; j++)
            for (int i = 1; i <= bc; i++) { s += at(a, i, j); m = std::max(m, (double)at(a, i, j)); }
        contribute(sizeof(double), &s, CkReduction::sum_double, CkCallback(CkReductionTarget(Main, doneSum), mainProxy));
        contribute(sizeof(double), &m, CkReduction::max_double, CkCallback(CkReductionTarget(Main, doneMax), mainProxy));
    }

    void report()
    {
        int npe = CkNumPes();
        std::vector<int> c(2 * npe, 0);
        c[CkMyPe()] = 1;
        c[npe + CkMyPe()] = on_ecore() ? 1 : 0;   // summed below; nonzero = E-core PE
        contribute(c, CkReduction::sum_int, CkCallback(CkReductionTarget(Main, placed), mainProxy));
    }
};

#include "heat.def.h"
