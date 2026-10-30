#ifndef ENERGY_H
#define ENERGY_H

/*
 * Measured energy (Intel RAPL via /sys/class/powercap) and real grid carbon
 * intensity (recorded trace replayed one trace interval per simulation step).
 *
 * RAPL domains discovered at start-up on each node:
 *   package-N : CPU package(s)                    -> pkg_j
 *   dram      : memory (if the platform exposes it) -> dram_j
 *   psys      : whole SoC platform (if exposed)     -> psys_j
 * Carbon uses psys when present (widest coverage), else package + dram.
 * NIC, switch, disk and PSU losses are NOT covered by RAPL.
 */

#define RAPL_MAX_DOMAINS 16

typedef struct {
    int    count;
    char   path[RAPL_MAX_DOMAINS][256];
    int    kind[RAPL_MAX_DOMAINS];          /* 0 package, 1 dram, 2 psys */
    double range_j[RAPL_MAX_DOMAINS];
    double last_j[RAPL_MAX_DOMAINS];
    double acc_j[3];                        /* accumulated per kind      */
} EnergyMeter;

/* Discover readable RAPL domains; returns the number found (0: none). */
int    energy_init(EnergyMeter *m);
/* Read all domains and accumulate deltas since the previous call; returns
   the energy of the carbon basis (psys, else package+dram) over that span. */
double energy_sample(EnergyMeter *m);
void   energy_reset(EnergyMeter *m);
int    energy_has_psys(const EnergyMeter *m);

typedef struct {
    int     n;
    double *ci;            /* gCO2/kWh per trace interval */
    double  p25, p50, p75; /* quartiles: governor thresholds */
} CarbonTrace;

/* Rank 0 reads the CSV (lines "timestamp,value", '#' comments, one header),
   then the trace is broadcast. Returns 0 on success. */
int    carbon_load(CarbonTrace *t, const char *path, int rank);
double carbon_at(const CarbonTrace *t, int index);
void   carbon_free(CarbonTrace *t);

#endif
