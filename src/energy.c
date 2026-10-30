/**
 * energy.c — RAPL energy meter and real carbon-intensity trace.
 */
#define _POSIX_C_SOURCE 200809L
#include "energy.h"

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double read_uj_file(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1.0;
    unsigned long long v = 0;
    int ok = (fscanf(fp, "%llu", &v) == 1);
    fclose(fp);
    return ok ? (double)v / 1.0e6 : -1.0;
}

static int read_name(const char *dir, char *name, size_t len) {
    char p[256];
    snprintf(p, sizeof(p), "%s/name", dir);
    FILE *fp = fopen(p, "r");
    if (!fp) return -1;
    int ok = (fgets(name, (int)len, fp) != NULL);
    fclose(fp);
    if (!ok) return -1;
    name[strcspn(name, "\n")] = 0;
    return 0;
}

static void add_domain(EnergyMeter *m, const char *dir) {
    if (m->count >= RAPL_MAX_DOMAINS) return;
    char name[64], p[256];
    if (read_name(dir, name, sizeof(name)) != 0) return;
    int kind;
    if (strncmp(name, "package", 7) == 0) kind = 0;
    else if (strcmp(name, "dram") == 0) kind = 1;
    else if (strcmp(name, "psys") == 0) kind = 2;
    else return;                                   /* core/uncore are inside package */
    snprintf(p, sizeof(p), "%s/energy_uj", dir);
    double now = read_uj_file(p);
    if (now < 0.0) return;                         /* not readable (permissions) */
    int k = m->count++;
    snprintf(m->path[k], sizeof(m->path[k]), "%s", p);
    m->kind[k] = kind;
    m->last_j[k] = now;
    snprintf(p, sizeof(p), "%s/max_energy_range_uj", dir);
    m->range_j[k] = read_uj_file(p);
}

int energy_init(EnergyMeter *m) {
    memset(m, 0, sizeof(*m));
    char dir[160];
    for (int a = 0; a < 8; a++) {
        snprintf(dir, sizeof(dir), "/sys/class/powercap/intel-rapl:%d", a);
        add_domain(m, dir);
        for (int s = 0; s < 8; s++) {              /* sub-domains: dram lives here */
            snprintf(dir, sizeof(dir), "/sys/class/powercap/intel-rapl:%d:%d", a, s);
            add_domain(m, dir);
        }
    }
    return m->count;
}

int energy_has_psys(const EnergyMeter *m) {
    for (int k = 0; k < m->count; k++) if (m->kind[k] == 2) return 1;
    return 0;
}

double energy_sample(EnergyMeter *m) {
    double span[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < m->count; k++) {
        double now = read_uj_file(m->path[k]);
        if (now < 0.0) continue;
        double d = now - m->last_j[k];
        if (d < 0.0 && m->range_j[k] > 0.0) d += m->range_j[k];   /* counter wrap */
        if (d < 0.0) d = 0.0;
        m->last_j[k] = now;
        span[m->kind[k]] += d;
        m->acc_j[m->kind[k]] += d;
    }
    return energy_has_psys(m) ? span[2] : span[0] + span[1];
}

void energy_reset(EnergyMeter *m) {
    energy_sample(m);                              /* move the baseline to "now" */
    m->acc_j[0] = m->acc_j[1] = m->acc_j[2] = 0.0;
}

/* ------------------------------------------------------------- carbon */
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int carbon_load(CarbonTrace *t, const char *path, int rank) {
    memset(t, 0, sizeof(*t));
    int n = 0;
    double *buf = NULL;
    if (rank == 0) {
        FILE *fp = fopen(path, "r");
        if (fp) {
            int cap = 1024;
            buf = malloc((size_t)cap * sizeof(double));
            char line[256];
            while (fgets(line, sizeof(line), fp)) {
                if (line[0] == '#' || line[0] == '\n') continue;
                char *comma = strchr(line, ',');
                if (!comma) continue;
                char *end = NULL;
                double v = strtod(comma + 1, &end);
                if (end == comma + 1) continue;    /* header line */
                if (n == cap) { cap *= 2; buf = realloc(buf, (size_t)cap * sizeof(double)); }
                buf[n++] = v;
            }
            fclose(fp);
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n <= 0) { free(buf); return -1; }
    if (rank != 0) buf = malloc((size_t)n * sizeof(double));
    MPI_Bcast(buf, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    t->n = n; t->ci = buf;
    double *s = malloc((size_t)n * sizeof(double));
    memcpy(s, buf, (size_t)n * sizeof(double));
    qsort(s, (size_t)n, sizeof(double), cmp_double);
    t->p25 = s[n / 4]; t->p50 = s[n / 2]; t->p75 = s[(3 * n) / 4];
    free(s);
    return 0;
}

double carbon_at(const CarbonTrace *t, int index) {
    if (t->n <= 0) return 0.0;
    int k = index % t->n;
    if (k < 0) k += t->n;
    return t->ci[k];
}

void carbon_free(CarbonTrace *t) { free(t->ci); t->ci = NULL; t->n = 0; }
