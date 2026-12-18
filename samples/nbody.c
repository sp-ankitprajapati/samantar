/*
 * nbody.c - direct-sum gravitational N-body simulation.
 *
 * Every body pulls on every other body, so one step costs O(N^2).
 * Usage: ./nbody N STEPS
 * Prints the total energy and the centre of mass after the run.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned long long rng_state = 42ULL;

/* xorshift64*: small, deterministic random numbers in [0, 1) */
static double rnd(void)
{
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (double)((rng_state * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 2000;
    int steps = argc > 2 ? atoi(argv[2]) : 10;
    const double dt = 1e-3;
    const double soft2 = 1e-6; /* softening avoids division by zero */

    double *x = malloc(n * sizeof(double)), *y = malloc(n * sizeof(double)), *z = malloc(n * sizeof(double));
    double *vx = malloc(n * sizeof(double)), *vy = malloc(n * sizeof(double)), *vz = malloc(n * sizeof(double));
    double *ax = malloc(n * sizeof(double)), *ay = malloc(n * sizeof(double)), *az = malloc(n * sizeof(double));
    double *m = malloc(n * sizeof(double));
    if (!x || !y || !z || !vx || !vy || !vz || !ax || !ay || !az || !m) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    for (int i = 0; i < n; i++) {
        x[i] = rnd() - 0.5;
        y[i] = rnd() - 0.5;
        z[i] = rnd() - 0.5;
        vx[i] = 0.01 * (rnd() - 0.5);
        vy[i] = 0.01 * (rnd() - 0.5);
        vz[i] = 0.01 * (rnd() - 0.5);
        m[i] = 1.0 / n;
    }

    for (int s = 0; s < steps; s++) {
        /* accelerations */
        for (int i = 0; i < n; i++) {
            double axi = 0.0, ayi = 0.0, azi = 0.0;
            for (int j = 0; j < n; j++) {
                double dx = x[j] - x[i];
                double dy = y[j] - y[i];
                double dz = z[j] - z[i];
                double r2 = dx * dx + dy * dy + dz * dz + soft2;
                double inv = 1.0 / (r2 * sqrt(r2));
                axi += m[j] * dx * inv;
                ayi += m[j] * dy * inv;
                azi += m[j] * dz * inv;
            }
            ax[i] = axi;
            ay[i] = ayi;
            az[i] = azi;
        }
        /* kick and drift */
        for (int i = 0; i < n; i++) {
            vx[i] += ax[i] * dt;
            vy[i] += ay[i] * dt;
            vz[i] += az[i] * dt;
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
            z[i] += vz[i] * dt;
        }
    }

    double kinetic = 0.0, potential = 0.0;
    for (int i = 0; i < n; i++)
        kinetic += 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = x[j] - x[i], dy = y[j] - y[i], dz = z[j] - z[i];
            potential -= m[i] * m[j] / sqrt(dx * dx + dy * dy + dz * dz + soft2);
        }
    }

    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int i = 0; i < n; i++) {
        cx += m[i] * x[i];
        cy += m[i] * y[i];
        cz += m[i] * z[i];
    }

    printf("bodies %d, steps %d\n", n, steps);
    printf("kinetic energy %.10e\n", kinetic);
    printf("potential energy %.10e\n", potential);
    printf("total energy %.10e\n", kinetic + potential);
    printf("centre of mass %.10e %.10e %.10e\n", cx, cy, cz);
    return 0;
}
