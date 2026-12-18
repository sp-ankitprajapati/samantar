/*
 * heat2d.c - explicit finite-difference heat diffusion on a square plate.
 *
 * A hot square in the middle of a cold plate spreads out over time.
 * Usage: ./heat2d N STEPS   (grid is N x N)
 * Prints a few summary numbers of the final temperature field.
 */
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 512;
    int steps = argc > 2 ? atoi(argv[2]) : 200;
    const double alpha = 0.24; /* explicit scheme is stable for alpha <= 0.25 */

    double *u = malloc((size_t)n * n * sizeof(double));
    double *v = malloc((size_t)n * n * sizeof(double));
    if (!u || !v) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double x = (double)i / (n - 1);
            double y = (double)j / (n - 1);
            double t = (x > 0.4 && x < 0.6 && y > 0.4 && y < 0.6) ? 100.0 : 0.0;
            u[i * n + j] = t;
            v[i * n + j] = t;
        }
    }

    for (int s = 0; s < steps; s++) {
#pragma omp parallel for
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                v[i * n + j] = u[i * n + j]
                    + alpha * (u[(i - 1) * n + j] + u[(i + 1) * n + j]
                               + u[i * n + j - 1] + u[i * n + j + 1]
                               - 4.0 * u[i * n + j]);
            }
        }
        double *tmp = u;
        u = v;
        v = tmp;
    }

    double total = 0.0;
    double peak = 0.0;
#pragma omp parallel for reduction(+:total) reduction(max:peak)
    for (int k = 0; k < n * n; k++) {
        total += u[k];
        if (u[k] > peak)
            peak = u[k];
    }

    printf("grid %d x %d, %d steps\n", n, n, steps);
    printf("total heat %.10e\n", total);
    printf("peak temperature %.10e\n", peak);
    printf("centre temperature %.10e\n", u[(n / 2) * n + n / 2]);

    free(u);
    free(v);
    return 0;
}

