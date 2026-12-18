/*
 * histogram_naive_omp.c - a first attempt at parallelising histogram.c.
 *
 * This is the kind of change people often make first: put
 * "#pragma omp parallel for" on the loop and hope. It compiles and runs,
 * but every thread updates the shared hist[] array at the same time.
 * Use it with "Check my OpenMP code" to see what the verifier reports.
 * Usage: ./histogram_naive_omp N BINS
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned long long splitmix64(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv)
{
    long long n = argc > 1 ? atoll(argv[1]) : 50000000LL;
    int bins = argc > 2 ? atoi(argv[2]) : 64;
    const double range = 8.0;

    long long *hist = calloc(bins, sizeof(long long));
    if (!hist) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

#pragma omp parallel for
    for (long long i = 0; i < n; i++) {
        double u = (double)(splitmix64((unsigned long long)i) >> 11) / 9007199254740992.0;
        double value = -log(1.0 - u);
        int b = (int)(value / range * bins);
        if (b >= bins)
            b = bins - 1;
        hist[b]++; /* data race: threads update the same counters */
    }

    long long total = 0, biggest = 0;
    int biggest_bin = 0, used = 0;
    for (int b = 0; b < bins; b++) {
        total += hist[b];
        if (hist[b] > 0)
            used++;
        if (hist[b] > biggest) {
            biggest = hist[b];
            biggest_bin = b;
        }
    }

    printf("samples %lld, bins %d\n", n, bins);
    printf("counted %lld\n", total);
    printf("bins used %d\n", used);
    printf("largest bin %d with %lld samples\n", biggest_bin, biggest);
    printf("first bins %lld %lld %lld %lld\n", hist[0], hist[1], hist[2], hist[3]);

    free(hist);
    return 0;
}
