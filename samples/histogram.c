/*
 * histogram.c - histogram of N exponentially distributed samples.
 *
 * Samples come from a counter-based generator (splitmix64 of the index),
 * so sample i is the same no matter which thread computes it.
 * Usage: ./histogram N BINS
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
    const double range = 8.0; /* values above this land in the last bin */

    long long *hist = calloc(bins, sizeof(long long));
    if (!hist) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    for (long long i = 0; i < n; i++) {
        double u = (double)(splitmix64((unsigned long long)i) >> 11) / 9007199254740992.0;
        double value = -log(1.0 - u); /* exponential with mean 1 */
        int b = (int)(value / range * bins);
        if (b >= bins)
            b = bins - 1;
        hist[b]++;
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
