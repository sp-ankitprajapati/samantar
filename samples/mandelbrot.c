/*
 * mandelbrot.c - escape-time Mandelbrot set.
 *
 * Points inside the set take the full MAX_ITER iterations while points
 * outside escape quickly, so rows near the middle are much slower than
 * rows near the edges. That uneven work matters when it runs in parallel.
 * Usage: ./mandelbrot WIDTH HEIGHT MAX_ITER
 */
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    int w = argc > 1 ? atoi(argv[1]) : 1200;
    int h = argc > 2 ? atoi(argv[2]) : 800;
    int max_iter = argc > 3 ? atoi(argv[3]) : 2000;

    int *iters = malloc((size_t)w * h * sizeof(int));
    if (!iters) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    for (int py = 0; py < h; py++) {
        double cy = -1.25 + 2.5 * py / h;
        for (int px = 0; px < w; px++) {
            double cx = -2.25 + 3.0 * px / w;
            double zx = 0.0, zy = 0.0;
            int it = 0;
            while (zx * zx + zy * zy <= 4.0 && it < max_iter) {
                double t = zx * zx - zy * zy + cx;
                zy = 2.0 * zx * zy + cy;
                zx = t;
                it++;
            }
            iters[py * w + px] = it;
        }
    }

    long long total = 0, inside = 0, checksum = 0;
    for (int k = 0; k < w * h; k++) {
        total += iters[k];
        if (iters[k] == max_iter)
            inside++;
        checksum = (checksum * 31 + iters[k]) % 1000000007LL;
    }

    printf("image %d x %d, max %d iterations\n", w, h, max_iter);
    printf("total iterations %lld\n", total);
    printf("points inside the set %lld\n", inside);
    printf("checksum %lld\n", checksum);

    free(iters);
    return 0;
}
