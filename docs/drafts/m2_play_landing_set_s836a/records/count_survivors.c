/* The rule of the four java_lcg kernels of prng_registry.py (constant, reverse, hybrid, hybrid reverse), on the
   processor. A draw matches when output % 1000 == residue % 1000; the kernels' % 8 and % 125 follow from it.
   out(p) is output number p (from 1) after the start state, so "advance t, then draw" at position p is out(p+t+1).
   usage: count_survivors SEEDS THREADS r0 .. r11 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define K 12
#define CAP 9000
static const int MISS[5] = {3, 10, 5, 7, 20}, TOL[5] = {5, 20, 5, 10, 50};   /* hybrid_strategy.py order */
static const float TH = 0.30f;
static unsigned F[K], R[K]; static long N; static int T;
typedef struct { unsigned long long st; int n; unsigned short v[CAP]; } S;
static inline unsigned out(S *s, int p) {
    while (s->n < p) { s->st = (25214903917ULL * s->st + 11) & 0xFFFFFFFFFFFFULL;
        if (s->n + 1 >= CAP) abort();
        s->v[++s->n] = (unsigned)(s->st >> 16) % 1000; }
    return s->v[p];
}
static int constant(S *s, const unsigned *r) {
    for (int k = 0; k <= 16; k++) { int m = 0;
        for (int i = 0; i < K; i++) m += out(s, k + 1 + i * (k + 1)) == r[i];
        if ((float)m / (float)K >= TH) return 1; }
    return 0;
}
static int hybrid(S *s, const unsigned *r) {
    for (int g = 0; g < 5; g++) { int p = 0, m = 0, c = 0, e = 5;
        for (int i = 0; i < K; i++) { int lo = e > TOL[g] ? e - TOL[g] : 0, hi = e + TOL[g], f = 0;
            for (int t = lo; t <= hi; t++) if (out(s, p + t + 1) == r[i]) { m++; c = 0; e = t; p += t + 1; f = 1; break; }
            if (!f) { p += hi;             /* the kernel leaves the state after the last try's burn */
                if (++c >= MISS[g]) break; } }
        if ((float)m / K >= TH) return 1; }
    return 0;
}
static int hybrid_reverse(S *s, const unsigned *r) {
    for (int g = 0; g < 5; g++) { int p = 0, m = 0, c = 0, bad = 0;
        for (int i = 0; i < K && !bad; i++) { int f = 0;
            for (int t = 0; t <= TOL[g] && !f; t++) if (out(s, p + t + 1) == r[i]) { f = 1; m++; c = 0; p += t + 1; }
            if (!f && ++c > MISS[g]) bad = 1; }
        if (!bad && (float)m / (float)K >= TH) return 1; }
    return 0;
}
static long tot[64][5];
static void *work(void *a) { int id = (int)(long)a; S *s = malloc(sizeof *s);
    for (long x = id; x < N; x += T) { s->st = x; s->n = 0;
        int c = constant(s, F) && constant(s, R), hf = hybrid(s, F), h = hf && hybrid_reverse(s, R);
        tot[id][0] += c; tot[id][1] += hf; tot[id][2] += h; tot[id][3] += c || h; tot[id][4] += c && h; }
    free(s); return 0; }
int main(int n, char **v) { N = atol(v[1]); T = atoi(v[2]); (void)n; pthread_t t[64]; long z[5] = {0};
    for (int i = 0; i < K; i++) { F[i] = atoi(v[3 + i]) % 1000; R[K - 1 - i] = F[i]; }
    for (long i = 0; i < T; i++) pthread_create(&t[i], 0, work, (void *)i);
    for (int i = 0; i < T; i++) { pthread_join(t[i], 0); for (int j = 0; j < 5; j++) z[j] += tot[i][j]; }
    printf("seeds %ld: constant both ways %ld; variable forward %ld, both ways %ld; both modes %ld; "
           "SURVIVORS (either mode) %ld\n", N, z[0], z[1], z[2], z[4], z[3]); }
