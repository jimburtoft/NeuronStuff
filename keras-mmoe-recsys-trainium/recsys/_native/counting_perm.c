#include <stdint.h>
#include <string.h>
#include <stdlib.h>
/* stable counting sort of positions by key in [0, nkeys): perm[out] = position. One pass histogram + one scatter. */
void counting_perm(const int32_t *key, int64_t n, int32_t nkeys, int32_t *perm, int32_t *start) {
    memset(start, 0, sizeof(int32_t) * (size_t)(nkeys + 1));
    for (int64_t i = 0; i < n; i++) start[key[i] + 1]++;
    for (int32_t k = 0; k < nkeys; k++) start[k + 1] += start[k];
    for (int64_t i = 0; i < n; i++) perm[start[key[i]]++] = (int32_t)i;
}
