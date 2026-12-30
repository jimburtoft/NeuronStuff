#include <stdint.h>
#include <string.h>
/* Host prep for --emb nki --dedup host2 --own-acc --segsum scan, one global batch, single pass where possible.
   Inputs: fid[n] (fused ids, already clipped, int32), V (table rows), DP shards, UP slots (UP % DP == 0),
           last[V], slotmap[V] persistent int32 scratch (contents irrelevant), pad_base (first pad row id).
   Outputs: inv[n] (owner-grouped slot per position), uq[UP] (slot -> table row; pads = pad_base + slot),
            returns U (distinct ids); *overflow_rows gets the number of ids dropped (group overflow). */
int64_t prep_fast(const int32_t *fid, int64_t n, int32_t DP, int32_t UP, int32_t *last, int32_t *slotmap,
                  int32_t pad_base, int32_t *inv, int32_t *uq, int64_t *overflow_rows) {
    int32_t us = UP / DP;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int64_t i = 0; i < n; i++) {                                          /* last writer wins */
        if (i + 16 < n) __builtin_prefetch(&last[fid[i + 16]], 1, 0);
        last[fid[i]] = (int32_t)i;
    }
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0, ov = 0;
    for (int64_t i = 0; i < n; i++) {                                         /* first-seen order of reps */
        if (i + 16 < n) { __builtin_prefetch(&last[fid[i + 16]], 0, 0); __builtin_prefetch(&slotmap[fid[i + 16]], 1, 0); }
        int32_t id = fid[i];
        if (last[id] == (int32_t)i) {
            int32_t c = id % DP;
            int32_t k = cnt[c]++;
            int32_t s;
            if (k < us) { s = c * us + k; uq[s] = id; }
            else { s = c * us + us - 1; uq[s] = pad_base + s; ov++; }          /* overflow -> group pad slot */
            slotmap[id] = s;
            U++;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        if (i + 16 < n) __builtin_prefetch(&slotmap[fid[i + 16]], 0, 0);
        inv[i] = slotmap[fid[i]];
    }
    *overflow_rows = ov;
    return U;
}

/* Stable counting sort of positions by key in [0, nkeys): perm[out] = position. */
void counting_perm(const int32_t *key, int64_t n, int32_t nkeys, int32_t *perm, int32_t *start) {
    memset(start, 0, sizeof(int32_t) * (size_t)(nkeys + 1));
    for (int64_t i = 0; i < n; i++) start[key[i] + 1]++;
    for (int32_t k = 0; k < nkeys; k++) start[k + 1] += start[k];
    for (int64_t i = 0; i < n; i++) perm[start[key[i]]++] = (int32_t)i;
}

/* Full per-shard scan plan: perm (stable by slot), cont (1 = same slot as previous sorted position), ends
   (last sorted index of each slot, n if empty). start[] scratch of nkeys+1. */
void scan_plan(const int32_t *key, int64_t n, int32_t nkeys, int32_t *perm, float *cont, int32_t *ends,
               int32_t *start) {
    counting_perm(key, n, nkeys, perm, start);
    /* after counting_perm, start[k] = end (exclusive) of key k's run */
    int32_t prev_end = 0;
    for (int32_t k = 0; k < nkeys; k++) {
        int32_t e = start[k];
        ends[k] = (e > prev_end) ? e - 1 : (int32_t)n;
        prev_end = e;
    }
    for (int64_t j = 0; j < n; j++) cont[j] = 1.0f;
    prev_end = 0;
    for (int32_t k = 0; k < nkeys; k++) {
        int32_t e = start[k];
        if (e > prev_end) cont[prev_end] = 0.0f;
        prev_end = e;
    }
}

/* Whole production prep in one call: fuse (per-field offset + clip) + pad weights + dedup/own-acc + inverse +
   per-shard scan plans.  cat[n] int32 raw ids in field-major-per-row order (row-major [B, FT]); lo/hi[FT] per-slot
   fused range (lo = field offset, hi = offset + vocab - 1); pad_id < 0 disables pad weights.
   Outputs: fid[n], w[n] (float), inv[n], uq[UP], perm[DP*nl], cont[DP*nl], ends[DP*UP]. start scratch [UP+1]. */
int64_t prep_all(const int32_t *cat, int64_t B, int32_t FT, const int32_t *lo, const int32_t *hi, int32_t pad_id,
                 int32_t DP, int32_t UP, int32_t *last, int32_t *slotmap, int32_t pad_base,
                 int32_t *fid, float *w, int32_t *inv, int32_t *uq, int32_t *perm, float *cont, int32_t *ends,
                 int32_t *start, int64_t *overflow_rows) {
    int64_t n = B * (int64_t)FT;
    for (int64_t b = 0; b < B; b++) {
        const int32_t *c = cat + b * FT;
        int32_t *f = fid + b * FT;
        float *ww = w + b * FT;
        for (int32_t s = 0; s < FT; s++) {
            int64_t v = (int64_t)c[s] + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            f[s] = (int32_t)v;
            ww[s] = (pad_id >= 0 && c[s] == pad_id) ? 0.0f : 1.0f;
        }
    }
    int64_t U = prep_fast(fid, n, DP, UP, last, slotmap, pad_base, inv, uq, overflow_rows);
    int64_t nl = n / DP;
    for (int32_t s = 0; s < DP; s++)
        scan_plan(inv + s * nl, nl, UP, perm + s * nl, cont + s * nl, ends + (int64_t)s * UP, start);
    return U;
}

/* prep_all2: as prep_all, but (a) gathers the batch rows itself from the full arrays (cat_all [N_all, FTA] raw ids,
   only the FT columns in cols[] are used; dense_all [N_all, ND]; label_all [N_all, NT]) by row index ix[B], and
   (b) dedups in ONE pass with an epoch stamp (stamp[id] != epoch -> new id: assign the owner-group slot).
   Slot order inside an owner group is first-seen order (any order is valid; it only renames slots).
   stamp[V] persistent int32 (start zeroed), epoch must increase by 1 per call (per thread). */
int64_t prep_all2(const int32_t *cat_all, int32_t FTA, const int32_t *cols, const float *dense_all, int32_t ND,
                  const float *label_all, int32_t NT, const int64_t *ix, int64_t B, int32_t FT,
                  const int32_t *lo, const int32_t *hi, int32_t pad_id, int32_t DP, int32_t UP,
                  int32_t *stamp, int32_t epoch, int32_t *slotmap, int32_t pad_base,
                  int32_t *fid, float *w, float *dense, float *label, int32_t *inv, int32_t *uq,
                  int32_t *perm, float *cont, int32_t *ends, int32_t *start, int64_t *overflow_rows) {
    int64_t n = B * (int64_t)FT;
    int32_t us = UP / DP;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0, ov = 0;
    const int PD = 6;                                     /* rows of look-ahead for the random stamp/slot reads */
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) __builtin_prefetch(cat_all + ix[b + 2 * PD] * FTA, 0, 0);
        if (b + PD < B) {
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                if (hi[s] - lo[s] < 4096) continue;           /* small fields stay cache-resident */
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        memcpy(dense + b * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
        memcpy(label + b * NT, label_all + ix[b] * NT, sizeof(float) * NT);
        int32_t *f = fid + b * FT;
        float *ww = w + b * FT;
        int32_t *iv = inv + b * FT;
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            f[s] = id;
            ww[s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % DP;
                int32_t k = cnt[cg]++;
                int32_t sl;
                if (k < us) { sl = cg * us + k; uq[sl] = id; }
                else { sl = cg * us + us - 1; uq[sl] = pad_base + sl; ov++; }
                slotmap[id] = sl;
                U++;
            }
            iv[s] = slotmap[id];
        }
    }
    *overflow_rows = ov;
    int64_t nl = n / DP;
    for (int32_t s = 0; s < DP; s++)
        scan_plan(inv + s * nl, nl, UP, perm + s * nl, cont + s * nl, ends + (int64_t)s * UP, start);
    return U;
}

/* small-field side outputs for --small-dense: sid[b, k] = clip(raw, 0, svoc[k]-1) + soff[k], sw = pad weight. */
void small_ids(const int32_t *cat_all, int32_t FTA, const int64_t *ix, int64_t B, const int32_t *scols, int32_t NS,
               const int32_t *soff, const int32_t *svoc, int32_t pad_id, int32_t *sid, float *sw) {
    for (int64_t b = 0; b < B; b++) {
        const int32_t *c = cat_all + ix[b] * FTA;
        for (int32_t k = 0; k < NS; k++) {
            int32_t raw = c[scols[k]];
            int32_t v = raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw);
            sid[b * NS + k] = v + soff[k];
            sw[b * NS + k] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
        }
    }
}

/* --small-dense NKI path: slocT[DP][NS][BL] as fp16 bit patterns (tab[v + 1] = fp16 bits of v, v in [-1, vmax]);
   v = local id (clip to vocab) or -1 for a pad slot. */
void small_ids_T(const int32_t *cat_all, int32_t FTA, const int64_t *ix, int64_t B, const int32_t *scols, int32_t NS,
                 const int32_t *svoc, int32_t pad_id, int32_t DP, const uint16_t *tab, uint16_t *out) {
    /* blocked: 256 samples into a local [NS][256] buffer, then NS contiguous 512-byte row writes */
    enum { BK = 64 };
    uint16_t buf[64][BK];
    int64_t BL = B / DP;
    for (int64_t b0 = 0; b0 < B; b0 += BK) {
        int64_t nb = (B - b0 < BK) ? B - b0 : BK;
        for (int64_t j = 0; j < nb; j++) {
            int64_t b = b0 + j;
            if (j + 8 < nb) __builtin_prefetch(cat_all + ix[b + 8] * FTA, 0, 0);
            const int32_t *c = cat_all + ix[b] * FTA;
            for (int32_t k = 0; k < NS; k++) {
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                buf[k][j] = tab[v + 1];
            }
        }
        /* a block never straddles shards when BL % BK == 0; handle the general case per sample run */
        int64_t j = 0;
        while (j < nb) {
            int64_t b = b0 + j, sh = b / BL, pos = b % BL;
            int64_t run = BL - pos;
            if (run > nb - j) run = nb - j;
            for (int32_t k = 0; k < NS; k++)
                memcpy(out + (sh * NS + k) * BL + pos, &buf[k][j], sizeof(uint16_t) * run);
            j += run;
        }
    }
}

/* prep_all3 = prep_all2 + small_ids_T in the same pass over each sampled row (cat row read once). */
int64_t prep_all3(const int32_t *cat_all, int32_t FTA, const int32_t *cols, const float *dense_all, int32_t ND,
                  const float *label_all, int32_t NT, const int64_t *ix, int64_t B, int32_t FT,
                  const int32_t *lo, const int32_t *hi, int32_t pad_id, int32_t DP, int32_t UP,
                  int32_t *stamp, int32_t epoch, int32_t *slotmap, int32_t pad_base,
                  int32_t *fid, float *w, float *dense, float *label, int32_t *inv, int32_t *uq,
                  int32_t *perm, float *cont, int32_t *ends, int32_t *start, int64_t *overflow_rows,
                  const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *sout) {
    int64_t n = B * (int64_t)FT;
    int32_t us = UP / DP;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0, ov = 0, BL = B / DP;
    enum { BK = 64 };
    uint16_t buf[64][BK];
    const int PD = 6;
    for (int64_t b0 = 0; b0 < B; b0 += BK) {
        int64_t nb = (B - b0 < BK) ? B - b0 : BK;
        for (int64_t j = 0; j < nb; j++) {
            int64_t b = b0 + j;
            if (b + 2 * PD < B) __builtin_prefetch(cat_all + ix[b + 2 * PD] * FTA, 0, 0);
            if (b + PD < B) {
                const int32_t *cn = cat_all + ix[b + PD] * FTA;
                for (int32_t s = 0; s < FT; s++) {
                    if (hi[s] - lo[s] < 4096) continue;
                    int64_t v = (int64_t)cn[cols[s]] + lo[s];
                    if (v < lo[s]) v = lo[s];
                    if (v > hi[s]) v = hi[s];
                    __builtin_prefetch(&stamp[v], 1, 0);
                    __builtin_prefetch(&slotmap[v], 1, 0);
                }
            }
            const int32_t *c = cat_all + ix[b] * FTA;
            memcpy(dense + b * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label + b * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            int32_t *f = fid + b * FT;
            float *ww = w + b * FT;
            int32_t *iv = inv + b * FT;
            for (int32_t s = 0; s < FT; s++) {
                int32_t raw = c[cols[s]];
                int64_t v = (int64_t)raw + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                int32_t id = (int32_t)v;
                f[s] = id;
                ww[s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
                if (stamp[id] != epoch) {
                    stamp[id] = epoch;
                    int32_t cg = id % DP;
                    int32_t k = cnt[cg]++;
                    int32_t sl;
                    if (k < us) { sl = cg * us + k; uq[sl] = id; }
                    else { sl = cg * us + us - 1; uq[sl] = pad_base + sl; ov++; }
                    slotmap[id] = sl;
                    U++;
                }
                iv[s] = slotmap[id];
            }
            for (int32_t k = 0; k < NS; k++) {
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                buf[k][j] = tab[v + 1];
            }
        }
        int64_t j = 0;
        while (j < nb) {
            int64_t b = b0 + j, sh = b / BL, pos = b % BL;
            int64_t run = BL - pos;
            if (run > nb - j) run = nb - j;
            for (int32_t k = 0; k < NS; k++)
                memcpy(sout + (sh * NS + k) * BL + pos, &buf[k][j], sizeof(uint16_t) * run);
            j += run;
        }
    }
    *overflow_rows = ov;
    if (perm == 0) return U;                              /* owner-segsum path builds its own plan */
    int64_t nl = n / DP;
    for (int32_t s = 0; s < DP; s++)
        scan_plan(inv + s * nl, nl, UP, perm + s * nl, cont + s * nl, ends + (int64_t)s * UP, start);
    return U;
}

/* Owner-side segsum plan (--owner-segsum): inv[NT] global slots of ALL cores' positions (core-major, the order of a
   tiled all_gather of grow). For owner c: its positions sorted by slot (perm[c][cap], pads -> 0 with cont 0, after
   all real runs), run-continue flags, ends[c][us] (last sorted index of local slot k, or cap if empty / dropped).
   start[UP+1], tmp[NT] scratch. Returns the number of positions dropped (owner count > cap). */
int64_t owner_plan(const int32_t *inv, int64_t NT, int32_t DP, int32_t UP, int32_t cap,
                   int32_t *perm, float *cont, int32_t *ends, int32_t *start, int32_t *tmp) {
    counting_perm(inv, NT, UP, tmp, start);           /* start[k] = exclusive end of key k */
    int32_t us = UP / DP;
    int64_t ov = 0;
    for (int32_t c = 0; c < DP; c++) {
        int32_t k0 = c * us;
        int64_t b = (k0 == 0) ? 0 : start[k0 - 1];
        int64_t e = start[k0 + us - 1];
        int64_t n = e - b;
        if (n > cap) { ov += n - cap; n = cap; }
        int32_t *pc = perm + (int64_t)c * cap;
        float *cc = cont + (int64_t)c * cap;
        int32_t *ec = ends + (int64_t)c * us;
        memcpy(pc, tmp + b, sizeof(int32_t) * n);
        for (int64_t j = n; j < cap; j++) pc[j] = (int32_t)(j % NT);   /* distinct rows: avoid same-address gathers (cont=0, never read) */
        /* cont: positions 0..n-1 carry the run structure, n..cap-1 are padding and must be 0.
           Fill the live range with 1 and punch the run BOUNDARIES to 0, instead of zeroing cap
           floats and then setting ~n of them to 1. For single-hot data (long runs, mean 14.7 on
           Criteo) most of cont is 1, so this writes far less; memset is also vectorised, where the
           old per-element 0.0f loop was not. The padding tail is a single memset. */
        if (n > 0) {
            for (int64_t j = 0; j < n; j++) cc[j] = 1.0f;
        }
        if (cap > n) memset(cc + n, 0, sizeof(float) * (size_t)(cap - n));
        int64_t prev = b;
        for (int32_t k = 0; k < us; k++) {
            int64_t ke = start[k0 + k];
            int64_t lb = prev - b, le = ke - b;
            prev = ke;
            if (le > n) le = n;
            if (lb > n) lb = n;
            if (le > lb) {
                ec[k] = (int32_t)(le - 1);
                cc[lb] = 0.0f;                        /* first position of each run starts a new segment */
            } else {
                ec[k] = cap + (k % 128);              /* the kernel zeroes rows cap..cap+127; spread the reads */
            }
        }
    }
    return ov;
}

/* torch DP prep: gather rows by index, fuse + pad weights for the whole global batch, one-pass epoch-stamped dedup
   (no owner grouping; first-seen slot order), inverse for the whole batch, and the scan plan for ONE rank's slice
   [r0, r0+BL) only. Outputs: w_r[BL*FT], inv_r[BL*FT] (this rank), uq[UP] (pads -> pad_base + s), dense_r, label_r,
   perm[NSCAN], cont[NSCAN], ends[UP] (empty -> NSCAN + s%128; pads in perm -> distinct rows).  Returns U (or -1 if
   U > UP). */
int64_t prep_torch(const int32_t *cat_all, int32_t FT, const float *dense_all, int32_t ND, const float *label_all,
                   int32_t NT, const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo,
                   const int32_t *hi, int32_t pad_id, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                   int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, float *dense_r, float *label_r,
                   int32_t *perm, float *cont, int32_t *ends, int32_t NSCAN, int32_t *start) {
    int64_t U = 0;
    for (int64_t b = 0; b < B; b++) {
        if (b + 8 < B) __builtin_prefetch(cat_all + ix[b + 8] * FT, 0, 0);
        const int32_t *c = cat_all + ix[b] * FT;
        int in_r = (b >= r0 && b < r0 + BL);
        int64_t lb = b - r0;
        if (in_r) {
            memcpy(dense_r + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_r + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[s];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                if (U >= UP) return -1;
                slotmap[id] = (int32_t)U;
                uq[U] = id;
                U++;
            }
            if (in_r) {
                inv_r[lb * FT + s] = slotmap[id];
                w_r[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    for (int64_t s = U; s < UP; s++) uq[s] = pad_base + s;
    int64_t nl = BL * FT;
    scan_plan(inv_r, nl, UP, perm, cont, ends, start);
    for (int64_t j = nl; j < NSCAN; j++) { perm[j] = (int32_t)(j % nl); cont[j] = 0.0f; }
    for (int32_t k = 0; k < UP; k++) if (ends[k] >= nl) ends[k] = NSCAN + (k % 128);
    return U;
}

/* prep_torch2: as prep_torch, but the sparse path only covers the FT columns cols[] of the FTA-wide rows, and the
   NS small-field columns scols[] go to slocT [NS, BL] (fp16 bits via tab) for this rank. */
int64_t prep_torch2(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                   const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *slocT, const float *dense_all, int32_t ND, const float *label_all,
                   int32_t NT, const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo,
                   const int32_t *hi, int32_t pad_id, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                   int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, float *dense_r, float *label_r,
                   int32_t *perm, float *cont, int32_t *ends, int32_t NSCAN, int32_t *start) {
    int64_t U = 0;
    for (int64_t b = 0; b < B; b++) {
        if (b + 8 < B) __builtin_prefetch(cat_all + ix[b + 8] * FTA, 0, 0);
        const int32_t *c = cat_all + ix[b] * FTA;
        int in_r = (b >= r0 && b < r0 + BL);
        int64_t lb = b - r0;
        if (in_r) {
            memcpy(dense_r + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_r + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            for (int32_t k = 0; k < NS; k++) {              /* small fields: local id (clip) or -1 for pad, fp16 */
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                slocT[(int64_t)k * BL + lb] = tab[v + 1];
            }
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                if (U >= UP) return -1;
                slotmap[id] = (int32_t)U;
                uq[U] = id;
                U++;
            }
            if (in_r) {
                inv_r[lb * FT + s] = slotmap[id];
                w_r[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    for (int64_t s = U; s < UP; s++) uq[s] = pad_base + s;
    int64_t nl = BL * FT;
    scan_plan(inv_r, nl, UP, perm, cont, ends, start);
    for (int64_t j = nl; j < NSCAN; j++) { perm[j] = (int32_t)(j % nl); cont[j] = 0.0f; }
    for (int32_t k = 0; k < UP; k++) if (ends[k] >= nl) ends[k] = NSCAN + (k % 128);
    return U;
}

/* prep_torch3 (sharded table): owner-grouped global dedup (id % W -> slots [c*us, (c+1)*us), first-seen order),
   global inverse inv_g[B*FT] (rank-major positions = all_gather order), this rank's w_r / inv_r / dense / label /
   slocT. Returns U, or -1 on owner-group overflow. Owner segsum plan: call owner_plan(inv_g, ...) after. */
int64_t prep_torch3(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                    const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *slocT,
                    const float *dense_all, int32_t ND, const float *label_all, int32_t NT,
                    const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo, const int32_t *hi,
                    int32_t pad_id, int32_t W, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                    int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, int32_t *inv_g,
                    float *dense_r, float *label_r) {
    int32_t us = UP / W;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0;
    const int PD = 8;
    uint16_t sbuf[64][64];
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) __builtin_prefetch(cat_all + ix[b + 2 * PD] * FTA, 0, 0);
        if (b + PD < B) {                                   /* prefetch the random stamp / slot entries */
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        int in_r = (b >= r0 && b < r0 + BL);
        int64_t lb = b - r0;
        if (in_r) {
            memcpy(dense_r + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_r + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            int64_t jb = lb & 63;                            /* blocked: 64 samples into sbuf, then row memcpys */
            for (int32_t k = 0; k < NS; k++) {
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                sbuf[k][jb] = tab[v + 1];
            }
            if (jb == 63 || lb == BL - 1) {
                int64_t l0 = lb - jb;
                for (int32_t k = 0; k < NS; k++)
                    memcpy(slocT + (int64_t)k * BL + l0, &sbuf[k][0], sizeof(uint16_t) * (jb + 1));
            }
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % W;
                int32_t k = cnt[cg]++;
                if (k >= us) return -1;
                slotmap[id] = cg * us + k;
                uq[cg * us + k] = id;
                U++;
            }
            int32_t sl = slotmap[id];
            inv_g[b * FT + s] = sl;
            if (in_r) {
                inv_r[lb * FT + s] = sl;
                w_r[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    return U;
}

#ifndef SBK
#define SBK 256
#endif
/* prep_torch4: prep_torch3 for ALL ranks in one pass (outputs laid out [W][...]); r0 unused. */
int64_t prep_torch4(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                    const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *slocT,
                    const float *dense_all, int32_t ND, const float *label_all, int32_t NT,
                    const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo, const int32_t *hi,
                    int32_t pad_id, int32_t W, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                    int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, int32_t *inv_g,
                    float *dense_r, float *label_r) {
    int32_t us = UP / W;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0;
    const int PD = 8;
    uint16_t sbuf[64][SBK];
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) __builtin_prefetch(cat_all + ix[b + 2 * PD] * FTA, 0, 0);
        if (b + PD < B) {                                   /* prefetch the random stamp / slot entries */
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        int in_r = 1;                                       /* prep_torch4: every rank's slice (rank = b / BL) */
        int64_t rr = b / BL, lb = b - rr * BL;
        float *dense_rr = dense_r + rr * BL * ND, *label_rr = label_r + rr * BL * NT, *w_rr = w_r + rr * BL * FT;
        int32_t *inv_rr = inv_r + rr * BL * FT;
        uint16_t *slocT_rr = slocT + rr * (int64_t)NS * BL;
        if (in_r) {
            memcpy(dense_rr + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_rr + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            int64_t jb = lb & (SBK - 1);                            /* blocked: 64 samples into sbuf, then row memcpys */
            for (int32_t k = 0; k < NS; k++) {
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                sbuf[k][jb] = tab[v + 1];
            }
            if (jb == SBK - 1 || lb == BL - 1) {
                int64_t l0 = lb - jb;
                for (int32_t k = 0; k < NS; k++)
                    memcpy(slocT_rr + (int64_t)k * BL + l0, &sbuf[k][0], sizeof(uint16_t) * (jb + 1));
            }
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % W;
                int32_t k = cnt[cg]++;
                if (k >= us) return -1;
                slotmap[id] = cg * us + k;
                uq[cg * us + k] = id;
                U++;
            }
            int32_t sl = slotmap[id];
            inv_g[b * FT + s] = sl;
            if (in_r) {
                inv_rr[lb * FT + s] = sl;
                w_rr[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    return U;
}

/* prep_torch5: prep_torch4, but small ids are written row-major [W][BL][NS] as int16 (local id, -1 = pad);
   the device transposes / converts (avoids the strided host transpose). tab unused. */
int64_t prep_torch5(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                    const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *slocT,
                    const float *dense_all, int32_t ND, const float *label_all, int32_t NT,
                    const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo, const int32_t *hi,
                    int32_t pad_id, int32_t W, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                    int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, int32_t *inv_g,
                    float *dense_r, float *label_r) {
    int32_t us = UP / W;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0;
    const int PD = 8;
    uint16_t sbuf[64][SBK];
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) {                                 /* prefetch the WHOLE row (FTA*4 bytes, ~3 lines) */
            const char *rp = (const char *)(cat_all + ix[b + 2 * PD] * FTA);
            for (int64_t off = 0; off < (int64_t)FTA * 4; off += 64) __builtin_prefetch(rp + off, 0, 0);
            __builtin_prefetch(dense_all + ix[b + 2 * PD] * ND, 0, 0);
            __builtin_prefetch(label_all + ix[b + 2 * PD] * NT, 0, 0);
        }
        if (b + PD < B) {                                   /* prefetch the random stamp / slot entries */
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        int in_r = 1;                                       /* prep_torch4: every rank's slice (rank = b / BL) */
        int64_t rr = b / BL, lb = b - rr * BL;
        float *dense_rr = dense_r + rr * BL * ND, *label_rr = label_r + rr * BL * NT, *w_rr = w_r + rr * BL * FT;
        int32_t *inv_rr = inv_r + rr * BL * FT;
        uint16_t *slocT_rr = slocT + rr * (int64_t)NS * BL;
        if (in_r) {
            memcpy(dense_rr + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_rr + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            int16_t *srow = (int16_t *)slocT_rr + lb * NS;        /* prep_torch5: small ids row-major [BL, NS] int16 */
            for (int32_t k = 0; k < NS; k++) {
                int32_t raw = c[scols[k]];
                int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
                srow[k] = (int16_t)v;
            }
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % W;
                int32_t k = cnt[cg]++;
                if (k >= us) return -1;
                slotmap[id] = cg * us + k;
                uq[cg * us + k] = id;
                U++;
            }
            int32_t sl = slotmap[id];
            inv_g[b * FT + s] = sl;
            if (in_r) {
                inv_rr[lb * FT + s] = sl;
                w_rr[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    return U;
}


/* prep_torch6 = prep_torch5 split in two phases so the per-sample work runs on several threads:
   phase A (serial): global dedup -> inv_g, uq  (stamp/slotmap; first-seen owner-grouped slots)
   phase B (OpenMP over samples): per-rank w, inv (copy of inv_g), dense, label, small ids row-major int16. */
int64_t prep_torch6(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                    const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *sloc_out,
                    const float *dense_all, int32_t ND, const float *label_all, int32_t NT,
                    const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo, const int32_t *hi,
                    int32_t pad_id, int32_t W, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                    int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, int32_t *inv_g,
                    float *dense_r, float *label_r) {
    int32_t us = UP / W;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0;
    const int PD = 8;
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) __builtin_prefetch(cat_all + ix[b + 2 * PD] * FTA, 0, 0);
        if (b + PD < B) {
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        for (int32_t s = 0; s < FT; s++) {
            int64_t v = (int64_t)c[cols[s]] + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % W;
                int32_t k = cnt[cg]++;
                if (k >= us) return -1;
                slotmap[id] = cg * us + k;
                uq[cg * us + k] = id;
                U++;
            }
            inv_g[b * FT + s] = slotmap[id];
        }
    }
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; b++) {
        const int32_t *c = cat_all + ix[b] * FTA;
        int64_t rr = b / BL, lb = b - rr * BL;
        memcpy(dense_r + (rr * BL + lb) * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
        memcpy(label_r + (rr * BL + lb) * NT, label_all + ix[b] * NT, sizeof(float) * NT);
        int16_t *srow = (int16_t *)sloc_out + (rr * BL + lb) * NS;
        for (int32_t k = 0; k < NS; k++) {
            int32_t raw = c[scols[k]];
            int32_t v = (pad_id >= 0 && raw == pad_id) ? -1 : (raw < 0 ? 0 : (raw > svoc[k] - 1 ? svoc[k] - 1 : raw));
            srow[k] = (int16_t)v;
        }
        float *ww = w_r + (rr * BL + lb) * FT;
        int32_t *iv = inv_r + (rr * BL + lb) * FT;
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            ww[s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            iv[s] = inv_g[b * FT + s];
        }
    }
    return U;
}

/* prep_torch7: prep_torch5, but writes each rank's raw rows [W][BL][FTA] int32 into the slocT buffer. */
int64_t prep_torch7(const int32_t *cat_all, int32_t FTA, const int32_t *cols, int32_t FT,
                    const int32_t *scols, int32_t NS, const int32_t *svoc, const uint16_t *tab, uint16_t *slocT,
                    const float *dense_all, int32_t ND, const float *label_all, int32_t NT,
                    const int64_t *ix, int64_t B, int64_t r0, int64_t BL, const int32_t *lo, const int32_t *hi,
                    int32_t pad_id, int32_t W, int32_t UP, int32_t *stamp, int32_t epoch, int32_t *slotmap,
                    int64_t pad_base, int64_t *uq, float *w_r, int32_t *inv_r, int32_t *inv_g,
                    float *dense_r, float *label_r) {
    int32_t us = UP / W;
    int32_t cnt[64];
    memset(cnt, 0, sizeof(cnt));
    for (int32_t s = 0; s < UP; s++) uq[s] = pad_base + s;
    int64_t U = 0;
    const int PD = 8;
    uint16_t sbuf[64][SBK];
    for (int64_t b = 0; b < B; b++) {
        if (b + 2 * PD < B) {                                 /* prefetch the WHOLE row (FTA*4 bytes, ~3 lines) */
            const char *rp = (const char *)(cat_all + ix[b + 2 * PD] * FTA);
            for (int64_t off = 0; off < (int64_t)FTA * 4; off += 64) __builtin_prefetch(rp + off, 0, 0);
            __builtin_prefetch(dense_all + ix[b + 2 * PD] * ND, 0, 0);
            __builtin_prefetch(label_all + ix[b + 2 * PD] * NT, 0, 0);
        }
        if (b + PD < B) {                                   /* prefetch the random stamp / slot entries */
            const int32_t *cn = cat_all + ix[b + PD] * FTA;
            for (int32_t s = 0; s < FT; s++) {
                int64_t v = (int64_t)cn[cols[s]] + lo[s];
                if (v < lo[s]) v = lo[s];
                if (v > hi[s]) v = hi[s];
                __builtin_prefetch(&stamp[v], 1, 0);
                __builtin_prefetch(&slotmap[v], 1, 0);
            }
        }
        const int32_t *c = cat_all + ix[b] * FTA;
        int in_r = 1;                                       /* prep_torch4: every rank's slice (rank = b / BL) */
        int64_t rr = b / BL, lb = b - rr * BL;
        float *dense_rr = dense_r + rr * BL * ND, *label_rr = label_r + rr * BL * NT, *w_rr = w_r + rr * BL * FT;
        int32_t *inv_rr = inv_r + rr * BL * FT;
        uint16_t *slocT_rr = (uint16_t *)((int32_t *)slocT + rr * (int64_t)FTA * BL);
        if (in_r) {
            memcpy(dense_rr + lb * ND, dense_all + ix[b] * ND, sizeof(float) * ND);
            memcpy(label_rr + lb * NT, label_all + ix[b] * NT, sizeof(float) * NT);
            /* prep_torch7: the RAW row (all FTA int32 columns) is copied; small-field clamp / pad / transpose on device */
            memcpy((int32_t *)slocT_rr + lb * FTA, c, sizeof(int32_t) * FTA);
        }
        for (int32_t s = 0; s < FT; s++) {
            int32_t raw = c[cols[s]];
            int64_t v = (int64_t)raw + lo[s];
            if (v < lo[s]) v = lo[s];
            if (v > hi[s]) v = hi[s];
            int32_t id = (int32_t)v;
            if (stamp[id] != epoch) {
                stamp[id] = epoch;
                int32_t cg = id % W;
                int32_t k = cnt[cg]++;
                if (k >= us) return -1;
                slotmap[id] = cg * us + k;
                uq[cg * us + k] = id;
                U++;
            }
            int32_t sl = slotmap[id];
            inv_g[b * FT + s] = sl;
            if (in_r) {
                inv_rr[lb * FT + s] = sl;
                w_rr[lb * FT + s] = (pad_id >= 0 && raw == pad_id) ? 0.0f : 1.0f;
            }
        }
    }
    return U;
}
