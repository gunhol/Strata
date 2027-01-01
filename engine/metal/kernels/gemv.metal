// metal/kernels/gemv.metal - y[t][r] = W[r] . x[t] for a window of 1..8 tokens (dense projections, the shared
// expert, the LM head), any format of quant.metal/units.metal.
//
// Shape of a threadgroup: SG simdgroups; KS of them split the row's units (KS = 1: no split), the other SG/KS cover
// different rows.  In a simdgroup, LPR lanes share a row and 32/LPR rows run side by side; each lane holds NR rows.
// The weights of a unit are decoded once and applied to every token.  Partial sums of a K split are added in a
// fixed order (deterministic).

struct GemvArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;   // floats between tokens' x rows
    uint y_stride;   // floats between tokens' y rows
};

constant int NTOK [[function_constant(0)]];   // tokens of the window (1..8; or 1..16 via wide gemv_w16 under STRATA_KQP_METAL_ON): the token loops are specialised
// Keep stock gemv/gemv_pair/gemv16/gemv_cat/gemv_x at [8] so T=1..8 pays ZERO extra register pressure on Apple M-series!
#define GEMV_MAXT 8
// a bench probe (function constant 9): 1 = tokens past the first reuse token 0's x (no load; wrong values),
// 2 = tokens past the first skip the combine (wrong values)
constant int GEMV_PROBE [[function_constant(9)]];
constant int gemv_probe = is_function_constant_defined(GEMV_PROBE) ? GEMV_PROBE : 0;
// Per-head weights in ONE dispatch (hy4-flash's attn_k_b / attn_v_b; function constants 10 / 11 / 12): grid.y is the head,
// and head h reads W + h * GEMV_HW bytes and x (and s16) + h * GEMV_HX floats, and writes y + h * GEMV_HY floats.
// Thread group (x, h) then runs exactly the instructions of thread group x of a separate dispatch whose buffers were
// bound at those offsets - the same row0, the same clamp to n_out, the same unit sequence, lane_sum tree and K-split
// merge - so the output is bitwise that of the per-head dispatches; only the scheduling changes.  Undefined (every
// other pipeline): no offset is applied and the kernel is the one it was.  RAW-x formats only: s16 is offset like x,
// which is right only because those formats never read it (the host enforces this).
constant uint GEMV_HW [[function_constant(10)]];
constant uint GEMV_HX [[function_constant(11)]];
constant uint GEMV_HY [[function_constant(12)]];
constant bool gemv_heads = is_function_constant_defined(GEMV_HW) && is_function_constant_defined(GEMV_HX) &&
                           is_function_constant_defined(GEMV_HY);

// IQ4_XS's 32 weights are four codebook values per packed ushort. Stream those values directly into the unit's
// four FMA chains rather than holding q[32] and xs[32] live together. The order matches unit_combine exactly.
// GEMV_DECODE_ONCE (the host's prelude, msl_libs.h: an M1): a window of 2+ tokens decodes a weight unit once and multiplies it with every
// token's inputs.  The *_add forms below decode it again for each token: as fast for one token, but slower on an M1 for more
#ifndef GEMV_DECODE_ONCE
#define GEMV_DECODE_ONCE 0
#endif
static inline void gemv_iq4xs_add(device const uchar* row, int u, device const float* xp, int x_stride,
                                  thread float* acc, threadgroup const uint* tab) {
    device const uchar* b = row + (u >> 3) * 136;
    const int ui = u & 7;
    device const ushort* p = (device const ushort*)(b + 8 + 16 * ui);
    const uint sh = *(device const ushort*)(b + 2);
    const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
    const float scale = rdh(b) * float(ls - 32);
    float s0[8], s1[8], s2[8], s3[8];
    for (int t = 0; t < NTOK; ++t) s0[t] = s1[t] = s2[t] = s3[t] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort v = p[j];
        const half2 a = as_type<half2>(tab[v & 255]), c = as_type<half2>(tab[v >> 8]);
        const float q0 = float(a.x), q1 = float(c.x), q2 = float(a.y), q3 = float(c.y);
        for (int t = 0; t < NTOK; ++t) {
            device const float* xt = xp + t * x_stride + 32 * u;
            const float2 xl = *((device const float2*)(xt + 2 * j));
            const float2 xh = *((device const float2*)(xt + 16 + 2 * j));
            s0[t] = fma(q0, xl.x, s0[t]);
            s1[t] = fma(q1, xl.y, s1[t]);
            s2[t] = fma(q2, xh.x, s2[t]);
            s3[t] = fma(q3, xh.y, s3[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t)
        acc[t] += scale * (s0[t] + s1[t]) + scale * (s2[t] + s3[t]);
}

static inline void gemv_q8_0_add(device const uchar* row, int u, device const float* xp, int x_stride,
                                 thread float* acc) {
    device const uchar* b = row + 34 * u;
    device const ushort* p = (device const ushort*)(b + 2);
    const float scale = rdh(b);
    float s0[8], s1[8], s2[8], s3[8];
    for (int t = 0; t < NTOK; ++t) s0[t] = s1[t] = s2[t] = s3[t] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort lo = p[j], hi = p[j + 8];
        const float q0 = float(as_type<char>(uchar(lo & 255)));
        const float q1 = float(as_type<char>(uchar(lo >> 8)));
        const float q2 = float(as_type<char>(uchar(hi & 255)));
        const float q3 = float(as_type<char>(uchar(hi >> 8)));
        for (int t = 0; t < NTOK; ++t) {
            device const float* xt = xp + t * x_stride + 32 * u;
            const float2 xl = *((device const float2*)(xt + 2 * j));
            const float2 xh = *((device const float2*)(xt + 16 + 2 * j));
            s0[t] = fma(q0, xl.x, s0[t]);
            s1[t] = fma(q1, xl.y, s1[t]);
            s2[t] = fma(q2, xh.x, s2[t]);
            s3[t] = fma(q3, xh.y, s3[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t)
        acc[t] += scale * (s0[t] + s1[t]) + scale * (s2[t] + s3[t]);
}

static inline void gemv_q6k_add(device const uchar* row, int u, device const float* xp, device const float* s16,
                                int x_stride, int s16_stride, thread float* acc) {
    device const uchar* b = row + (u >> 3) * 210;
    const int n = (u >> 2) & 1, m = (u >> 1) & 1, pidx = u & 1;
    device const ushort* ql = (device const ushort*)(b + 64 * n + 32 * pidx + 16 * m);
    device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + 16 * m);
    device const char* scs = (device const char*)(b + 192);
    const float d = rdh(b + 208);
    const float d1 = d * float(scs[8 * n + m + 2 * pidx]);
    const float d2 = d * float(scs[8 * n + m + 2 * pidx + 4]);
    const float m1 = 32.0f * d1, m2 = 32.0f * d2;
    const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
    float s0[8], s1[8], s2[8], s3[8];
    for (int t = 0; t < NTOK; ++t) s0[t] = s1[t] = s2[t] = s3[t] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort l = ql[j], h = qh[j];
        const ushort lo = (l & 0x0F0F) | (((h >> (2 * pidx)) & 0x0303) << 4);
        const ushort hi = ((l >> 4) & 0x0F0F) | (((h >> (2 * pidx + 4)) & 0x0303) << 4);
        const float q0 = float(lo & 255), q1 = float(lo & 0xFF00);
        const float q2 = float(hi & 255), q3 = float(hi & 0xFF00);
        for (int t = 0; t < NTOK; ++t) {
            device const float* xt = xp + t * x_stride;
            const float2 xl = *((device const float2*)(xt + p0 + 2 * j));
            const float2 xh = *((device const float2*)(xt + p0 + 64 + 2 * j));
            s0[t] = fma(q0, xl.x, s0[t]);
            s1[t] = fma(q1, xl.y, s1[t]);
            s2[t] = fma(q2, xh.x, s2[t]);
            s3[t] = fma(q3, xh.y, s3[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t) {
        const int sx = t * s16_stride + (p0 >> 4);
        acc[t] += d1 * (s0[t] + s1[t]) + d2 * (s2[t] + s3[t]) - (m1 * s16[sx] + m2 * s16[sx + 4]);
    }
}

template <int F, int LPR, int NR, int SG, int KS>
kernel void gemv(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                 device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RS = SG / KS, RG = 32 / LPR;
    if (gemv_heads) {
        W += ulong(tg.y) * GEMV_HW;
        xp += ulong(tg.y) * GEMV_HX;
        s16 += ulong(tg.y) * GEMV_HX;
        y += ulong(tg.y) * GEMV_HY;
    }
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red[KS > 1 ? KS * RS * RG * NR * GEMV_MAXT : 1];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ks = sg / RS, rs = sg % RS;
    const int li = lane % LPR;
    const int lrow0 = (rs * RG + lane / LPR) * NR;
    const int row0 = int(tg.x) * RS * RG * NR + lrow0;
    const int U = int(a.n_in) / UNIT;
    const int u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    float acc[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    const int s16n = int(a.n_in) / 16;
    if (gemv_probe == 3) {
        // rows outer, tokens inner: one row's decoded unit in registers at a time (x re-read per row from L1)
        for (int u = u0 + li; u < u1; u += LPR)
            for (int r = 0; r < NR; ++r) {
                float q[UNIT];
                float4 sc;
                Dec<F>::run(rp[r], u, q, sc, tab);
                for (int t = 0; t < NTOK; ++t) {
                    float xs[UNIT], xsum[2];
                    X<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
                    acc[r][t] += unit_combine<UNIT>(q, sc, xs, xsum);
                }
            }
    } else if (gemv_probe == 0 && KS == 1 && (!GEMV_DECODE_ONCE || NTOK == 1) && (F == T_IQ4_XS || F == T_Q6_K || F == T_Q8_0)) {
        for (int u = u0 + li; u < u1; u += LPR)
            for (int r = 0; r < NR; ++r) {
                if (F == T_IQ4_XS) gemv_iq4xs_add(rp[r], u, xp, int(a.x_stride), acc[r], tab);
                else if (F == T_Q6_K) gemv_q6k_add(rp[r], u, xp, s16, int(a.x_stride), s16n, acc[r]);
                else gemv_q8_0_add(rp[r], u, xp, int(a.x_stride), acc[r]);
            }
    } else {
        for (int u = u0 + li; u < u1; u += LPR) {
            float q[NR][UNIT];
            float4 sc[NR];
            for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
            float xs[UNIT], xsum[2];
            for (int t = 0; t < NTOK; ++t) {
                if (gemv_probe != 1 || t == 0) X<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
                if (gemv_probe != 2 || t == 0)
                    for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
    }
    constexpr int RPT = RS * RG * NR;
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (KS == 1) {
                if (li == 0 && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
            } else if (li == 0) {
                red[(ks * RPT + lrow0 + r) * GEMV_MAXT + t] = v;
            }
        }
    if (KS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && li == 0)
            for (int r = 0; r < NR; ++r)
                for (int t = 0; t < NTOK; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += red[(k * RPT + lrow0 + r) * GEMV_MAXT + t];
                    if (row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
                }
    }
}

#define GV(F, L, R, S, K) template [[host_name("gemv_" #F "_" #L "_" #R "_" #S "_" #K)]] kernel decltype(gemv<F, L, R, S, K>) gemv<F, L, R, S, K>;
#define GV_SET(F) GV(F, 32, 1, 4, 1) GV(F, 32, 2, 4, 1) GV(F, 16, 1, 4, 1) GV(F, 16, 2, 4, 1) GV(F, 8, 1, 4, 1) \
                  GV(F, 8, 2, 4, 1) GV(F, 4, 2, 4, 1) GV(F, 4, 1, 4, 1) GV(F, 32, 1, 4, 4) GV(F, 32, 2, 4, 2) \
                  GV(F, 32, 1, 8, 8) GV(F, 16, 1, 8, 4) GV(F, 32, 1, 8, 2) GV(F, 32, 2, 8, 2) GV(F, 8, 1, 8, 1)                   GV(F, 1, 1, 4, 1) GV(F, 1, 2, 4, 1) GV(F, 2, 1, 4, 1) GV(F, 2, 2, 4, 1) GV(F, 1, 1, 2, 1) GV(F, 4, 4, 4, 1)
#ifndef GEMV_TYPES
#define GEMV_TYPES GV_SET(T_F32) GV_SET(T_BF16) GV_SET(T_Q8_0) GV_SET(T_Q4_0) GV_SET(T_Q5_0) GV_SET(T_IQ4_NL) GV_SET(T_IQ4_XS) \
                   GV_SET(T_Q2_0) GV_SET(T_IQ3_XXS) GV_SET(T_IQ3_S) GV_SET(T_Q2_K) GV_SET(T_Q3_K) GV_SET(T_Q4_K) GV_SET(T_Q5_K) \
                   GV_SET(T_Q6_K) GV_SET(T_NVFP4)
#endif
GEMV_TYPES

// The shared expert's gate and up in one dispatch: h[t][r] = silu(Wg[r] . x[t]) * (Wu[r] . x[t]), each with its own
// format (and so its own prepared activation kind); h is written raw (its consumer reads raw activations).
// KS = 1; tiles as gemv.  Buffers: Wg, xg (Wg's kind), Wu, xu (Wu's kind), s16, h, args (row_bytes = Wg's), rb_up.
template <int F1, int F2, int LPR, int SG>
kernel void gemv_pair(device const uchar* Wg [[buffer(0)]], device const float* xg [[buffer(1)]],
                      device const uchar* Wu [[buffer(2)]], device const float* xu [[buffer(3)]],
                      device const float* s16 [[buffer(4)]], device float* h [[buffer(5)]],
                      constant GemvArgs& a [[buffer(6)]], constant uint& rb_up [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int U1 = fmt<F1>::UNIT, U2 = fmt<F2>::UNIT, RG = 32 / LPR;
    constexpr int TB = fmt<F1>::TAB > fmt<F2>::TAB ? fmt<F1>::TAB : fmt<F2>::TAB;
    threadgroup uint tab1[fmt<F1>::TAB];
    threadgroup uint tab2[fmt<F2>::TAB];
    (void)TB;
    load_tab<F1>(tab1, tid, SG * 32);
    load_tab<F2>(tab2, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int li = lane % LPR;
    const int row = (int(tg.x) * SG + sg) * RG + lane / LPR;
    const int rr = min(row, int(a.n_out) - 1);
    device const uchar* rg = Wg + ulong(rr) * a.row_bytes;
    device const uchar* ru = Wu + ulong(rr) * rb_up;
    const int s16n = int(a.n_in) / 16;
    float ag[GEMV_MAXT], au[GEMV_MAXT];
    for (int t = 0; t < NTOK; ++t) ag[t] = au[t] = 0.0f;
    for (int u = li; u < int(a.n_in) / U1; u += LPR) {
        float q[U1];
        float4 sc;
        Dec<F1>::run(rg, u, q, sc, tab1);
        for (int t = 0; t < NTOK; ++t) {
            float xs[U1], xsum[2];
            X<F1>::load(xg + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
            ag[t] += unit_combine<U1>(q, sc, xs, xsum);
        }
    }
    for (int u = li; u < int(a.n_in) / U2; u += LPR) {
        float q[U2];
        float4 sc;
        Dec<F2>::run(ru, u, q, sc, tab2);
        for (int t = 0; t < NTOK; ++t) {
            float xs[U2], xsum[2];
            X<F2>::load(xu + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
            au[t] += unit_combine<U2>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < NTOK; ++t) {
        const float gv = lane_sum<LPR>(ag[t]), uv = lane_sum<LPR>(au[t]);
        if (li == 0 && row < int(a.n_out)) h[t * int(a.y_stride) + row] = gv / (1.0f + exp(-gv)) * uv;
    }
}

#define GP_(F1, F2) template [[host_name("gemv_pair_" #F1 "_" #F2)]] kernel decltype(gemv_pair<F1, F2, 32, 4>) gemv_pair<F1, F2, 32, 4>;
#define GP(F1, F2) GP_(F1, F2)
#define GP_ROW(F1) GP(F1, T_IQ3_XXS) GP(F1, T_IQ3_S) GP(F1, T_IQ4_XS) GP(F1, T_Q2_0) GP(F1, T_Q2_K) GP(F1, T_Q3_K) \
                   GP(F1, T_Q4_K) GP(F1, T_Q5_K) GP(F1, T_Q6_K) GP(F1, T_Q8_0) GP(F1, T_NVFP4)
GP_ROW(T_IQ3_XXS) GP_ROW(T_IQ3_S) GP_ROW(T_IQ4_XS) GP_ROW(T_Q2_0) GP_ROW(T_Q2_K) GP_ROW(T_Q3_K)
GP_ROW(T_Q4_K) GP_ROW(T_Q5_K) GP_ROW(T_Q6_K) GP_ROW(T_Q8_0) GP_ROW(T_NVFP4)
// Q2_0 with raw activations (the shared expert's down reading the pair's raw h)
GV_SET(T_Q2_0R)

#ifdef STRATA_METAL_F16   // window.cpp compiles it in only under STRATA_METAL_F16=1
// gemv16: gemv over the window's half plane with the fp16 decode and combine (units.metal Dec16 / X16 / unit_combine16)
static inline void gemv16_iq4xs_add(device const uchar* row, int u, device const half* xp, int x_stride,
                                    thread float* acc, threadgroup const uint* tab) {
    device const uchar* b = row + (u >> 3) * 136;
    const int ui = u & 7;
    device const packed_ushort4* p = (device const packed_ushort4*)(b + 8 + 16 * ui);
    const uint sh = *(device const ushort*)(b + 2);
    const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
    const float scale = rdh(b) * float(ls - 32);
    half2 s0[GEMV_MAXT], s1[GEMV_MAXT];
    for (int t = 0; t < NTOK; ++t) { s0[t] = half2(0.0h); s1[t] = half2(0.0h); }
    for (int v = 0; v < 2; ++v) {
        const ushort4 w = ushort4(p[v]);
        const half2 a0 = as_type<half2>(tab[w.x & 255u]), c0 = as_type<half2>(tab[w.x >> 8]);
        const half2 a1 = as_type<half2>(tab[w.y & 255u]), c1 = as_type<half2>(tab[w.y >> 8]);
        const half2 a2 = as_type<half2>(tab[w.z & 255u]), c2 = as_type<half2>(tab[w.z >> 8]);
        const half2 a3 = as_type<half2>(tab[w.w & 255u]), c3 = as_type<half2>(tab[w.w >> 8]);
        const half2 l0 = half2(a0.x, c0.x), h0 = half2(a0.y, c0.y);
        const half2 l1 = half2(a1.x, c1.x), h1 = half2(a1.y, c1.y);
        const half2 l2 = half2(a2.x, c2.x), h2 = half2(a2.y, c2.y);
        const half2 l3 = half2(a3.x, c3.x), h3 = half2(a3.y, c3.y);
        for (int t = 0; t < NTOK; ++t) {
            device const half4* xlp = (device const half4*)(xp + t * x_stride + 32 * u + 8 * v);
            device const half4* xhp = (device const half4*)(xp + t * x_stride + 32 * u + 16 + 8 * v);
            const half4 xla = xlp[0], xlb = xlp[1], xha = xhp[0], xhb = xhp[1];
            s0[t] = fma(l0, xla.xy, s0[t]); s0[t] = fma(l1, xla.zw, s0[t]);
            s0[t] = fma(l2, xlb.xy, s0[t]); s0[t] = fma(l3, xlb.zw, s0[t]);
            s1[t] = fma(h0, xha.xy, s1[t]); s1[t] = fma(h1, xha.zw, s1[t]);
            s1[t] = fma(h2, xhb.xy, s1[t]); s1[t] = fma(h3, xhb.zw, s1[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t)
        acc[t] += scale * float(s0[t].x + s0[t].y) + scale * float(s1[t].x + s1[t].y);
}

template <int NR>
static inline void gemv16_q8_0_add_nr(thread device const uchar* const (&rp)[NR], int u, device const half* xp,
                                      int x_stride, thread float (&acc)[NR][GEMV_MAXT]) {
    half2 s0[NR][GEMV_MAXT], s1[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) { s0[r][t] = half2(0.0h); s1[r][t] = half2(0.0h); }
    for (int v = 0; v < 4; ++v) {
        half2 q0[NR], q1[NR], q2[NR], q3[NR];
        for (int r = 0; r < NR; ++r) {
            const ushort4 w = ushort4(((device const packed_ushort4*)(rp[r] + 34 * u + 2))[v]);
            q0[r] = half2(half(as_type<char>(uchar(w.x & 255u))), half(as_type<char>(uchar(w.x >> 8))));
            q1[r] = half2(half(as_type<char>(uchar(w.y & 255u))), half(as_type<char>(uchar(w.y >> 8))));
            q2[r] = half2(half(as_type<char>(uchar(w.z & 255u))), half(as_type<char>(uchar(w.z >> 8))));
            q3[r] = half2(half(as_type<char>(uchar(w.w & 255u))), half(as_type<char>(uchar(w.w >> 8))));
        }
        for (int t = 0; t < NTOK; ++t) {
            device const half4* x4 = (device const half4*)(xp + t * x_stride + 32 * u + 8 * v);
            const half4 xa = x4[0], xb = x4[1];
            for (int r = 0; r < NR; ++r) {
                s0[r][t] = fma(q0[r], xa.xy, s0[r][t]);
                s1[r][t] = fma(q1[r], xa.zw, s1[r][t]);
                s0[r][t] = fma(q2[r], xb.xy, s0[r][t]);
                s1[r][t] = fma(q3[r], xb.zw, s1[r][t]);
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        const float scale = rdh(rp[r] + 34 * u);
        for (int t = 0; t < NTOK; ++t)
            acc[r][t] += scale * float((s0[r][t].x + s0[r][t].y) + (s1[r][t].x + s1[r][t].y));
    }
}

static inline void gemv16_q5k_add(device const uchar* row, int u, device const half* xp, device const float* s16,
                                  int x_stride, int s16_stride, thread float* acc) {
    device const uchar* b = row + (u >> 3) * 176;
    const int c = (u >> 1) & 3, m = u & 1;
    const float d = rdh(b), dm = rdh(b + 2);
    float s1, m1, s2, m2;
    scale_min_k4(2 * c, b + 4, s1, m1);
    scale_min_k4(2 * c + 1, b + 4, s2, m2);
    const float d1 = d * s1, d2 = d * s2, dm1 = dm * m1, dm2 = dm * m2;
    device const uint* qp = (device const uint*)(b + 48 + 32 * c + 16 * m);
    device const uint* hp = (device const uint*)(b + 16 + 16 * m);
    const int p0 = 256 * (u >> 3) + 64 * c + 16 * m;
    half2 a0[GEMV_MAXT], a1[GEMV_MAXT];
    for (int t = 0; t < NTOK; ++t) { a0[t] = half2(0.0h); a1[t] = half2(0.0h); }
    for (int w = 0; w < 4; ++w) {
        const uint v = qp[w], h = hp[w];
        const uint lo = (v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4);
        const uint hi = ((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4);
        const half2 ql0 = half2(half(lo & 0xFFu), half(lo & 0xFF00u));
        const half2 ql1 = half2(half((lo >> 16) & 0xFFu), half((lo >> 16) & 0xFF00u));
        const half2 qh0 = half2(half(hi & 0xFFu), half(hi & 0xFF00u));
        const half2 qh1 = half2(half((hi >> 16) & 0xFFu), half((hi >> 16) & 0xFF00u));
        for (int t = 0; t < NTOK; ++t) {
            device const half* xt = xp + t * x_stride;
            const half4 xl = *((device const half4*)(xt + p0 + 4 * w));
            const half4 xh = *((device const half4*)(xt + p0 + 32 + 4 * w));
            a0[t] = fma(ql0, xl.xy, a0[t]); a0[t] = fma(ql1, xl.zw, a0[t]);
            a1[t] = fma(qh0, xh.xy, a1[t]); a1[t] = fma(qh1, xh.zw, a1[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t) {
        const int sx = t * s16_stride + (p0 >> 4);
        acc[t] += d1 * float(a0[t].x + a0[t].y) + d2 * float(a1[t].x + a1[t].y) - (dm1 * s16[sx] + dm2 * s16[sx + 2]);
    }
}

static inline void gemv16_q6k_add(device const uchar* row, int u, device const half* xp, device const float* s16,
                                  int x_stride, int s16_stride, thread float* acc) {
    device const uchar* b = row + (u >> 3) * 210;
    const int n = (u >> 2) & 1, m = (u >> 1) & 1, pidx = u & 1;
    device const packed_ushort4* ql = (device const packed_ushort4*)(b + 64 * n + 32 * pidx + 16 * m);
    device const packed_ushort4* qh = (device const packed_ushort4*)(b + 128 + 32 * n + 16 * m);
    device const char* scs = (device const char*)(b + 192);
    const float d = rdh(b + 208);
    const float d1 = d * float(scs[8 * n + m + 2 * pidx]);
    const float d2 = d * float(scs[8 * n + m + 2 * pidx + 4]);
    const float m1 = 32.0f * d1, m2 = 32.0f * d2;
    const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
    const uint sh0 = uint(2 * pidx), sh1 = uint(2 * pidx + 4);
    half2 s0[GEMV_MAXT], s1[GEMV_MAXT];
    for (int t = 0; t < NTOK; ++t) { s0[t] = half2(0.0h); s1[t] = half2(0.0h); }
    for (int v = 0; v < 2; ++v) {
        const ushort4 lv = ushort4(ql[v]), hv = ushort4(qh[v]);
        half2 q0[4], q1[4];
        for (int k = 0; k < 4; ++k) {
            const ushort lo = (lv[k] & 0x0F0Fu) | (((hv[k] >> sh0) & 0x0303u) << 4);
            const ushort hi = ((lv[k] >> 4) & 0x0F0Fu) | (((hv[k] >> sh1) & 0x0303u) << 4);
            q0[k] = half2(half(lo & 255u), half(lo & 0xFF00u));
            q1[k] = half2(half(hi & 255u), half(hi & 0xFF00u));
        }
        for (int t = 0; t < NTOK; ++t) {
            device const half4* xlp = (device const half4*)(xp + t * x_stride + p0 + 8 * v);
            device const half4* xhp = (device const half4*)(xp + t * x_stride + p0 + 64 + 8 * v);
            const half4 xla = xlp[0], xlb = xlp[1], xha = xhp[0], xhb = xhp[1];
            s0[t] = fma(q0[0], xla.xy, s0[t]); s0[t] = fma(q0[1], xla.zw, s0[t]);
            s0[t] = fma(q0[2], xlb.xy, s0[t]); s0[t] = fma(q0[3], xlb.zw, s0[t]);
            s1[t] = fma(q1[0], xha.xy, s1[t]); s1[t] = fma(q1[1], xha.zw, s1[t]);
            s1[t] = fma(q1[2], xhb.xy, s1[t]); s1[t] = fma(q1[3], xhb.zw, s1[t]);
        }
    }
    for (int t = 0; t < NTOK; ++t) {
        const int sx = t * s16_stride + (p0 >> 4);
        acc[t] += d1 * float(s0[t].x + s0[t].y) + d2 * float(s1[t].x + s1[t].y) - (m1 * s16[sx] + m2 * s16[sx + 4]);
    }
}

template <int F, int LPR, int NR, int SG, int KS>
kernel void gemv16(device const uchar* W [[buffer(0)]], device const half* xp [[buffer(1)]],
                   device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RS = SG / KS, RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red[KS > 1 ? KS * RS * RG * NR * GEMV_MAXT : 1];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ks = sg / RS, rs = sg % RS;
    const int li = lane % LPR;
    const int lrow0 = (rs * RG + lane / LPR) * NR;
    const int row0 = int(tg.x) * RS * RG * NR + lrow0;
    const int U = int(a.n_in) / UNIT;
    const int u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    float acc[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    const int s16n = int(a.n_in) / 16;
    if (F == T_Q8_0 && (!GEMV_DECODE_ONCE || NTOK == 1)) {
        for (int u = u0 + li; u < u1; u += LPR)
            gemv16_q8_0_add_nr<NR>(rp, u, xp, int(a.x_stride), acc);
    } else if ((!GEMV_DECODE_ONCE || NTOK == 1) && (F == T_IQ4_XS || F == T_Q6_K || F == T_Q5_K)) {
        for (int u = u0 + li; u < u1; u += LPR)
            for (int r = 0; r < NR; ++r) {
                if (F == T_IQ4_XS) gemv16_iq4xs_add(rp[r], u, xp, int(a.x_stride), acc[r], tab);
                else if (F == T_Q6_K) gemv16_q6k_add(rp[r], u, xp, s16, int(a.x_stride), s16n, acc[r]);
                else gemv16_q5k_add(rp[r], u, xp, s16, int(a.x_stride), s16n, acc[r]);
            }
    } else {
        for (int u = u0 + li; u < u1; u += LPR) {
            half q[NR][UNIT];
            float4 sc[NR];
            for (int r = 0; r < NR; ++r) Dec16<F>::run(rp[r], u, q[r], sc[r], tab);
            half xs[UNIT];
            float xsum[2];
            for (int t = 0; t < NTOK; ++t) {
                X16<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
                for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine16<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
    }
    constexpr int RPT = RS * RG * NR;
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (KS == 1) {
                if (li == 0 && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
            } else if (li == 0) {
                red[(ks * RPT + lrow0 + r) * GEMV_MAXT + t] = v;
            }
        }
    if (KS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && li == 0)
            for (int r = 0; r < NR; ++r)
                for (int t = 0; t < NTOK; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += red[(k * RPT + lrow0 + r) * GEMV_MAXT + t];
                    if (row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
                }
    }
}
#define GV16(F, L, R, S, K) template [[host_name("gemv16_" #F "_" #L "_" #R "_" #S "_" #K)]] kernel decltype(gemv16<F, L, R, S, K>) gemv16<F, L, R, S, K>;
#define GV16_SET(F) GV16(F, 32, 1, 4, 1) GV16(F, 32, 2, 4, 1) GV16(F, 16, 1, 4, 1) GV16(F, 16, 2, 4, 1) GV16(F, 8, 1, 4, 1) \
                    GV16(F, 8, 2, 4, 1) GV16(F, 4, 2, 4, 1) GV16(F, 4, 1, 4, 1) GV16(F, 32, 1, 8, 2) GV16(F, 16, 1, 8, 4) \
                    GV16(F, 2, 1, 4, 1) GV16(F, 2, 2, 4, 1) GV16(F, 1, 1, 4, 1)
GV16_SET(T_Q2_K) GV16_SET(T_Q3_K) GV16_SET(T_Q4_K) GV16_SET(T_Q5_K) GV16_SET(T_Q6_K) GV16_SET(T_Q8_0)
GV16_SET(T_IQ4_XS) GV16_SET(T_IQ3_XXS) GV16_SET(T_IQ3_S) GV16_SET(T_Q2_0) GV16_SET(T_NVFP4)
#endif   // STRATA_METAL_F16

// gemv_cat: two matrices of the same format and n_in over the same x in one dispatch - rows [0, n_split) are W's
// (into y), rows [n_split, n_out) are W2's (into y2, from its row 0).  Each row's arithmetic is gemv's (KS = 1), so the
// outputs are bitwise the two separate GEMVs'.  (GDN's ssm_alpha + ssm_beta: 48 + 48 rows.)
// Buffers: W, xp, s16, y, args (n_out = both), W2, y2, n_split.
template <int F, int LPR, int NR, int SG>
kernel void gemv_cat(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                     device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                     device const uchar* W2 [[buffer(5)]], device float* y2 [[buffer(6)]], constant uint& n_split [[buffer(7)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int li = lane % LPR;
    const int row0 = int(tg.x) * SG * RG * NR + (sg * RG + lane / LPR) * NR;
    const int U = int(a.n_in) / UNIT, sp = int(n_split);
    float acc[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) {
        const int row = min(row0 + r, int(a.n_out) - 1);
        rp[r] = row < sp ? W + (ulong)row * a.row_bytes : W2 + (ulong)(row - sp) * a.row_bytes;
    }
    const int s16n = int(a.n_in) / 16;
    for (int u = li; u < U; u += LPR) {
        float q[NR][UNIT];
        float4 sc[NR];
        for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
        for (int t = 0; t < NTOK; ++t) {
            float xs[UNIT], xsum[2];
            X<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
            for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            const int row = row0 + r;
            if (li == 0 && row < int(a.n_out)) {
                if (row < sp) y[t * int(a.y_stride) + row] = v;
                else y2[t * int(a.y_stride) + row - sp] = v;
            }
        }
}
#define GVC_(F, L, R, S) template [[host_name("gemvc_" #F "_" #L "_" #R "_" #S)]] kernel decltype(gemv_cat<F, L, R, S>) gemv_cat<F, L, R, S>;
#define GVC(F, L, R, S) GVC_(F, L, R, S)
GVC(T_BF16, 32, 1, 4) GVC(T_BF16, 32, 1, 8) GVC(T_BF16, 16, 1, 4) GVC(T_BF16, 32, 2, 4)
GVC(T_F32, 32, 1, 4) GVC(T_F32, 32, 1, 8) GVC(T_F32, 16, 1, 4) GVC(T_F32, 32, 2, 4)

// gemv_x: gemv (KS = 1) with the window's prepared x (the format's plane, NTOK rows, and its per-16 sums) staged in
// threadgroup memory once per threadgroup, so the per-unit x reads of every token come from threadgroup memory
// instead of L1 (that x traffic - 4 B a weight a token, shared by the rows in a simdgroup - is what a window token
// costs).  Same tile meaning and the same arithmetic as gemv_<F>_<LPR>_<NR>_<SG>_1: bitwise.
// Dynamic threadgroup memory 0: 4 * NTOK * (n_in + n_in / 16) bytes.
template <int F, int LPR, int NR, int SG>
kernel void gemv_x(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                   device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                   threadgroup float* xt [[threadgroup(0)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    const int n = int(a.n_in), s16n = n / 16;
    threadgroup float* st = xt + NTOK * n;
    for (int t = 0; t < NTOK; ++t) {
        device const float4* src = (device const float4*)(xp + t * int(a.x_stride));
        threadgroup float4* dst = (threadgroup float4*)(xt + t * n);
        for (int i = tid; i < n / 4; i += SG * 32) dst[i] = src[i];
        for (int i = tid; i < s16n; i += SG * 32) st[t * s16n + i] = s16[t * s16n + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int li = lane % LPR;
    const int row0 = int(tg.x) * SG * RG * NR + (sg * RG + lane / LPR) * NR;
    const int U = n / UNIT;
    float acc[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    for (int u = li; u < U; u += LPR) {
        float q[NR][UNIT];
        float4 sc[NR];
        for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
        for (int t = 0; t < NTOK; ++t) {
            float xs[UNIT], xsum[2];
            X<F>::load((threadgroup const float*)(xt + t * n), (threadgroup const float*)(st + t * s16n), u, xs, xsum);
            for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (li == 0 && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
        }
}
#define GVX(F, L, R, S) template [[host_name("gemvx_" #F "_" #L "_" #R "_" #S)]] kernel decltype(gemv_x<F, L, R, S>) gemv_x<F, L, R, S>;
#define GVX_SET(F) GVX(F, 32, 1, 4) GVX(F, 32, 2, 4) GVX(F, 16, 1, 4) GVX(F, 16, 2, 4) GVX(F, 8, 1, 4) GVX(F, 8, 2, 4) \
                   GVX(F, 4, 2, 4) GVX(F, 16, 2, 8) GVX(F, 8, 2, 8) GVX(F, 16, 4, 4) GVX(F, 32, 2, 8) GVX(F, 2, 2, 4)
GVX_SET(T_BF16) GVX_SET(T_Q8_0) GVX_SET(T_Q4_0) GVX_SET(T_Q5_0) GVX_SET(T_IQ4_NL) GVX_SET(T_IQ4_XS) GVX_SET(T_Q2_0)
GVX_SET(T_IQ3_XXS) GVX_SET(T_IQ3_S) GVX_SET(T_Q2_K) GVX_SET(T_Q3_K) GVX_SET(T_Q4_K) GVX_SET(T_Q5_K) GVX_SET(T_Q6_K) GVX_SET(T_NVFP4)

#ifdef STRATA_KQP_METAL_ON
// Wide dense GEMV for NTOK = 9..16 batch windows ONLY (leaves stock gemv's [8] registers untouched for T=1..8).
// For NR == 1 (all standard dense GEMVs and output.weight), CHUNK = 16 reads weights ONCE per unit (halving DRAM
// weight traffic at S = 9..16 with only 16 accumulator registers); for NR > 1, CHUNK = 8 caps registers at 16.
// Exact same arithmetic and lane_sum order as gemv (bitwise identical per token).
template <int F, int LPR, int NR, int SG, int KS>
kernel void gemv_w16(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                     device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RS = SG / KS, RG = 32 / LPR;
    constexpr int CHUNK = (NR == 1) ? 16 : 8;
    if (gemv_heads) {
        W += ulong(tg.y) * GEMV_HW;
        xp += ulong(tg.y) * GEMV_HX;
        s16 += ulong(tg.y) * GEMV_HX;
        y += ulong(tg.y) * GEMV_HY;
    }
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red[KS > 1 ? KS * RS * RG * NR * CHUNK : 1];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ks = sg / RS, rs = sg % RS;
    const int li = lane % LPR;
    const int lrow0 = (rs * RG + lane / LPR) * NR;
    const int row0 = int(tg.x) * RS * RG * NR + lrow0;
    const int U = int(a.n_in) / UNIT;
    const int u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    const int s16n = int(a.n_in) / 16;
    constexpr int RPT = RS * RG * NR;
    for (int t0 = 0; t0 < NTOK; t0 += CHUNK) {
        const int tn = min(CHUNK, NTOK - t0);
        float acc[NR][CHUNK];
        for (int r = 0; r < NR; ++r)
            for (int t = 0; t < tn; ++t) acc[r][t] = 0.0f;
        for (int u = u0 + li; u < u1; u += LPR) {
            float q[NR][UNIT];
            float4 sc[NR];
            for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
            float xs[UNIT], xsum[2];
            for (int t = 0; t < tn; ++t) {
                X<F>::load(xp + (t0 + t) * int(a.x_stride), s16 + (t0 + t) * s16n, u, xs, xsum);
                for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
        for (int r = 0; r < NR; ++r)
            for (int t = 0; t < tn; ++t) {
                const float v = lane_sum<LPR>(acc[r][t]);
                if (KS == 1) {
                    if (li == 0 && row0 + r < int(a.n_out)) y[(t0 + t) * int(a.y_stride) + row0 + r] = v;
                } else if (li == 0) {
                    red[(ks * RPT + lrow0 + r) * CHUNK + t] = v;
                }
            }
        if (KS > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks == 0 && li == 0)
                for (int r = 0; r < NR; ++r)
                    for (int t = 0; t < tn; ++t) {
                        float v = 0.0f;
                        for (int k = 0; k < KS; ++k) v += red[(k * RPT + lrow0 + r) * CHUNK + t];
                        if (row0 + r < int(a.n_out)) y[(t0 + t) * int(a.y_stride) + row0 + r] = v;
                    }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#define GVW_(F, L, R, S, K) template [[host_name("gemvw_" #F "_" #L "_" #R "_" #S "_" #K)]] kernel decltype(gemv_w16<F, L, R, S, K>) gemv_w16<F, L, R, S, K>;
#define GVW(F, L, R, S, K) GVW_(F, L, R, S, K)
#define GVW_SET(F) GVW(F, 32, 1, 4, 1) GVW(F, 32, 2, 4, 1) GVW(F, 16, 1, 4, 1) GVW(F, 16, 2, 4, 1) GVW(F, 8, 1, 4, 1) \
                   GVW(F, 8, 2, 4, 1) GVW(F, 4, 2, 4, 1) GVW(F, 4, 1, 4, 1) GVW(F, 32, 1, 4, 4) GVW(F, 32, 2, 4, 2) \
                   GVW(F, 32, 1, 8, 8) GVW(F, 16, 1, 8, 4) GVW(F, 32, 1, 8, 2) GVW(F, 32, 2, 8, 2) GVW(F, 8, 1, 8, 1) \
                   GVW(F, 1, 1, 4, 1) GVW(F, 1, 2, 4, 1) GVW(F, 2, 1, 4, 1) GVW(F, 2, 2, 4, 1) GVW(F, 1, 1, 2, 1) GVW(F, 4, 4, 4, 1)
GVW_SET(T_F32) GVW_SET(T_BF16) GVW_SET(T_Q8_0) GVW_SET(T_Q4_0) GVW_SET(T_Q5_0) GVW_SET(T_IQ4_NL) GVW_SET(T_IQ4_XS)
GVW_SET(T_Q2_0) GVW_SET(T_Q2_0R) GVW_SET(T_IQ3_XXS) GVW_SET(T_IQ3_S) GVW_SET(T_Q2_K) GVW_SET(T_Q3_K) GVW_SET(T_Q4_K)
GVW_SET(T_Q5_K) GVW_SET(T_Q6_K) GVW_SET(T_NVFP4)

template <int F, int LPR, int NR, int SG>
kernel void gemv_cat_w16(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                         device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                         device const uchar* W2 [[buffer(5)]], device float* y2 [[buffer(6)]], constant uint& n_split [[buffer(7)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int li = lane % LPR;
    const int row0 = int(tg.x) * SG * RG * NR + (sg * RG + lane / LPR) * NR;
    const int U = int(a.n_in) / UNIT, sp = int(n_split);
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) {
        const int row = min(row0 + r, int(a.n_out) - 1);
        rp[r] = row < sp ? W + (ulong)row * a.row_bytes : W2 + (ulong)(row - sp) * a.row_bytes;
    }
    const int s16n = int(a.n_in) / 16;
    for (int t0 = 0; t0 < NTOK; t0 += 8) {
        const int tn = min(8, NTOK - t0);
        float acc[NR][8];
        for (int r = 0; r < NR; ++r)
            for (int t = 0; t < tn; ++t) acc[r][t] = 0.0f;
        for (int u = li; u < U; u += LPR) {
            float q[NR][UNIT];
            float4 sc[NR];
            for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
            for (int t = 0; t < tn; ++t) {
                float xs[UNIT], xsum[2];
                X<F>::load(xp + (t0 + t) * int(a.x_stride), s16 + (t0 + t) * s16n, u, xs, xsum);
                for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
        for (int r = 0; r < NR; ++r)
            for (int t = 0; t < tn; ++t) {
                const float v = lane_sum<LPR>(acc[r][t]);
                const int row = row0 + r;
                if (li == 0 && row < int(a.n_out)) {
                    if (row < sp) y[(t0 + t) * int(a.y_stride) + row] = v;
                    else y2[(t0 + t) * int(a.y_stride) + row - sp] = v;
                }
            }
    }
}
#define GVCW_(F, L, R, S) template [[host_name("gemvcw_" #F "_" #L "_" #R "_" #S)]] kernel decltype(gemv_cat_w16<F, L, R, S>) gemv_cat_w16<F, L, R, S>;
#define GVCW(F, L, R, S) GVCW_(F, L, R, S)
GVCW(T_BF16, 32, 1, 4) GVCW(T_BF16, 32, 1, 8) GVCW(T_BF16, 16, 1, 4) GVCW(T_BF16, 32, 2, 4)
GVCW(T_F32, 32, 1, 4) GVCW(T_F32, 32, 1, 8) GVCW(T_F32, 16, 1, 4) GVCW(T_F32, 32, 2, 4)

template <int F1, int F2, int LPR, int SG>
kernel void gemv_pair_w16(device const uchar* Wg [[buffer(0)]], device const float* xg [[buffer(1)]],
                          device const uchar* Wu [[buffer(2)]], device const float* xu [[buffer(3)]],
                          device const float* s16 [[buffer(4)]], device float* h [[buffer(5)]],
                          constant GemvArgs& a [[buffer(6)]], constant uint& rb_up [[buffer(7)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int U1 = fmt<F1>::UNIT, U2 = fmt<F2>::UNIT, RG = 32 / LPR;
    threadgroup uint tab1[fmt<F1>::TAB];
    threadgroup uint tab2[fmt<F2>::TAB];
    load_tab<F1>(tab1, tid, SG * 32);
    load_tab<F2>(tab2, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int li = lane % LPR;
    const int row = (int(tg.x) * SG + sg) * RG + lane / LPR;
    const int rr = min(row, int(a.n_out) - 1);
    device const uchar* rg = Wg + ulong(rr) * a.row_bytes;
    device const uchar* ru = Wu + ulong(rr) * rb_up;
    const int s16n = int(a.n_in) / 16;
    for (int t0 = 0; t0 < NTOK; t0 += 8) {
        const int tn = min(8, NTOK - t0);
        float ag[8], au[8];
        for (int t = 0; t < tn; ++t) ag[t] = au[t] = 0.0f;
        for (int u = li; u < int(a.n_in) / U1; u += LPR) {
            float q[U1];
            float4 sc;
            Dec<F1>::run(rg, u, q, sc, tab1);
            for (int t = 0; t < tn; ++t) {
                float xs[U1], xsum[2];
                X<F1>::load(xg + (t0 + t) * int(a.x_stride), s16 + (t0 + t) * s16n, u, xs, xsum);
                ag[t] += unit_combine<U1>(q, sc, xs, xsum);
            }
        }
        for (int u = li; u < int(a.n_in) / U2; u += LPR) {
            float q[U2];
            float4 sc;
            Dec<F2>::run(ru, u, q, sc, tab2);
            for (int t = 0; t < tn; ++t) {
                float xs[U2], xsum[2];
                X<F2>::load(xu + (t0 + t) * int(a.x_stride), s16 + (t0 + t) * s16n, u, xs, xsum);
                au[t] += unit_combine<U2>(q, sc, xs, xsum);
            }
        }
        for (int t = 0; t < tn; ++t) {
            const float gv = lane_sum<LPR>(ag[t]), uv = lane_sum<LPR>(au[t]);
            if (li == 0 && row < int(a.n_out)) h[(t0 + t) * int(a.y_stride) + row] = gv / (1.0f + exp(-gv)) * uv;
        }
    }
}
#define GPW_(F1, F2) template [[host_name("gemv_pair_w_" #F1 "_" #F2)]] kernel decltype(gemv_pair_w16<F1, F2, 32, 4>) gemv_pair_w16<F1, F2, 32, 4>;
#define GPW(F1, F2) GPW_(F1, F2)
#define GPW_ROW(F1) GPW(F1, T_Q2_0) GPW(F1, T_Q2_K) GPW(F1, T_Q3_K) GPW(F1, T_Q4_K) GPW(F1, T_Q5_K) GPW(F1, T_Q6_K) GPW(F1, T_IQ4_XS) GPW(F1, T_Q8_0)
GPW_ROW(T_Q2_0) GPW_ROW(T_Q2_K) GPW_ROW(T_Q3_K) GPW_ROW(T_Q4_K) GPW_ROW(T_Q5_K) GPW_ROW(T_Q6_K) GPW_ROW(T_IQ4_XS) GPW_ROW(T_Q8_0)

// ---- STRATA_KQP_METAL=1: 0.000000-ULP simdgroup_float8x8 single-pass T=9..64 GEMV -----------------------------------
// Reproduces stock gemv<F, LPR, 1, S, KS> bit-for-bit (max_ulp = 0) via exact depth-first binary-tree reduction over
// LPR leaves (xor_dn for LPR=4/8/16, xor_up == simd_sum for LPR=32) while reading every weight row ONCE for up to 64
// tokens at ~7.4 TFLOP/s FP32 on Apple M5 Max.
template <int LPR>
static inline uint sg_leaf_idx(int k) {
    if (LPR == 32) return uint(k);
    if (LPR == 16) {
        const uchar rev4[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        return rev4[k];
    }
    if (LPR == 8) {
        const uchar rev3[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        return rev3[k];
    }
    const uchar rev2[4] = {0, 2, 1, 3};
    return rev2[k];
}

// Fast 1-row / tiny-n_out F32/BF16 GEMV (e.g. ffn_gate_inp_shexp 1x2048): 1 simdgroup per (row, token), 0-ULP vs gemv
template <int F>
kernel void gemv_1row_sg(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                         device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                         constant GemvArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT;
    threadgroup uint notab[1];
    const uint t = tg.x;
    const uint row = tg.y;
    if (t >= a.n_tok || row >= a.n_out) return;
    device const uchar* rp = W + ulong(row) * a.row_bytes;
    device const float* xrow = xp + ulong(t) * a.x_stride;
    device const float* srow = s16 + ulong(t) * (a.n_in / 16);
    const int U = int(a.n_in) / UNIT;
    float acc = 0.0f;
    for (int u = int(lane); u < U; u += 32) {
        float q[UNIT], xs[UNIT], xsum[2];
        float4 sc;
        Dec<F>::run(rp, u, q, sc, notab);
        X<F>::load(xrow, srow, u, xs, xsum);
        acc += unit_combine<UNIT>(q, sc, xs, xsum);
    }
    const float v = simd_sum(acc);
    if (lane == 0) y[ulong(t) * a.y_stride + row] = v;
}
template [[host_name("gemv_1row_0")]] kernel decltype(gemv_1row_sg<T_F32>) gemv_1row_sg<T_F32>;
template [[host_name("gemv_1row_30")]] kernel decltype(gemv_1row_sg<T_BF16>) gemv_1row_sg<T_BF16>;
template [[host_name("gemv_1row_8")]] kernel decltype(gemv_1row_sg<T_Q8_0>) gemv_1row_sg<T_Q8_0>;

// TH2 = 1: SG=4 (128 threads, NTOK <= 32, BSTRIDE=32); TH2 = 2: SG=8 (256 threads, NTOK <= 64, BSTRIDE=64).
// Always BM = 32 output rows per threadgroup (4 row-groups of 8 rows).
template <int F, int LPR, int KS, int TH2>
kernel void gemv_sg(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                    device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                    constant GemvArgs& a [[buffer(4)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT;
    constexpr int SG = 4 * TH2;
    constexpr int NTH = SG * 32;
    constexpr int BSTRIDE = 32 * TH2;
    constexpr int LOG_LPR = (LPR == 32 ? 5 : (LPR == 16 ? 4 : (LPR == 8 ? 3 : 2)));

    if (gemv_heads) {
        W += ulong(tg.y) * GEMV_HW;
        xp += ulong(tg.y) * GEMV_HX;
        s16 += ulong(tg.y) * GEMV_HX;
        y += ulong(tg.y) * GEMV_HY;
    }

    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, NTH);

    threadgroup float xb[4][8 * BSTRIDE];
    threadgroup float xsum_tg[2][BSTRIDE];
    threadgroup float wa[4][4][64];
    threadgroup float4 wsc[4][8];

    // Zero-init xb/wa tails once (for UNIT==16 padding k=4..7 and t >= NTOK padding)
    for (int i = tid; i < 4 * 8 * BSTRIDE; i += NTH) xb[i / (8 * BSTRIDE)][i % (8 * BSTRIDE)] = 0.0f;
    for (int i = tid; i < 2 * BSTRIDE; i += NTH) xsum_tg[i / BSTRIDE][i % BSTRIDE] = 0.0f;
    if (UNIT == 16) {
        for (int i = tid; i < 4 * 4 * 64; i += NTH) wa[i / 256][(i / 64) & 3][i & 63] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rg = (TH2 == 2) ? (sg >> 1) : sg;
    const uint th = (TH2 == 2) ? (sg & 1) : 0u;
    const uint row_base = tg.x * 32;
    const uint U = a.n_in / uint(UNIT);
    const uint s16n = a.n_in / 16;

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
    const int ntb = (th == 0) ? min(4, (NTOK + 7) / 8) : max(0, min(4, (NTOK - 32 + 7) / 8));

    float ks_acc[8];
    if (KS > 1) {
        for (int e = 0; e < 8; ++e) ks_acc[e] = 0.0f;
    }
    float out_v[8];
    float stk[LOG_LPR][8];

    for (int ks = 0; ks < KS; ++ks) {
        const uint u0 = uint(ks) * U / uint(KS);
        const uint u1 = uint(ks + 1) * U / uint(KS);

        for (int k = 0; k < LPR; ++k) {
            const uint li = sg_leaf_idx<LPR>(k);
            float leaf[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (uint u = u0 + li; u < u1; u += uint(LPR)) {
                if (F == T_Q8_0) {
                    // Specialized all-threads coalesced staging for Q8_0 (7.4 TFLOP/s on M5 Max!)
                    for (uint it = tid; it < uint(NTOK) * 4u; it += NTH) {
                        const uint xt = it >> 2;
                        const uint xsub = it & 3;
                        device const float* xptr = xp + ulong(xt) * a.x_stride + u * 32u + xsub * 8u;
                        const uint hi = xsub >> 1;
                        const uint lo = (xsub & 1) * 4;
                        const uint se = hi * 2, so = hi * 2 + 1;
                        const float4 v0 = ((device const float4*)xptr)[0];
                        const float4 v1 = ((device const float4*)xptr)[1];
                        xb[se][(lo + 0) * BSTRIDE + xt] = v0.x; xb[so][(lo + 0) * BSTRIDE + xt] = v0.y;
                        xb[se][(lo + 1) * BSTRIDE + xt] = v0.z; xb[so][(lo + 1) * BSTRIDE + xt] = v0.w;
                        xb[se][(lo + 2) * BSTRIDE + xt] = v1.x; xb[so][(lo + 2) * BSTRIDE + xt] = v1.y;
                        xb[se][(lo + 3) * BSTRIDE + xt] = v1.z; xb[so][(lo + 3) * BSTRIDE + xt] = v1.w;
                    }
                    for (uint it = tid; it < 256u; it += NTH) {
                        const uint wr = it >> 3;
                        const uint wc = it & 7;
                        const uint grow = min(row_base + wr, a.n_out - 1);
                        device const uchar* b = W + ulong(grow) * a.row_bytes + u * 34u;
                        const uint wrg = wr >> 3, wlr = wr & 7;
                        if (wc == 0) {
                            const float d = rdh(b);
                            wsc[wrg][wlr] = float4(d, d, 0.0f, 0.0f);
                        }
                        device const char* qs = (device const char*)(b + 2 + wc * 4);
                        const uint whi = wc >> 2, wlo = (wc & 3) * 2;
                        const uint wse = whi * 2, wso = whi * 2 + 1;
                        wa[wrg][wse][wlr * 8 + wlo + 0] = float(qs[0]);
                        wa[wrg][wso][wlr * 8 + wlo + 0] = float(qs[1]);
                        wa[wrg][wse][wlr * 8 + wlo + 1] = float(qs[2]);
                        wa[wrg][wso][wlr * 8 + wlo + 1] = float(qs[3]);
                    }
                } else if (F == T_Q6_K) {
                    // Specialized all-threads coalesced staging for Q6_K LM head (8 threads/row, 0-ULP vs Dec<T_Q6_K>!)
                    const uint qn = (u >> 2) & 1u, qm = (u >> 1) & 1u, qp = u & 1u;
                    const uint p0 = 256u * (u >> 3) + 128u * qn + 32u * qp + 16u * qm;
                    for (uint it = tid; it < uint(NTOK) * 4u; it += NTH) {
                        const uint xt = it >> 2;
                        const uint xsub = it & 3;
                        const uint hi = xsub >> 1, lo = (xsub & 1) * 4u;
                        device const float* xptr = xp + ulong(xt) * a.x_stride + p0 + (hi ? 64u : 0u) + lo * 2u;
                        const uint se = hi * 2u, so = hi * 2u + 1u;
                        const float4 v0 = ((device const float4*)xptr)[0];
                        const float4 v1 = ((device const float4*)xptr)[1];
                        xb[se][(lo + 0) * BSTRIDE + xt] = v0.x; xb[so][(lo + 0) * BSTRIDE + xt] = v0.y;
                        xb[se][(lo + 1) * BSTRIDE + xt] = v0.z; xb[so][(lo + 1) * BSTRIDE + xt] = v0.w;
                        xb[se][(lo + 2) * BSTRIDE + xt] = v1.x; xb[so][(lo + 2) * BSTRIDE + xt] = v1.y;
                        xb[se][(lo + 3) * BSTRIDE + xt] = v1.z; xb[so][(lo + 3) * BSTRIDE + xt] = v1.w;
                        if (xsub == 0u) {
                            xsum_tg[0][xt] = s16[ulong(xt) * s16n + (p0 >> 4)];
                            xsum_tg[1][xt] = s16[ulong(xt) * s16n + (p0 >> 4) + 4u];
                        }
                    }
                    for (uint it = tid; it < 256u; it += NTH) {
                        const uint wr = it >> 3;
                        const uint w = it & 7u;
                        const uint grow = min(row_base + wr, a.n_out - 1u);
                        device const uchar* b = W + ulong(grow) * a.row_bytes + (u >> 3) * 210u;
                        const uint wrg = wr >> 3, wlr = wr & 7u;
                        if (w == 0u) {
                            device const char* scs = (device const char*)(b + 192);
                            const float d = rdh(b + 208);
                            const float d1 = d * float(scs[8u * qn + qm + 2u * qp]);
                            const float d2 = d * float(scs[8u * qn + qm + 2u * qp + 4u]);
                            wsc[wrg][wlr] = float4(d1, d2, 32.0f * d1, 32.0f * d2);
                        }
                        const ushort ql = ((device const ushort*)(b + 64u * qn + 32u * qp + 16u * qm))[w];
                        const ushort qh = ((device const ushort*)(b + 128u + 32u * qn + 16u * qm))[w];
                        const ushort lo16 = (ql & 0x0F0Fu) | (((qh >> (2u * qp)) & 0x0303u) << 4);
                        const ushort hi16 = ((ql >> 4) & 0x0F0Fu) | (((qh >> (2u * qp + 4u)) & 0x0303u) << 4);
                        wa[wrg][0][wlr * 8 + w] = float(lo16 & 0x00FFu);
                        wa[wrg][1][wlr * 8 + w] = float(lo16 & 0xFF00u);
                        wa[wrg][2][wlr * 8 + w] = float(hi16 & 0x00FFu);
                        wa[wrg][3][wlr * 8 + w] = float(hi16 & 0xFF00u);
                    }
                } else {
                    // Concurrent generic staging: threads 0..31 decode 32 weight rows while threads 32..32+NTOK-1 load X!
                    if (tid < 32) {
                        const uint wr = tid;
                        const uint grow = min(row_base + wr, a.n_out - 1);
                        float q[UNIT];
                        float4 sc;
                        Dec<F>::run(W + ulong(grow) * a.row_bytes, int(u), q, sc, tab);
                        const uint wrg = wr >> 3, wlr = wr & 7;
                        wsc[wrg][wlr] = sc;
                        if (UNIT == 32) {
                            for (int j = 0; j < 8; ++j) {
                                wa[wrg][0][wlr * 8 + j] = q[2 * j];
                                wa[wrg][1][wlr * 8 + j] = q[2 * j + 1];
                                wa[wrg][2][wlr * 8 + j] = q[16 + 2 * j];
                                wa[wrg][3][wlr * 8 + j] = q[17 + 2 * j];
                            }
                        } else {
                            for (int j = 0; j < 4; ++j) {
                                wa[wrg][0][wlr * 8 + j] = q[2 * j];
                                wa[wrg][1][wlr * 8 + j] = q[2 * j + 1];
                                wa[wrg][2][wlr * 8 + j] = q[8 + 2 * j];
                                wa[wrg][3][wlr * 8 + j] = q[9 + 2 * j];
                            }
                        }
                    } else if (int(tid) < 32 + NTOK) {
                        const uint xt = tid - 32u;
                        float xs[UNIT], xsum[2];
                        X<F>::load(xp + ulong(xt) * a.x_stride, s16 + ulong(xt) * s16n, int(u), xs, xsum);
                        xsum_tg[0][xt] = xsum[0];
                        xsum_tg[1][xt] = xsum[1];
                        if (UNIT == 32) {
                            for (int j = 0; j < 8; ++j) {
                                xb[0][j * BSTRIDE + xt] = xs[2 * j];
                                xb[1][j * BSTRIDE + xt] = xs[2 * j + 1];
                                xb[2][j * BSTRIDE + xt] = xs[16 + 2 * j];
                                xb[3][j * BSTRIDE + xt] = xs[17 + 2 * j];
                            }
                        } else {
                            for (int j = 0; j < 4; ++j) {
                                xb[0][j * BSTRIDE + xt] = xs[2 * j];
                                xb[1][j * BSTRIDE + xt] = xs[2 * j + 1];
                                xb[2][j * BSTRIDE + xt] = xs[8 + 2 * j];
                                xb[3][j * BSTRIDE + xt] = xs[9 + 2 * j];
                            }
                        }
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 a0, a1, a2, a3;
                simdgroup_load(a0, &wa[rg][0][0], 8);
                simdgroup_load(a1, &wa[rg][1][0], 8);
                simdgroup_load(a2, &wa[rg][2][0], 8);
                simdgroup_load(a3, &wa[rg][3][0], 8);
                const float4 sc = wsc[rg][fm];

                for (int tb = 0; tb < ntb; ++tb) {
                    const uint t0 = th * 32u + uint(tb) * 8u;
                    simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                    simdgroup_load(b0, &xb[0][t0], BSTRIDE);
                    simdgroup_load(b1, &xb[1][t0], BSTRIDE);
                    simdgroup_load(b2, &xb[2][t0], BSTRIDE);
                    simdgroup_load(b3, &xb[3][t0], BSTRIDE);
                    simdgroup_multiply(c0, a0, b0);
                    simdgroup_multiply(c1, a1, b1);
                    simdgroup_multiply(c2, a2, b2);
                    simdgroup_multiply(c3, a3, b3);
                    const float2 e0 = *(thread const float2*)&c0;
                    const float2 o0 = *(thread const float2*)&c1;
                    const float2 e1 = *(thread const float2*)&c2;
                    const float2 o1 = *(thread const float2*)&c3;
                    float2 dot;
                    if (F == T_Q8_0) {
                        dot = sc.x * (e0 + o0) + sc.y * (e1 + o1);
                    } else if (F == T_F32 || F == T_BF16) {
                        dot = (e0 + o0) + (e1 + o1);
                    } else {
                        const float2 xs0 = float2(xsum_tg[0][t0 + fn], xsum_tg[0][t0 + fn + 1]);
                        const float2 xs1 = float2(xsum_tg[1][t0 + fn], xsum_tg[1][t0 + fn + 1]);
                        dot = sc.x * (e0 + o0) + sc.y * (e1 + o1) - (sc.z * xs0 + sc.w * xs1);
                    }
                    leaf[2 * tb + 0] += dot.x;
                    leaf[2 * tb + 1] += dot.y;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Depth-first binary-tree carry-chain merge (0-ULP exact vs lane_sum<LPR>)
            int lvl = 0;
            int m = k;
            while (m & 1) {
                for (int e = 0; e < 8; ++e) leaf[e] = stk[lvl][e] + leaf[e];
                m >>= 1;
                ++lvl;
            }
            if (lvl < LOG_LPR) {
                for (int e = 0; e < 8; ++e) stk[lvl][e] = leaf[e];
            } else {
                if (KS > 1) {
                    for (int e = 0; e < 8; ++e) ks_acc[e] += leaf[e];
                } else {
                    for (int e = 0; e < 8; ++e) out_v[e] = leaf[e];
                }
            }
        }
    }

    const uint r = row_base + rg * 8u + fm;
    if (r < a.n_out) {
        for (int tb = 0; tb < ntb; ++tb) {
            const uint t0 = th * 32u + uint(tb) * 8u + fn;
            const float v0 = (KS > 1) ? ks_acc[2 * tb + 0] : out_v[2 * tb + 0];
            const float v1 = (KS > 1) ? ks_acc[2 * tb + 1] : out_v[2 * tb + 1];
            if (t0 < uint(NTOK))      y[ulong(t0) * a.y_stride + r] = v0;
            if (t0 + 1u < uint(NTOK)) y[ulong(t0 + 1u) * a.y_stride + r] = v1;
        }
    }
}

#define GVSG_(F, L, K, H) template [[host_name("gemvsg_" #F "_" #L "_" #K "_" #H)]] kernel decltype(gemv_sg<F, L, K, H>) gemv_sg<F, L, K, H>;
#define GVSG(F, L, K, H) GVSG_(F, L, K, H)
#define GVSG_SET(F) GVSG(F, 16, 1, 1) GVSG(F, 16, 1, 2) GVSG(F, 32, 1, 1) GVSG(F, 32, 1, 2) GVSG(F, 8, 1, 1) GVSG(F, 8, 1, 2) GVSG(F, 32, 2, 1) GVSG(F, 32, 2, 2)
GVSG_SET(T_Q8_0) GVSG_SET(T_Q6_K) GVSG_SET(T_Q4_K) GVSG_SET(T_Q3_K) GVSG_SET(T_Q2_K) GVSG_SET(T_IQ4_XS) GVSG_SET(T_Q5_K)
GVSG(T_F32, 32, 1, 1) GVSG(T_F32, 32, 1, 2) GVSG(T_BF16, 32, 1, 1) GVSG(T_BF16, 32, 1, 2)

// Zero-inner-barrier small-n_out (65..1023) LPR=32 KS=1 GEMV (ffn_gate_inp, shexp gate/up, attn_k/v, indexer.q/k):
// BM=8 rows/TG, grid.y=(NTOK+15)/16 token-quarters (128-256 TGs across 40 cores!), SG=4 simdgroups splitting
// LPR=32's 32 leaves into 4 independent 8-leaf subtrees with simdgroup_barrier ONLY, merged in exact xor_up order.
template <int F>
kernel void gemv_sg_sm(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                       device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                       constant GemvArgs& a [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT;
    constexpr int BSTRIDE = 16;
    const uint row_base = tg.x * 8u;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const int ntb = int((nt_q + 7u) / 8u);
    const uint U = a.n_in / uint(UNIT);

    threadgroup float xb[4][4][8 * BSTRIDE];
    threadgroup float wa[4][4][64];
    threadgroup float wsc[4][8];
    threadgroup float red[4][8][16];

    for (uint i = lane; i < 4u * 8u * BSTRIDE; i += 32u) xb[sg][i / (8u * BSTRIDE)][i % (8u * BSTRIDE)] = 0.0f;
    if (UNIT == 16) {
        for (uint i = lane; i < 4u * 64u; i += 32u) wa[sg][i / 64u][i & 63u] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;

    float stk[3][4];
    float sub_v[4] = {0, 0, 0, 0};

    for (int lk = 0; lk < 8; ++lk) {
        const uint li = uint(sg) * 8u + uint(lk);
        float leaf[4] = {0, 0, 0, 0};

        for (uint u = li; u < U; u += 32u) {
            if (F == T_Q8_0) {
                const uint xt = lane >> 1;
                const uint hi = lane & 1;
                if (xt < nt_q) {
                    device const float4* xp4 = (device const float4*)(xp + ulong(t_base + xt) * a.x_stride + u * 32u + hi * 16u);
                    const uint se = hi * 2, so = hi * 2 + 1;
                    const float4 v0 = xp4[0], v1 = xp4[1], v2 = xp4[2], v3 = xp4[3];
                    xb[sg][se][0 * BSTRIDE + xt] = v0.x; xb[sg][so][0 * BSTRIDE + xt] = v0.y;
                    xb[sg][se][1 * BSTRIDE + xt] = v0.z; xb[sg][so][1 * BSTRIDE + xt] = v0.w;
                    xb[sg][se][2 * BSTRIDE + xt] = v1.x; xb[sg][so][2 * BSTRIDE + xt] = v1.y;
                    xb[sg][se][3 * BSTRIDE + xt] = v1.z; xb[sg][so][3 * BSTRIDE + xt] = v1.w;
                    xb[sg][se][4 * BSTRIDE + xt] = v2.x; xb[sg][so][4 * BSTRIDE + xt] = v2.y;
                    xb[sg][se][5 * BSTRIDE + xt] = v2.z; xb[sg][so][5 * BSTRIDE + xt] = v2.w;
                    xb[sg][se][6 * BSTRIDE + xt] = v3.x; xb[sg][so][6 * BSTRIDE + xt] = v3.y;
                    xb[sg][se][7 * BSTRIDE + xt] = v3.z; xb[sg][so][7 * BSTRIDE + xt] = v3.w;
                }
                const uint wr = lane >> 2, wc = lane & 3;
                const uint grow = min(row_base + wr, a.n_out - 1u);
                device const uchar* b = W + ulong(grow) * a.row_bytes + u * 34u;
                if (wc == 0) wsc[sg][wr] = rdh(b);
                device const char* qs = (device const char*)(b + 2 + wc * 8);
                const uint whi = wc >> 1, wlo = (wc & 1) * 4;
                const uint wse = whi * 2, wso = whi * 2 + 1;
                wa[sg][wse][wr * 8 + wlo + 0] = float(qs[0]); wa[sg][wso][wr * 8 + wlo + 0] = float(qs[1]);
                wa[sg][wse][wr * 8 + wlo + 1] = float(qs[2]); wa[sg][wso][wr * 8 + wlo + 1] = float(qs[3]);
                wa[sg][wse][wr * 8 + wlo + 2] = float(qs[4]); wa[sg][wso][wr * 8 + wlo + 2] = float(qs[5]);
                wa[sg][wse][wr * 8 + wlo + 3] = float(qs[6]); wa[sg][wso][wr * 8 + wlo + 3] = float(qs[7]);
            } else {
                // F == T_F32 or T_BF16 (UNIT == 16): all 32 lanes load 16 tokens x 2 halves of 8 floats, and 8 rows x 4 chunks of 4 elems!
                const uint xt = lane >> 1;
                const uint hi = lane & 1;
                if (xt < nt_q) {
                    device const float4* xp4 = (device const float4*)(xp + ulong(t_base + xt) * a.x_stride + u * 16u + hi * 8u);
                    const uint se = hi * 2, so = hi * 2 + 1;
                    const float4 v0 = xp4[0], v1 = xp4[1];
                    xb[sg][se][0 * BSTRIDE + xt] = v0.x; xb[sg][so][0 * BSTRIDE + xt] = v0.y;
                    xb[sg][se][1 * BSTRIDE + xt] = v0.z; xb[sg][so][1 * BSTRIDE + xt] = v0.w;
                    xb[sg][se][2 * BSTRIDE + xt] = v1.x; xb[sg][so][2 * BSTRIDE + xt] = v1.y;
                    xb[sg][se][3 * BSTRIDE + xt] = v1.z; xb[sg][so][3 * BSTRIDE + xt] = v1.w;
                }
                const uint wr = lane >> 2, wc = lane & 3;
                const uint grow = min(row_base + wr, a.n_out - 1u);
                const uint whi = wc >> 1, wlo = (wc & 1) * 2;
                const uint wse = whi * 2, wso = whi * 2 + 1;
                if (F == T_F32) {
                    device const float4* wp4 = (device const float4*)(W + ulong(grow) * a.row_bytes + u * 64u + wc * 16u);
                    const float4 wv = wp4[0];
                    wa[sg][wse][wr * 8 + wlo + 0] = wv.x; wa[sg][wso][wr * 8 + wlo + 0] = wv.y;
                    wa[sg][wse][wr * 8 + wlo + 1] = wv.z; wa[sg][wso][wr * 8 + wlo + 1] = wv.w;
                } else {
                    device const uint2* wp2 = (device const uint2*)(W + ulong(grow) * a.row_bytes + u * 32u + wc * 8u);
                    const uint2 p = wp2[0];
                    wa[sg][wse][wr * 8 + wlo + 0] = as_type<float>(p.x << 16);
                    wa[sg][wso][wr * 8 + wlo + 0] = as_type<float>(p.x & 0xFFFF0000u);
                    wa[sg][wse][wr * 8 + wlo + 1] = as_type<float>(p.y << 16);
                    wa[sg][wso][wr * 8 + wlo + 1] = as_type<float>(p.y & 0xFFFF0000u);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 a0, a1, a2, a3;
            simdgroup_load(a0, &wa[sg][0][0], 8);
            simdgroup_load(a1, &wa[sg][1][0], 8);
            simdgroup_load(a2, &wa[sg][2][0], 8);
            simdgroup_load(a3, &wa[sg][3][0], 8);
            const float d = (F == T_Q8_0) ? wsc[sg][fm] : 1.0f;

            for (int tb = 0; tb < ntb; ++tb) {
                const uint t0 = uint(tb) * 8u;
                simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                simdgroup_load(b0, &xb[sg][0][t0], BSTRIDE);
                simdgroup_load(b1, &xb[sg][1][t0], BSTRIDE);
                simdgroup_load(b2, &xb[sg][2][t0], BSTRIDE);
                simdgroup_load(b3, &xb[sg][3][t0], BSTRIDE);
                simdgroup_multiply(c0, a0, b0);
                simdgroup_multiply(c1, a1, b1);
                simdgroup_multiply(c2, a2, b2);
                simdgroup_multiply(c3, a3, b3);
                const float2 e0 = *(thread const float2*)&c0;
                const float2 o0 = *(thread const float2*)&c1;
                const float2 e1 = *(thread const float2*)&c2;
                const float2 o1 = *(thread const float2*)&c3;
                const float2 dot = (F == T_Q8_0) ? (d * (e0 + o0) + d * (e1 + o1)) : ((e0 + o0) + (e1 + o1));
                leaf[2 * tb + 0] += dot.x;
                leaf[2 * tb + 1] += dot.y;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        int lvl = 0, m = lk;
        while (m & 1) {
            for (int e = 0; e < 4; ++e) leaf[e] = stk[lvl][e] + leaf[e];
            m >>= 1;
            ++lvl;
        }
        if (lvl < 3) {
            for (int e = 0; e < 4; ++e) stk[lvl][e] = leaf[e];
        } else {
            for (int e = 0; e < 4; ++e) sub_v[e] = leaf[e];
        }
    }

    for (int tb = 0; tb < ntb; ++tb) {
        const uint tt = uint(tb) * 8u + fn;
        red[sg][fm][tt]      = sub_v[2 * tb + 0];
        red[sg][fm][tt + 1u] = sub_v[2 * tb + 1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rr = tid >> 4;
    const uint tt = tid & 15;
    const uint r = row_base + rr;
    if (r < a.n_out && tt < nt_q) {
        // Exact top-2 levels (o=8, o=16) of xor_up(1,2,4,8,16) == simd_sum!
        const float v = (red[0][rr][tt] + red[1][rr][tt]) + (red[2][rr][tt] + red[3][rr][tt]);
        y[ulong(t_base + tt) * a.y_stride + r] = v;
    }
}
template [[host_name("gemvsg_sm_0")]] kernel decltype(gemv_sg_sm<T_F32>) gemv_sg_sm<T_F32>;
template [[host_name("gemvsg_sm_30")]] kernel decltype(gemv_sg_sm<T_BF16>) gemv_sg_sm<T_BF16>;
template [[host_name("gemvsg_sm_8")]] kernel decltype(gemv_sg_sm<T_Q8_0>) gemv_sg_sm<T_Q8_0>;

// ---- Zero-barrier in-place FP32 simdgroup_float8x8 Q8_0 & BF16 GEMV (T = 1..64) -----------------------------------
// Reads GGUF Q8_0/BF16 rows directly into simdgroup_float8x8 fragments and loads xp directly from L1 cache via
// simdgroup_load(transpose=true) with ZERO inner threadgroup barriers, ZERO staging arrays, 100% FP32 math, and
// identical accumulation order for every T = 1..64 (0-ULP bit-exact across Plain, MTP, DFlash2, and C1..C64!).
template <int RT, int SG, int KS>
kernel void gemv_mma_q8(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                        device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                        constant GemvArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    (void)s16;
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint nb = a.n_in >> 5;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
#if defined(STRATA_Q4_LITE)
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;
#else
    if (rt0 >= nrt_total) return;
#endif

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint b0 = (KS > 1) ? (nb * ks / uint(KS)) : 0u;
#if defined(STRATA_Q4_LITE)
    const uint b1 = (rt0 < nrt_total) ? ((KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb) : b0;
#else
    const uint b1 = (KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb;
#endif

    device const uchar* wp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint grow = min((rt0 + uint(r)) * 8u + fm, a.n_out - 1u);
        wp[r] = W + ulong(grow) * a.row_bytes;
    }

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const float* xp0 = xp + ulong(t_base) * a.x_stride;
    device const float* xp1 = xp + ulong(t_base + 8u) * a.x_stride;

    for (uint b = b0; b < b1; ++b) {
        simdgroup_float8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        simdgroup_float8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        }
        for (int r = 0; r < RT; ++r) {
            device const uchar* blk = wp[r] + b * 34u;
            const float d = rdh(blk);
            const ushort u0 = *(device const ushort*)(blk + 2u  + fn);
            const ushort u1 = *(device const ushort*)(blk + 10u + fn);
            const ushort u2 = *(device const ushort*)(blk + 18u + fn);
            const ushort u3 = *(device const ushort*)(blk + 26u + fn);
            simdgroup_float8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = float(as_type<char>(uchar(u0 & 0xFFu)));
            A0.thread_elements()[1] = float(as_type<char>(uchar(u0 >> 8)));
            A1.thread_elements()[0] = float(as_type<char>(uchar(u1 & 0xFFu)));
            A1.thread_elements()[1] = float(as_type<char>(uchar(u1 >> 8)));
            A2.thread_elements()[0] = float(as_type<char>(uchar(u2 & 0xFFu)));
            A2.thread_elements()[1] = float(as_type<char>(uchar(u2 >> 8)));
            A3.thread_elements()[0] = float(as_type<char>(uchar(u3 & 0xFFu)));
            A3.thread_elements()[1] = float(as_type<char>(uchar(u3 >> 8)));
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            acc0[r][0] = fma(d, C.thread_elements()[0], acc0[r][0]);
            acc1[r][0] = fma(d, C.thread_elements()[1], acc1[r][0]);
            if (two_tb) {
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C1, A0, B4, C1);
                simdgroup_multiply_accumulate(C1, A1, B5, C1);
                simdgroup_multiply_accumulate(C1, A2, B6, C1);
                simdgroup_multiply_accumulate(C1, A3, B7, C1);
                acc0[r][1] = fma(d, C1.thread_elements()[0], acc0[r][1]);
                acc1[r][1] = fma(d, C1.thread_elements()[1], acc1[r][1]);
            }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = acc0[r][0];
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = acc1[r][0];
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = acc0[r][1];
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = acc1[r][1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = acc0[r][0];
            red[base + 32u + lane] = acc1[r][0];
            red[base + 64u + lane] = acc0[r][1];
            red[base + 96u + lane] = acc1[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = v0;
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = v2;
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = v3;
                }
            }
        }
    }
}

template <int RT, int SG, int KS>
kernel void gemv_mma_bf16(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                          device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                          constant GemvArgs& a [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    (void)s16;
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint nb = a.n_in >> 5;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
#if defined(STRATA_Q4_LITE)
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;
#else
    if (rt0 >= nrt_total) return;
#endif

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint b0 = (KS > 1) ? (nb * ks / uint(KS)) : 0u;
#if defined(STRATA_Q4_LITE)
    const uint b1 = (rt0 < nrt_total) ? ((KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb) : b0;
#else
    const uint b1 = (KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb;
#endif

    device const uchar* wp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint grow = min((rt0 + uint(r)) * 8u + fm, a.n_out - 1u);
        wp[r] = W + ulong(grow) * a.row_bytes;
    }

    simdgroup_float8x8 C0[RT], C1[RT];
    for (int r = 0; r < RT; ++r) {
        C0[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C1[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const float* xp0 = xp + ulong(t_base) * a.x_stride;
    device const float* xp1 = xp + ulong(t_base + 8u) * a.x_stride;

    for (uint b = b0; b < b1; ++b) {
        simdgroup_float8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        simdgroup_float8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        }
        for (int r = 0; r < RT; ++r) {
            device const uchar* blk = wp[r] + b * 64u;
            const uint u0 = *(device const uint*)(blk + 0u  + fn * 2u);
            const uint u1 = *(device const uint*)(blk + 16u + fn * 2u);
            const uint u2 = *(device const uint*)(blk + 32u + fn * 2u);
            const uint u3 = *(device const uint*)(blk + 48u + fn * 2u);
            simdgroup_float8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = as_type<float>(u0 << 16);
            A0.thread_elements()[1] = as_type<float>(u0 & 0xFFFF0000u);
            A1.thread_elements()[0] = as_type<float>(u1 << 16);
            A1.thread_elements()[1] = as_type<float>(u1 & 0xFFFF0000u);
            A2.thread_elements()[0] = as_type<float>(u2 << 16);
            A2.thread_elements()[1] = as_type<float>(u2 & 0xFFFF0000u);
            A3.thread_elements()[0] = as_type<float>(u3 << 16);
            A3.thread_elements()[1] = as_type<float>(u3 & 0xFFFF0000u);
            simdgroup_multiply_accumulate(C0[r], A0, B0, C0[r]);
            simdgroup_multiply_accumulate(C0[r], A1, B1, C0[r]);
            simdgroup_multiply_accumulate(C0[r], A2, B2, C0[r]);
            simdgroup_multiply_accumulate(C0[r], A3, B3, C0[r]);
            if (two_tb) {
                simdgroup_multiply_accumulate(C1[r], A0, B4, C1[r]);
                simdgroup_multiply_accumulate(C1[r], A1, B5, C1[r]);
                simdgroup_multiply_accumulate(C1[r], A2, B6, C1[r]);
                simdgroup_multiply_accumulate(C1[r], A3, B7, C1[r]);
            }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = C0[r].thread_elements()[0];
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = C0[r].thread_elements()[1];
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = C1[r].thread_elements()[0];
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = C1[r].thread_elements()[1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = C0[r].thread_elements()[0];
            red[base + 32u + lane] = C0[r].thread_elements()[1];
            red[base + 64u + lane] = C1[r].thread_elements()[0];
            red[base + 96u + lane] = C1[r].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = v0;
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = v2;
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = v3;
                }
            }
        }
    }
}

#define GVMQ8(R, S, K) template [[host_name("gemv_mma_q8_" #R "_" #S "_" #K)]] kernel decltype(gemv_mma_q8<R, S, K>) gemv_mma_q8<R, S, K>;
GVMQ8(1, 4, 1) GVMQ8(2, 4, 1) GVMQ8(1, 4, 2) GVMQ8(1, 4, 4) GVMQ8(1, 8, 4) GVMQ8(1, 8, 8)
#define GVMBF(R, S, K) template [[host_name("gemv_mma_bf16_" #R "_" #S "_" #K)]] kernel decltype(gemv_mma_bf16<R, S, K>) gemv_mma_bf16<R, S, K>;
GVMBF(1, 4, 1) GVMBF(2, 4, 1) GVMBF(1, 4, 4) GVMBF(1, 8, 4)

#ifdef STRATA_METAL_F16
// Zero-barrier in-place FP16-input / FP32-accum simdgroup_half8x8 Q8_0 GEMV (T = 1..64).
// Reads GGUF Q8_0 directly (zero repack memory) and half xp from L1 via simdgroup_load(transpose=true).
template <int RT, int SG, int KS>
kernel void gemv16_mma_q8(device const uchar* W [[buffer(0)]], device const half* xp [[buffer(1)]],
                          device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                          constant GemvArgs& a [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    (void)s16;
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint nb = a.n_in >> 5;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint b0 = (KS > 1) ? (nb * ks / uint(KS)) : 0u;
    const uint b1 = (rt0 < nrt_total) ? ((KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb) : b0;

    device const uchar* wp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint grow = min((rt0 + uint(r)) * 8u + fm, a.n_out - 1u);
        wp[r] = W + ulong(grow) * a.row_bytes;
    }

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const half* xp0 = xp + ulong(t_base) * a.x_stride;
    device const half* xp1 = xp + ulong(t_base + 8u) * a.x_stride;

    for (uint b = b0; b < b1; ++b) {
        simdgroup_half8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        simdgroup_half8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        }
        for (int r = 0; r < RT; ++r) {
            device const uchar* blk = wp[r] + b * 34u;
            const float d = rdh(blk);
            const ushort u0 = *(device const ushort*)(blk + 2u  + fn);
            const ushort u1 = *(device const ushort*)(blk + 10u + fn);
            const ushort u2 = *(device const ushort*)(blk + 18u + fn);
            const ushort u3 = *(device const ushort*)(blk + 26u + fn);
            simdgroup_half8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = half(as_type<char>(uchar(u0 & 0xFFu)));
            A0.thread_elements()[1] = half(as_type<char>(uchar(u0 >> 8)));
            A1.thread_elements()[0] = half(as_type<char>(uchar(u1 & 0xFFu)));
            A1.thread_elements()[1] = half(as_type<char>(uchar(u1 >> 8)));
            A2.thread_elements()[0] = half(as_type<char>(uchar(u2 & 0xFFu)));
            A2.thread_elements()[1] = half(as_type<char>(uchar(u2 >> 8)));
            A3.thread_elements()[0] = half(as_type<char>(uchar(u3 & 0xFFu)));
            A3.thread_elements()[1] = half(as_type<char>(uchar(u3 >> 8)));
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            acc0[r][0] = fma(d, C.thread_elements()[0], acc0[r][0]);
            acc1[r][0] = fma(d, C.thread_elements()[1], acc1[r][0]);
            if (two_tb) {
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C1, A0, B4, C1);
                simdgroup_multiply_accumulate(C1, A1, B5, C1);
                simdgroup_multiply_accumulate(C1, A2, B6, C1);
                simdgroup_multiply_accumulate(C1, A3, B7, C1);
                acc0[r][1] = fma(d, C1.thread_elements()[0], acc0[r][1]);
                acc1[r][1] = fma(d, C1.thread_elements()[1], acc1[r][1]);
            }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = acc0[r][0];
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = acc1[r][0];
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = acc0[r][1];
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = acc1[r][1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = acc0[r][0];
            red[base + 32u + lane] = acc1[r][0];
            red[base + 64u + lane] = acc0[r][1];
            red[base + 96u + lane] = acc1[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = v0;
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = v2;
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = v3;
                }
            }
        }
    }
}
#define GVM16Q8(R, S, K) template [[host_name("gemv16_mma_q8_" #R "_" #S "_" #K)]] kernel decltype(gemv16_mma_q8<R, S, K>) gemv16_mma_q8<R, S, K>;
GVM16Q8(1, 4, 1) GVM16Q8(2, 4, 1) GVM16Q8(4, 4, 1) GVM16Q8(1, 4, 2) GVM16Q8(1, 4, 4) GVM16Q8(1, 8, 4) GVM16Q8(2, 4, 2) GVM16Q8(1, 8, 8)

// Zero-barrier in-place FP16-input / FP32-accum simdgroup_half8x8 Q5_K GEMV (T = 1..64).
// Reads GGUF Q5_K directly (zero repack memory) and RAW half xp (plane 0) + s16 per-16 sums.
// Splits by 64-element chunk (n_ch = n_in >> 6, so all n_in >= 512 divide evenly for KS <= 4):
// each (qs, qh) ushort is loaded ONCE and unpacked to both low (hi=0) and high (hi=1) sub-blocks
// using the exact FP16 0x6400 bit-trick (1024.0h + q - 1024.0h = q for q in 0..31).
template <int RT, int SG, int KS>
kernel void gemv16_mma_q5k(device const uchar* W [[buffer(0)]], device const half* xp [[buffer(1)]],
                           device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                           constant GemvArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint n_ch = a.n_in >> 6;
    const uint s16n = a.n_in >> 4;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint ch0 = (KS > 1) ? (n_ch * ks / uint(KS)) : 0u;
    const uint ch1 = (rt0 < nrt_total) ? ((KS > 1) ? (n_ch * (ks + 1u) / uint(KS)) : n_ch) : ch0;

    device const uchar* wp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint grow = min((rt0 + uint(r)) * 8u + fm, a.n_out - 1u);
        wp[r] = W + ulong(grow) * a.row_bytes;
    }

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const half* xp0 = xp + ulong(t_base) * a.x_stride;
    device const half* xp1 = xp + ulong(t_base + 8u) * a.x_stride;
    const uint t0 = t_base + fn;
    const uint t1 = t_base + fn + 1u;
    const uint t2 = t_base + 8u + fn;
    const uint t3 = t_base + 8u + fn + 1u;

    for (uint ch = ch0; ch < ch1; ++ch) {
        const uint sb = ch >> 2;
        const uint c = ch & 3u;
        const uint hsh0 = 2u * c;
        const uint hsh1 = 2u * c + 1u;

        simdgroup_half8x8 B0, B1, B2, B3, B4, B5, B6, B7;
        simdgroup_load(B0, xp0 + ch * 64u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + ch * 64u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + ch * 64u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + ch * 64u + 24u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B4, xp0 + ch * 64u + 32u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B5, xp0 + ch * 64u + 40u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B6, xp0 + ch * 64u + 48u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B7, xp0 + ch * 64u + 56u, a.x_stride, ulong2(0, 0), true);

        const float xl0 = (t0 < uint(NTOK)) ? (s16[ulong(t0) * s16n + 4u * ch + 0u] + s16[ulong(t0) * s16n + 4u * ch + 1u]) : 0.0f;
        const float xl1 = (t1 < uint(NTOK)) ? (s16[ulong(t1) * s16n + 4u * ch + 0u] + s16[ulong(t1) * s16n + 4u * ch + 1u]) : 0.0f;
        const float xh0 = (t0 < uint(NTOK)) ? (s16[ulong(t0) * s16n + 4u * ch + 2u] + s16[ulong(t0) * s16n + 4u * ch + 3u]) : 0.0f;
        const float xh1 = (t1 < uint(NTOK)) ? (s16[ulong(t1) * s16n + 4u * ch + 2u] + s16[ulong(t1) * s16n + 4u * ch + 3u]) : 0.0f;
        float xl2 = 0.0f, xl3 = 0.0f, xh2 = 0.0f, xh3 = 0.0f;
        if (two_tb) {
            xl2 = (t2 < uint(NTOK)) ? (s16[ulong(t2) * s16n + 4u * ch + 0u] + s16[ulong(t2) * s16n + 4u * ch + 1u]) : 0.0f;
            xl3 = (t3 < uint(NTOK)) ? (s16[ulong(t3) * s16n + 4u * ch + 0u] + s16[ulong(t3) * s16n + 4u * ch + 1u]) : 0.0f;
            xh2 = (t2 < uint(NTOK)) ? (s16[ulong(t2) * s16n + 4u * ch + 2u] + s16[ulong(t2) * s16n + 4u * ch + 3u]) : 0.0f;
            xh3 = (t3 < uint(NTOK)) ? (s16[ulong(t3) * s16n + 4u * ch + 2u] + s16[ulong(t3) * s16n + 4u * ch + 3u]) : 0.0f;
        }

        for (int r = 0; r < RT; ++r) {
            device const uchar* blk = wp[r] + sb * 176u;
            const float d = rdh(blk), dm = rdh(blk + 2u);
            float sc0, mn0, sc1, mn1;
            scale_min_k4(int(hsh0), blk + 4u, sc0, mn0);
            scale_min_k4(int(hsh1), blk + 4u, sc1, mn1);
            device const uchar* qs = blk + 48u + 32u * c + fn;
            device const uchar* qh = blk + 16u + fn;

            const ushort qsv0 = *(device const ushort*)(qs + 0u);
            const ushort qhv0 = *(device const ushort*)(qh + 0u);
            const ushort qsv1 = *(device const ushort*)(qs + 8u);
            const ushort qhv1 = *(device const ushort*)(qh + 8u);
            const ushort qsv2 = *(device const ushort*)(qs + 16u);
            const ushort qhv2 = *(device const ushort*)(qh + 16u);
            const ushort qsv3 = *(device const ushort*)(qs + 24u);
            const ushort qhv3 = *(device const ushort*)(qh + 24u);

            simdgroup_half8x8 A0, A1, A2, A3;
            {
                const ushort lo = (qsv0 & 0x0F0Fu) | (((qhv0 >> hsh0) & 0x0101u) << 4);
                A0.thread_elements()[0] = as_type<half>(ushort(0x6400u | (lo & 0xFFu))) - 1024.0h;
                A0.thread_elements()[1] = as_type<half>(ushort(0x6400u | (lo >> 8)))    - 1024.0h;
                const ushort l1 = (qsv1 & 0x0F0Fu) | (((qhv1 >> hsh0) & 0x0101u) << 4);
                A1.thread_elements()[0] = as_type<half>(ushort(0x6400u | (l1 & 0xFFu))) - 1024.0h;
                A1.thread_elements()[1] = as_type<half>(ushort(0x6400u | (l1 >> 8)))    - 1024.0h;
                const ushort l2 = (qsv2 & 0x0F0Fu) | (((qhv2 >> hsh0) & 0x0101u) << 4);
                A2.thread_elements()[0] = as_type<half>(ushort(0x6400u | (l2 & 0xFFu))) - 1024.0h;
                A2.thread_elements()[1] = as_type<half>(ushort(0x6400u | (l2 >> 8)))    - 1024.0h;
                const ushort l3 = (qsv3 & 0x0F0Fu) | (((qhv3 >> hsh0) & 0x0101u) << 4);
                A3.thread_elements()[0] = as_type<half>(ushort(0x6400u | (l3 & 0xFFu))) - 1024.0h;
                A3.thread_elements()[1] = as_type<half>(ushort(0x6400u | (l3 >> 8)))    - 1024.0h;
            }
            simdgroup_float8x8 Cl = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(Cl, A0, B0, Cl);
            simdgroup_multiply_accumulate(Cl, A1, B1, Cl);
            simdgroup_multiply_accumulate(Cl, A2, B2, Cl);
            simdgroup_multiply_accumulate(Cl, A3, B3, Cl);
            acc0[r][0] = fma(-dm * mn0, xl0, fma(d * sc0, Cl.thread_elements()[0], acc0[r][0]));
            acc1[r][0] = fma(-dm * mn0, xl1, fma(d * sc0, Cl.thread_elements()[1], acc1[r][0]));
            if (two_tb) {
                simdgroup_half8x8 T0, T1, T2, T3;
                simdgroup_load(T0, xp1 + ch * 64u + 0u,  a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T1, xp1 + ch * 64u + 8u,  a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T2, xp1 + ch * 64u + 16u, a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T3, xp1 + ch * 64u + 24u, a.x_stride, ulong2(0, 0), true);
                simdgroup_float8x8 Cl1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(Cl1, A0, T0, Cl1);
                simdgroup_multiply_accumulate(Cl1, A1, T1, Cl1);
                simdgroup_multiply_accumulate(Cl1, A2, T2, Cl1);
                simdgroup_multiply_accumulate(Cl1, A3, T3, Cl1);
                acc0[r][1] = fma(-dm * mn0, xl2, fma(d * sc0, Cl1.thread_elements()[0], acc0[r][1]));
                acc1[r][1] = fma(-dm * mn0, xl3, fma(d * sc0, Cl1.thread_elements()[1], acc1[r][1]));
            }

            {
                const ushort h0v = ((qsv0 >> 4) & 0x0F0Fu) | (((qhv0 >> hsh1) & 0x0101u) << 4);
                A0.thread_elements()[0] = as_type<half>(ushort(0x6400u | (h0v & 0xFFu))) - 1024.0h;
                A0.thread_elements()[1] = as_type<half>(ushort(0x6400u | (h0v >> 8)))    - 1024.0h;
                const ushort h1v = ((qsv1 >> 4) & 0x0F0Fu) | (((qhv1 >> hsh1) & 0x0101u) << 4);
                A1.thread_elements()[0] = as_type<half>(ushort(0x6400u | (h1v & 0xFFu))) - 1024.0h;
                A1.thread_elements()[1] = as_type<half>(ushort(0x6400u | (h1v >> 8)))    - 1024.0h;
                const ushort h2v = ((qsv2 >> 4) & 0x0F0Fu) | (((qhv2 >> hsh1) & 0x0101u) << 4);
                A2.thread_elements()[0] = as_type<half>(ushort(0x6400u | (h2v & 0xFFu))) - 1024.0h;
                A2.thread_elements()[1] = as_type<half>(ushort(0x6400u | (h2v >> 8)))    - 1024.0h;
                const ushort h3v = ((qsv3 >> 4) & 0x0F0Fu) | (((qhv3 >> hsh1) & 0x0101u) << 4);
                A3.thread_elements()[0] = as_type<half>(ushort(0x6400u | (h3v & 0xFFu))) - 1024.0h;
                A3.thread_elements()[1] = as_type<half>(ushort(0x6400u | (h3v >> 8)))    - 1024.0h;
            }
            simdgroup_float8x8 Ch = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(Ch, A0, B4, Ch);
            simdgroup_multiply_accumulate(Ch, A1, B5, Ch);
            simdgroup_multiply_accumulate(Ch, A2, B6, Ch);
            simdgroup_multiply_accumulate(Ch, A3, B7, Ch);
            acc0[r][0] = fma(-dm * mn1, xh0, fma(d * sc1, Ch.thread_elements()[0], acc0[r][0]));
            acc1[r][0] = fma(-dm * mn1, xh1, fma(d * sc1, Ch.thread_elements()[1], acc1[r][0]));
            if (two_tb) {
                simdgroup_half8x8 T0, T1, T2, T3;
                simdgroup_load(T0, xp1 + ch * 64u + 32u, a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T1, xp1 + ch * 64u + 40u, a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T2, xp1 + ch * 64u + 48u, a.x_stride, ulong2(0, 0), true);
                simdgroup_load(T3, xp1 + ch * 64u + 56u, a.x_stride, ulong2(0, 0), true);
                simdgroup_float8x8 Ch1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(Ch1, A0, T0, Ch1);
                simdgroup_multiply_accumulate(Ch1, A1, T1, Ch1);
                simdgroup_multiply_accumulate(Ch1, A2, T2, Ch1);
                simdgroup_multiply_accumulate(Ch1, A3, T3, Ch1);
                acc0[r][1] = fma(-dm * mn1, xh2, fma(d * sc1, Ch1.thread_elements()[0], acc0[r][1]));
                acc1[r][1] = fma(-dm * mn1, xh3, fma(d * sc1, Ch1.thread_elements()[1], acc1[r][1]));
            }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t0 < uint(NTOK)) y[ulong(t0) * a.y_stride + row] = acc0[r][0];
                if (t1 < uint(NTOK)) y[ulong(t1) * a.y_stride + row] = acc1[r][0];
                if (two_tb) {
                    if (t2 < uint(NTOK)) y[ulong(t2) * a.y_stride + row] = acc0[r][1];
                    if (t3 < uint(NTOK)) y[ulong(t3) * a.y_stride + row] = acc1[r][1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = acc0[r][0];
            red[base + 32u + lane] = acc1[r][0];
            red[base + 64u + lane] = acc0[r][1];
            red[base + 96u + lane] = acc1[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t0 < uint(NTOK)) y[ulong(t0) * a.y_stride + row] = v0;
                if (t1 < uint(NTOK)) y[ulong(t1) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t2 < uint(NTOK)) y[ulong(t2) * a.y_stride + row] = v2;
                    if (t3 < uint(NTOK)) y[ulong(t3) * a.y_stride + row] = v3;
                }
            }
        }
    }
}
#define GVM16Q5K(R, S, K) template [[host_name("gemv16_mma_q5k_" #R "_" #S "_" #K)]] kernel decltype(gemv16_mma_q5k<R, S, K>) gemv16_mma_q5k<R, S, K>;
GVM16Q5K(1, 4, 1) GVM16Q5K(2, 4, 1) GVM16Q5K(1, 4, 2) GVM16Q5K(2, 4, 2) GVM16Q5K(1, 4, 4)

// Zero-barrier in-place FP16-input / FP32-accum simdgroup_half8x8 Q6_K GEMV (T = 1..64).
// Reads GGUF Q6_K directly (zero repack memory) and RAW half xp (plane 0); zero s16 reads.
// Splits by 128-element half-super-block (n_half = n_in >> 7, so all n_in >= 512 divide evenly for KS <= 4):
// each (ql, qh) ushort is loaded ONCE and unpacked to both low (hi=0) and high (hi=1) 16-elem sub-blocks
// using the exact FP16 0x6400 bit-trick (1024.0h + q - 1056.0h = q - 32 for q in 0..63).
template <int RT, int SG, int KS>
kernel void gemv16_mma_q6k(device const uchar* W [[buffer(0)]], device const half* xp [[buffer(1)]],
                           device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                           constant GemvArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    (void)s16;
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint n_half = a.n_in >> 7;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint h0 = (KS > 1) ? (n_half * ks / uint(KS)) : 0u;
    const uint h1 = (rt0 < nrt_total) ? ((KS > 1) ? (n_half * (ks + 1u) / uint(KS)) : n_half) : h0;

    device const uchar* wp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint grow = min((rt0 + uint(r)) * 8u + fm, a.n_out - 1u);
        wp[r] = W + ulong(grow) * a.row_bytes;
    }

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const half* xp0 = xp + ulong(t_base) * a.x_stride;
    device const half* xp1 = xp + ulong(t_base + 8u) * a.x_stride;

    for (uint h = h0; h < h1; ++h) {
        const uint sb = h >> 1;
        const uint n = h & 1u;
        const uint base_x = h * 128u;
        float dv[RT];
        device const uchar* blk_r[RT];
        for (int r = 0; r < RT; ++r) {
            blk_r[r] = wp[r] + sb * 210u;
            dv[r] = rdh(blk_r[r] + 208u);
        }

        for (uint pm = 0u; pm < 4u; ++pm) {
            const uint p = pm >> 1;
            const uint m = pm & 1u;
            const uint sh0 = 2u * p;
            const uint sh1 = sh0 + 4u;
            const uint off_x = base_x + 32u * p + 16u * m;
            const uint sc_lo_idx = 8u * n + 2u * p + m;
            const uint sc_hi_idx = sc_lo_idx + 4u;
            const uint ql_off = 64u * n + 32u * p + 16u * m + fn;
            const uint qh_off = 128u + 32u * n + 16u * m + fn;

            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, xp0 + off_x + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B1, xp0 + off_x + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B2, xp0 + off_x + 64u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B3, xp0 + off_x + 72u, a.x_stride, ulong2(0, 0), true);

            for (int r = 0; r < RT; ++r) {
                device const uchar* blk = blk_r[r];
                device const char* scs = (device const char*)(blk + 192u);
                const float ds_lo = dv[r] * float(scs[sc_lo_idx]);
                const float ds_hi = dv[r] * float(scs[sc_hi_idx]);

                const ushort qv0 = *(device const ushort*)(blk + ql_off);
                const ushort hv0 = *(device const ushort*)(blk + qh_off);
                const ushort qv1 = *(device const ushort*)(blk + ql_off + 8u);
                const ushort hv1 = *(device const ushort*)(blk + qh_off + 8u);

                simdgroup_half8x8 A0, A1;
                {
                    const ushort p0 = (qv0 & 0x0F0Fu) | (((hv0 >> sh0) & 0x0303u) << 4);
                    const ushort p1 = (qv1 & 0x0F0Fu) | (((hv1 >> sh0) & 0x0303u) << 4);
                    A0.thread_elements()[0] = as_type<half>(ushort(0x6400u | (p0 & 0xFFu))) - 1056.0h;
                    A0.thread_elements()[1] = as_type<half>(ushort(0x6400u | (p0 >> 8)))    - 1056.0h;
                    A1.thread_elements()[0] = as_type<half>(ushort(0x6400u | (p1 & 0xFFu))) - 1056.0h;
                    A1.thread_elements()[1] = as_type<half>(ushort(0x6400u | (p1 >> 8)))    - 1056.0h;
                }
                simdgroup_float8x8 Cl = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(Cl, A0, B0, Cl);
                simdgroup_multiply_accumulate(Cl, A1, B1, Cl);
                acc0[r][0] = fma(ds_lo, Cl.thread_elements()[0], acc0[r][0]);
                acc1[r][0] = fma(ds_lo, Cl.thread_elements()[1], acc1[r][0]);
                if (two_tb) {
                    simdgroup_half8x8 T0, T1;
                    simdgroup_load(T0, xp1 + off_x + 0u, a.x_stride, ulong2(0, 0), true);
                    simdgroup_load(T1, xp1 + off_x + 8u, a.x_stride, ulong2(0, 0), true);
                    simdgroup_float8x8 Cl1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(Cl1, A0, T0, Cl1);
                    simdgroup_multiply_accumulate(Cl1, A1, T1, Cl1);
                    acc0[r][1] = fma(ds_lo, Cl1.thread_elements()[0], acc0[r][1]);
                    acc1[r][1] = fma(ds_lo, Cl1.thread_elements()[1], acc1[r][1]);
                }

                {
                    const ushort p0 = ((qv0 >> 4) & 0x0F0Fu) | (((hv0 >> sh1) & 0x0303u) << 4);
                    const ushort p1 = ((qv1 >> 4) & 0x0F0Fu) | (((hv1 >> sh1) & 0x0303u) << 4);
                    A0.thread_elements()[0] = as_type<half>(ushort(0x6400u | (p0 & 0xFFu))) - 1056.0h;
                    A0.thread_elements()[1] = as_type<half>(ushort(0x6400u | (p0 >> 8)))    - 1056.0h;
                    A1.thread_elements()[0] = as_type<half>(ushort(0x6400u | (p1 & 0xFFu))) - 1056.0h;
                    A1.thread_elements()[1] = as_type<half>(ushort(0x6400u | (p1 >> 8)))    - 1056.0h;
                }
                simdgroup_float8x8 Ch = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(Ch, A0, B2, Ch);
                simdgroup_multiply_accumulate(Ch, A1, B3, Ch);
                acc0[r][0] = fma(ds_hi, Ch.thread_elements()[0], acc0[r][0]);
                acc1[r][0] = fma(ds_hi, Ch.thread_elements()[1], acc1[r][0]);
                if (two_tb) {
                    simdgroup_half8x8 T0, T1;
                    simdgroup_load(T0, xp1 + off_x + 64u, a.x_stride, ulong2(0, 0), true);
                    simdgroup_load(T1, xp1 + off_x + 72u, a.x_stride, ulong2(0, 0), true);
                    simdgroup_float8x8 Ch1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(Ch1, A0, T0, Ch1);
                    simdgroup_multiply_accumulate(Ch1, A1, T1, Ch1);
                    acc0[r][1] = fma(ds_hi, Ch1.thread_elements()[0], acc0[r][1]);
                    acc1[r][1] = fma(ds_hi, Ch1.thread_elements()[1], acc1[r][1]);
                }
            }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = acc0[r][0];
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = acc1[r][0];
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = acc0[r][1];
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = acc1[r][1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = acc0[r][0];
            red[base + 32u + lane] = acc1[r][0];
            red[base + 64u + lane] = acc0[r][1];
            red[base + 96u + lane] = acc1[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = v0;
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = v2;
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = v3;
                }
            }
        }
    }
}
#define GVM16Q6K(R, S, K) template [[host_name("gemv16_mma_q6k_" #R "_" #S "_" #K)]] kernel decltype(gemv16_mma_q6k<R, S, K>) gemv16_mma_q6k<R, S, K>;
GVM16Q6K(1, 4, 1) GVM16Q6K(2, 4, 1) GVM16Q6K(1, 4, 2) GVM16Q6K(2, 4, 2) GVM16Q6K(1, 4, 4)
#endif   // STRATA_METAL_F16

// ---- GPU load-time Q8_0 -> fragment-order (uint2 + half) repacking + peak-BW FP32 gemv_fq8 (T = 1..64) -------------
struct RepackQ8Args {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint n_split;   // used by repack_q8_frag2 (rows < n_split from src0, rows >= n_split from src1)
};

// grid = (ceil(n_out / 8), n_in / 32, 1), tg = (32, 1, 1)
kernel void repack_q8_frag(device const uchar* src [[buffer(0)]],
                           device uint2* qw [[buffer(1)]],
                           device half* sc [[buffer(2)]],
                           constant RepackQ8Args& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint rt = tg.x, b = tg.y;
    const uint nb = a.n_in >> 5;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint row = rt * 8u + fm;
    uint2 out = uint2(0u, 0u);
    half d = half(0.0h);
    if (row < a.n_out) {
        device const uchar* blk = src + ulong(row) * a.row_bytes + b * 34u;
        d = as_type<half>(*(device const ushort*)(blk));
        const uint b0 = blk[2u  + fn], b1 = blk[3u  + fn];
        const uint b2 = blk[10u + fn], b3 = blk[11u + fn];
        const uint b4 = blk[18u + fn], b5 = blk[19u + fn];
        const uint b6 = blk[26u + fn], b7 = blk[27u + fn];
        out.x = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out.y = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    }
    const ulong idx = ulong(rt) * nb + b;
    qw[idx * 32u + lane] = out;
    if (fn == 0u) sc[idx * 8u + fm] = d;
}

kernel void repack_q8_frag2(device const uchar* src0 [[buffer(0)]],
                            device const uchar* src1 [[buffer(1)]],
                            device uint2* qw [[buffer(2)]],
                            device half* sc [[buffer(3)]],
                            constant RepackQ8Args& a [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rt = tg.x, b = tg.y;
    const uint nb = a.n_in >> 5;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint row = rt * 8u + fm;
    uint2 out = uint2(0u, 0u);
    half d = half(0.0h);
    if (row < a.n_out) {
        device const uchar* blk = (row < a.n_split)
            ? (src0 + ulong(row) * a.row_bytes + b * 34u)
            : (src1 + ulong(row - a.n_split) * a.row_bytes + b * 34u);
        d = as_type<half>(*(device const ushort*)(blk));
        const uint b0 = blk[2u  + fn], b1 = blk[3u  + fn];
        const uint b2 = blk[10u + fn], b3 = blk[11u + fn];
        const uint b4 = blk[18u + fn], b5 = blk[19u + fn];
        const uint b6 = blk[26u + fn], b7 = blk[27u + fn];
        out.x = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out.y = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    }
    const ulong idx = ulong(rt) * nb + b;
    qw[idx * 32u + lane] = out;
    if (fn == 0u) sc[idx * 8u + fm] = d;
}

// Software-prefetched 256-byte coalesced uint2 fragment-order FP32 simdgroup_float8x8 GEMV (T = 1..64).
// Identical accumulation order for every T = 1..64, zero inner barriers, full FP32 math!
template <int RT, int SG, int KS>
kernel void gemv_fq8(device const uint2* qw [[buffer(0)]], device const half* sc [[buffer(1)]],
                     device const float* xp [[buffer(2)]], device float* y [[buffer(3)]],
                     constant GemvArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(NTOK)) return;
    const uint nt_q = min(16u, uint(NTOK) - t_base);
    const bool two_tb = (NTOK > 8) && (nt_q > 8u);
    const uint nb = a.n_in >> 5;
    const uint nrt_total = (a.n_out + 7u) >> 3;
    const uint ks = (KS > 1) ? (uint(sgi) / uint(RS)) : 0u;
    const uint rs = (KS > 1) ? (uint(sgi) % uint(RS)) : uint(sgi);
    const uint rt0 = (tg.x * uint(RS) + rs) * uint(RT);
#if defined(STRATA_Q4_LITE)
    if ((KS == 1 ? rt0 : tg.x * uint(RS * RT)) >= nrt_total) return;
#else
    if (rt0 >= nrt_total) return;
#endif

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint b0 = (KS > 1) ? (nb * ks / uint(KS)) : 0u;
#if defined(STRATA_Q4_LITE)
    const uint b1 = (rt0 < nrt_total) ? ((KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb) : b0;
#else
    const uint b1 = (KS > 1) ? (nb * (ks + 1u) / uint(KS)) : nb;
#endif

    device const uint2* wp[RT];
    device const half* sp[RT];
    for (int r = 0; r < RT; ++r) {
        const uint rt = min(rt0 + uint(r), nrt_total - 1u);
        wp[r] = qw + (ulong(rt) * nb) * 32u + lane;
        sp[r] = sc + (ulong(rt) * nb) * 8u + fm;
    }

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const float* xp0 = xp + ulong(t_base) * a.x_stride;
    device const float* xp1 = xp + ulong(t_base + 8u) * a.x_stride;

    uint2 wcur[RT];
    half dcur[RT];
    if (b0 < b1) {
        for (int r = 0; r < RT; ++r) { wcur[r] = wp[r][b0 * 32u]; dcur[r] = sp[r][b0 * 8u]; }
    }
    for (uint b = b0; b < b1; ++b) {
        uint2 wn[RT];
        half dn[RT];
        const bool more = b + 1u < b1;
        if (more) {
            for (int r = 0; r < RT; ++r) { wn[r] = wp[r][(b + 1u) * 32u]; dn[r] = sp[r][(b + 1u) * 8u]; }
        }
        simdgroup_float8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        simdgroup_float8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, a.x_stride, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, a.x_stride, ulong2(0, 0), true);
        }
        for (int r = 0; r < RT; ++r) {
            const char4 c0 = as_type<char4>(wcur[r].x);
            const char4 c1 = as_type<char4>(wcur[r].y);
            simdgroup_float8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = float(c0.x); A0.thread_elements()[1] = float(c0.y);
            A1.thread_elements()[0] = float(c0.z); A1.thread_elements()[1] = float(c0.w);
            A2.thread_elements()[0] = float(c1.x); A2.thread_elements()[1] = float(c1.y);
            A3.thread_elements()[0] = float(c1.z); A3.thread_elements()[1] = float(c1.w);
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            const float d = float(dcur[r]);
            acc0[r][0] = fma(d, C.thread_elements()[0], acc0[r][0]);
            acc1[r][0] = fma(d, C.thread_elements()[1], acc1[r][0]);
            if (two_tb) {
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C1, A0, B4, C1);
                simdgroup_multiply_accumulate(C1, A1, B5, C1);
                simdgroup_multiply_accumulate(C1, A2, B6, C1);
                simdgroup_multiply_accumulate(C1, A3, B7, C1);
                acc0[r][1] = fma(d, C1.thread_elements()[0], acc0[r][1]);
                acc1[r][1] = fma(d, C1.thread_elements()[1], acc1[r][1]);
            }
        }
        if (more) {
            for (int r = 0; r < RT; ++r) { wcur[r] = wn[r]; dcur[r] = dn[r]; }
        }
    }

    if (KS == 1) {
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (row < a.n_out) {
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = acc0[r][0];
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = acc1[r][0];
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = acc0[r][1];
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = acc1[r][1];
                }
            }
        }
    } else {
        threadgroup float red[KS > 1 ? KS * RS * RT * 4 * 32 : 1];
        for (int r = 0; r < RT; ++r) {
            const uint base = ((ks * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
            red[base + 0u  + lane] = acc0[r][0];
            red[base + 32u + lane] = acc1[r][0];
            red[base + 64u + lane] = acc0[r][1];
            red[base + 96u + lane] = acc1[r][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u) {
            for (int r = 0; r < RT; ++r) {
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (row >= a.n_out) continue;
                float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                for (uint k = 0; k < uint(KS); ++k) {
                    const uint base = ((k * uint(RS) + rs) * uint(RT) + uint(r)) * 128u;
                    v0 += red[base + 0u  + lane];
                    v1 += red[base + 32u + lane];
                    if (two_tb) {
                        v2 += red[base + 64u + lane];
                        v3 += red[base + 96u + lane];
                    }
                }
                if (t_base + fn < uint(NTOK))      y[ulong(t_base + fn) * a.y_stride + row]      = v0;
                if (t_base + fn + 1u < uint(NTOK)) y[ulong(t_base + fn + 1u) * a.y_stride + row] = v1;
                if (two_tb) {
                    if (t_base + 8u + fn < uint(NTOK))      y[ulong(t_base + 8u + fn) * a.y_stride + row]      = v2;
                    if (t_base + 8u + fn + 1u < uint(NTOK)) y[ulong(t_base + 8u + fn + 1u) * a.y_stride + row] = v3;
                }
            }
        }
    }
}
#define GVFQ8(R, S, K) template [[host_name("gemv_fq8_" #R "_" #S "_" #K)]] kernel decltype(gemv_fq8<R, S, K>) gemv_fq8<R, S, K>;
GVFQ8(1, 4, 1) GVFQ8(1, 4, 2) GVFQ8(2, 4, 1) GVFQ8(1, 4, 4) GVFQ8(1, 8, 4) GVFQ8(1, 8, 8)

#ifdef STRATA_METAL_F16
// TG-staged x (non-MMA half2 FMA) on native Q8_0: 100% coalesced 34B block reads, single half2 chain per (r,t)
template <int LPR, int NR, int SG>
kernel void gemv16_x_q8(device const uchar* W [[buffer(0)]], device const half* xp [[buffer(1)]],
                        device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]],
                        constant GemvArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    (void)s16;
    constexpr int RG = 32 / LPR;
    const int li = lane % LPR;
    const int row0 = (int(tg.x) * SG + sg) * RG * NR + (lane / LPR) * NR;
    const int U = int(a.n_in) / 32;
    float acc[NR][GEMV_MAXT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;

    // Stage LPR blocks (LPR * 32 halves) per token into threadgroup memory: for LPR=8, 256*8*2 = 4 KiB; LPR=16, 8 KiB
    constexpr int BCHUNK = LPR;
    constexpr int KCHUNK = BCHUNK * 32;
    threadgroup half xt[GEMV_MAXT * KCHUNK];

    for (int u0 = 0; u0 < U; u0 += BCHUNK) {
        const int k0 = u0 * 32;
        for (int t = 0; t < NTOK; ++t) {
            device const half4* src = (device const half4*)(xp + ulong(t) * a.x_stride + k0);
            threadgroup half4* dst = (threadgroup half4*)(xt + t * KCHUNK);
            for (int i = tid; i < KCHUNK / 4; i += SG * 32) dst[i] = src[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int u = u0 + li;
        if (u < U) {
            for (int r = 0; r < NR; ++r) {
                device const uchar* b = rp[r] + 34 * u;
                const float scale = rdh(b);
                device const packed_ushort4* p = (device const packed_ushort4*)(b + 2);
                half2 s[GEMV_MAXT];
                for (int t = 0; t < NTOK; ++t) s[t] = half2(0.0h);
                for (int v = 0; v < 4; ++v) {
                    const ushort4 w = ushort4(p[v]);
                    const half2 q0 = half2(half(as_type<char>(uchar(w.x & 255u))), half(as_type<char>(uchar(w.x >> 8))));
                    const half2 q1 = half2(half(as_type<char>(uchar(w.y & 255u))), half(as_type<char>(uchar(w.y >> 8))));
                    const half2 q2 = half2(half(as_type<char>(uchar(w.z & 255u))), half(as_type<char>(uchar(w.z >> 8))));
                    const half2 q3 = half2(half(as_type<char>(uchar(w.w & 255u))), half(as_type<char>(uchar(w.w >> 8))));
                    for (int t = 0; t < NTOK; ++t) {
                        threadgroup const half4* x4 = (threadgroup const half4*)(xt + t * KCHUNK + li * 32 + 8 * v);
                        const half4 xa = x4[0], xb = x4[1];
                        s[t] = fma(q0, xa.xy, s[t]);
                        s[t] = fma(q1, xa.zw, s[t]);
                        s[t] = fma(q2, xb.xy, s[t]);
                        s[t] = fma(q3, xb.zw, s[t]);
                    }
                }
                for (int t = 0; t < NTOK; ++t) acc[r][t] += scale * float(s[t].x + s[t].y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (li == 0 && row0 + r < int(a.n_out)) y[ulong(t) * a.y_stride + row0 + r] = v;
        }
}
#define GV16XQ8(L, R, S) template [[host_name("gemv16_x_q8_" #L "_" #R "_" #S)]] kernel decltype(gemv16_x_q8<L, R, S>) gemv16_x_q8<L, R, S>;
GV16XQ8(8, 1, 4) GV16XQ8(8, 2, 4) GV16XQ8(16, 1, 4) GV16XQ8(16, 2, 4)
#endif   // STRATA_METAL_F16
#endif   // STRATA_KQP_METAL_ON
