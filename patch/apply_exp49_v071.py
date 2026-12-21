#!/usr/bin/env python3
import os, pathlib, sys

if len(sys.argv) > 1:
    BASE = pathlib.Path(sys.argv[1]).expanduser().resolve()
elif os.environ.get("BASALT_SRC"):
    BASE = pathlib.Path(os.environ["BASALT_SRC"]).expanduser().resolve()
else:
    BASE = pathlib.Path.cwd() / "src"

if not (BASE / "CMakeLists.txt").is_file():
    raise SystemExit(f"Usage: {sys.argv[0]} /path/to/basalt-src  (or set BASALT_SRC)")

def patch(rel: str, old: str, new: str):
    p = BASE / rel
    txt = p.read_text()
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"{rel}: expected 1 match, got {cnt}\n--- OLD ---\n{old}")
    p.write_text(txt.replace(old, new, 1))
    print(f"PATCHED {rel}")

# 1. verify_kernels.hpp
patch(
    "include/basalt/models/qwen4exp/kernels/verify_kernels.hpp",
    "void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,",
    "void lab_route_weight_prune(int32_t* ids, float* weights, int n_entries, int k, int min_k, float eps, bool renorm,\n"
    "                            void* stream, float cum_mass = 0.0f, float rel_eps = 0.0f);\n"
    "void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,"
)

# 2. verify_kernels.cu
patch(
    "src/models/qwen4exp/kernels/verify_kernels.cu",
    "void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,",
    """namespace {
// Lab Invention A: Window-coalesced VRAM MoE tail pruning with renormalization.
__global__ void __launch_bounds__(kResidentPlanMax) lab_route_weight_prune_kernel(
    int32_t* __restrict__ ids, float* __restrict__ w, int n, int k, int min_k, float eps, int renorm,
    float cum_mass, float rel_eps) {
    __shared__ int32_t s_ids[kResidentPlanMax];
    __shared__ float s_w[kResidentPlanMax];
    __shared__ uint8_t s_drop[kResidentPlanMax];
    __shared__ uint8_t s_final[kResidentPlanMax];
    const int tid = threadIdx.x;
    int32_t e = -1;
    float wi = 0.0f;
    bool cand_drop = false;
    const int base = tid - (tid % k);
    if (tid < n) {
        e = ids[tid];
        wi = w[tid];
        s_ids[tid] = e;
        s_w[tid] = wi;
    } else {
        s_ids[tid] = -1;
        s_w[tid] = 0.0f;
        s_drop[tid] = 1;
    }
    __syncthreads();
    if (tid < n) {
        int rank = 0;
        float w_max = 0.0f;
        float sum_all = 0.0f;
        float cum_above = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float wj = s_w[base + j];
            sum_all += wj;
            if (wj > w_max) w_max = wj;
            const bool higher = (wj > wi) || (wj == wi && base + j < tid);
            if (higher) {
                ++rank;
                cum_above += wj;
            }
        }
        const bool ok_eps = (eps >= 1.0f) || (wi < eps);
        const bool ok_mass = (cum_mass <= 0.0f) || (sum_all > 1e-9f && cum_above >= cum_mass * sum_all);
        const bool ok_rel = (rel_eps <= 0.0f) || (w_max > 1e-9f && wi < rel_eps * w_max);
        cand_drop = (e >= 0) && (rank >= min_k) && ok_eps && ok_mass && ok_rel;
        s_drop[tid] = cand_drop ? 1 : 0;
    }
    __syncthreads();
    if (cand_drop) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == e && s_drop[j] == 0) {
                cand_drop = false;
                break;
            }
        }
    }
    if (tid < n) s_final[tid] = cand_drop ? 1 : 0;
    __syncthreads();
    if (tid < n) {
        if (cand_drop) {
            ids[tid] = -1;
            w[tid] = 0.0f;
        } else if (renorm) {
            float sum_orig = 0.0f;
            float sum_kept = 0.0f;
            bool any_drop = false;
            for (int j = 0; j < k; ++j) {
                const float wj = s_w[base + j];
                sum_orig += wj;
                if (s_final[base + j] == 0) sum_kept += wj;
                else any_drop = true;
            }
            if (any_drop && sum_kept > 1e-9f) {
                w[tid] = wi * (sum_orig / sum_kept);
            }
        }
    }
}
}  // namespace

void lab_route_weight_prune(int32_t* ids, float* weights, int n_entries, int k, int min_k, float eps, bool renorm,
                            void* stream, float cum_mass, float rel_eps) {
    if (eps <= 0.0f || min_k < 1 || min_k >= k || n_entries < 1 || n_entries > kResidentPlanMax || k < 1) return;
    const int threads = n_entries <= 128 ? 128 : (n_entries <= 256 ? 256 : kResidentPlanMax);
    lab_route_weight_prune_kernel<<<1, threads, 0, (cudaStream_t) stream>>>(
        ids, weights, n_entries, k, min_k, eps, renorm ? 1 : 0, cum_mass, rel_eps);
    check("lab_route_weight_prune");
}

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,"""
)

# 3. resident_plan.cuh
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    "        if (eid < 0 || eid >= n_expert || res[eid] < 0) atomicOr(&s_bad, 1);",
    "        if (eid != -1 && (eid < 0 || eid >= n_expert || res[eid] < 0)) atomicOr(&s_bad, 1);"
)
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    """            const int x = j < n ? s_ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, j < n);   // the lanes of x: ten ballots (match.any is slow)
#pragma unroll
            for (int bit = 0; bit < 10; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
                same &= (x >> bit) & 1 ? set : ~set;
            }
            if (j < n) {
                const int base = s_cnt[x], r = base + __popc(same & ((1u << tid) - 1u));
                s_rank[j] = (uint16_t) r;
                if (r == 0) s_first[x] = j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s_cnt[x] = base + __popc(same);
            }""",
    """            const int x = j < n ? s_ids[j] : -1;
            const bool valid = j < n && x >= 0;
            unsigned same = __ballot_sync(0xffffffffu, valid);   // the lanes of x: ten ballots (match.any is slow)
#pragma unroll
            for (int bit = 0; bit < 10; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
                same &= (x >> bit) & 1 ? set : ~set;
            }
            if (valid) {
                const int base = s_cnt[x], r = base + __popc(same & ((1u << tid) - 1u));
                s_rank[j] = (uint16_t) r;
                if (r == 0) s_first[x] = j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s_cnt[x] = base + __popc(same);
            }"""
)
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    "    __shared__ int s_groups;",
    "    __shared__ int s_groups, s_total_ent;"
)
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    "            if (j < n && s_first[s_ids[j]] == j) {",
    "            if (j < n && s_ids[j] >= 0 && s_first[s_ids[j]] == j) {"
)
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    "            if (lane == 31) s_groups = g;",
    "            if (lane == 31) { s_groups = g; s_total_ent = en; }"
)
patch(
    "src/models/qwen4exp/kernels/resident_plan.cuh",
    """    for (int j = tid; j < n; j += kResidentPlanMax) {
        const int at = s_ent[s_ids[j]] + s_rank[j];
        dst[at] = j;
        tok[at] = j / k;
    }
    if (tid == 0) {
        const int groups = s_groups;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;""",
    """    for (int j = tid; j < n; j += kResidentPlanMax) {
        if (s_ids[j] >= 0) {
            const int at = s_ent[s_ids[j]] + s_rank[j];
            dst[at] = j;
            tok[at] = j / k;
        }
    }
    if (tid == 0) {
        const int groups = s_groups;
        const int total_ent = s_total_ent;
        start[groups] = total_ent;
        start2[0] = total_ent;
        counts[0] = groups;
        counts[1] = total_ent;
        counts[2] = 0;"""
)

# 4. record_layer.cpp (disable route_planned when pruning is active on this layer, then call lab_route_weight_prune)
patch(
    "src/models/qwen4exp/decode/verify/record_layer.cpp",
    "    const bool route_planned = !routed && router_multi && !dm && v_.ar_on() && n * (int) K <= kRoutePlanMax;",
    """    static const float lab_prune_eps_cfg = []() {
        const char* s = std::getenv("BASALT_LAB_MOE_PRUNE_EPS");
        return (s && *s) ? std::strtof(s, nullptr) : 0.0f;
    }();
    static const int lab_prune_lmin_cfg = []() {
        const char* s = std::getenv("BASALT_LAB_MOE_LAYER_MIN");
        return (s && *s) ? std::atoi(s) : 0;
    }();
    static const int lab_prune_lmax_cfg = []() {
        const char* s = std::getenv("BASALT_LAB_MOE_LAYER_MAX");
        return (s && *s) ? std::atoi(s) : 9999;
    }();
    const bool lab_prune_layer = lab_prune_eps_cfg > 0.0f && (int) l >= lab_prune_lmin_cfg && (int) l <= lab_prune_lmax_cfg;
    const bool route_planned = !lab_prune_layer && !routed && router_multi && !dm && v_.ar_on() && n * (int) K <= kRoutePlanMax;"""
)
patch(
    "src/models/qwen4exp/decode/verify/record_layer.cpp",
    "        if (v_.route_tail_skip_ > 0)   // then drop the tail experts no GPU holds\n"
    "            route_tail_skip(v_.ids_, v_.w_, held, n * (int) K, (int) K, v_.route_tail_skip_, (int) g.n_expert,\n"
    "                            v_.dm_->route_counts, cs);\n"
    "    }",
    """        if (v_.route_tail_skip_ > 0)   // then drop the tail experts no GPU holds
            route_tail_skip(v_.ids_, v_.w_, held, n * (int) K, (int) K, v_.route_tail_skip_, (int) g.n_expert,
                            v_.dm_->route_counts, cs);
    }
    {
        static const int lab_prune_min_k = []() {
            const char* s = std::getenv("BASALT_LAB_MOE_MIN_K");
            return (s && *s) ? std::atoi(s) : 6;
        }();
        static const bool lab_prune_renorm = []() {
            const char* s = std::getenv("BASALT_LAB_MOE_RENORM");
            return !(s && *s && std::atoi(s) == 0);
        }();
        static const float lab_prune_cum = []() {
            const char* s = std::getenv("BASALT_LAB_MOE_CUM_MASS");
            return (s && *s) ? std::strtof(s, nullptr) : 0.0f;
        }();
        static const float lab_prune_rel = []() {
            const char* s = std::getenv("BASALT_LAB_MOE_REL_EPS");
            return (s && *s) ? std::strtof(s, nullptr) : 0.0f;
        }();
        const int lab_prune_cap = dm ? kDmCap : 1024;
        if ((dm || v_.ar_on()) && lab_prune_layer && n * (int) K <= lab_prune_cap) {
            PdlScope plp(false);
            lab_route_weight_prune(v_.ids_, v_.w_, n * (int) K, (int) K, lab_prune_min_k, lab_prune_eps_cfg,
                                   lab_prune_renorm, cs, lab_prune_cum, lab_prune_rel);
        }
    }"""
)

# 5. native_moe.cu
patch(
    "src/models/qwen4exp/kernels/native_moe.cu",
    """    float sum = parts[col] * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        sum += parts[int64_t(expert) * n_embd + col] * weights[expert];
    }""",
    """    float sum = 0.0f;
    for (int expert = 0; expert < k; ++expert) {
        const float we = weights[expert];
        if (we != 0.0f) sum += parts[int64_t(expert) * n_embd + col] * we;
    }"""
)
patch(
    "src/models/qwen4exp/kernels/native_moe.cu",
    """        const int kd = s_kind[j];
        if ((unsigned) kd <= 1u) return __fadd_rn(0.0f, parts[off]);   // CUDA0's own and its staged share""",
    """        const int kd = s_kind[j];
        if (kd == -2) return 0.0f;
        if ((unsigned) kd <= 1u) return __fadd_rn(0.0f, parts[off]);   // CUDA0's own and its staged share"""
)
patch(
    "src/models/qwen4exp/kernels/native_moe.cu",
    """        if ((unsigned) s_kind[j] <= 1u)   // CUDA0's own and its staged share
            v[j] = make_float4(__fadd_rn(0.0f, v[j].x), __fadd_rn(0.0f, v[j].y), __fadd_rn(0.0f, v[j].z),
                               __fadd_rn(0.0f, v[j].w));""",
    """        if (s_kind[j] == -2)
            v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        else if ((unsigned) s_kind[j] <= 1u)   // CUDA0's own and its staged share
            v[j] = make_float4(__fadd_rn(0.0f, v[j].x), __fadd_rn(0.0f, v[j].y), __fadd_rn(0.0f, v[j].z),
                               __fadd_rn(0.0f, v[j].w));"""
)

# 6. hc_fused.cu (CRITICAL v0.7.1 deferred combine on n == 1!)
patch(
    "src/models/qwen4exp/kernels/hc_fused.cu",
    """    float s = cb_mul(p[0], w[0]);
    for (int j = 1; j < a.c_k; ++j) s = cb_fma(p[(size_t) j * N], w[j], s);""",
    """    float s = 0.0f;
    for (int j = 0; j < a.c_k; ++j) {
        const float wj = w[j];
        if (wj != 0.0f) s = cb_fma(p[(size_t) j * N], wj, s);
    }"""
)
patch(
    "src/models/qwen4exp/kernels/hc_fused.cu",
    """    float4 v = *reinterpret_cast<const float4*>(p);
    float w0 = w[0];
    float4 s = make_float4(cb_mul(v.x, w0), cb_mul(v.y, w0), cb_mul(v.z, w0), cb_mul(v.w, w0));
    for (int j = 1; j < a.c_k; ++j) {
        v = *reinterpret_cast<const float4*>(p + (size_t) j * N);
        const float wj = w[j];
        s = make_float4(cb_fma(v.x, wj, s.x), cb_fma(v.y, wj, s.y), cb_fma(v.z, wj, s.z), cb_fma(v.w, wj, s.w));
    }""",
    """    float4 v;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j = 0; j < a.c_k; ++j) {
        const float wj = w[j];
        if (wj != 0.0f) {
            v = *reinterpret_cast<const float4*>(p + (size_t) j * N);
            s = make_float4(cb_fma(v.x, wj, s.x), cb_fma(v.y, wj, s.y), cb_fma(v.z, wj, s.z), cb_fma(v.w, wj, s.w));
        }
    }"""
)

# 7. dec_moe.cuh & dec_moe_kernels.cuh
patch(
    "src/models/qwen4exp/kernels/dec_moe.cuh",
    "        r_kind[tid] = ok ? dm_tier_rows(a, res0, res1, e) : -1;",
    "        r_kind[tid] = ok ? dm_tier_rows(a, res0, res1, e) : (e < 0 ? -2 : -1);"
)
patch(
    "src/models/qwen4exp/kernels/dec_moe.cuh",
    "        if (r_kind[tid] < 0) atomicAdd(&r_cnt[0], 1);",
    "        if (r_kind[tid] == -1) atomicAdd(&r_cnt[0], 1);"
)
patch(
    "src/models/qwen4exp/kernels/dec_moe_kernels.cuh",
    "        s_kind[tid] = ok ? dm_tier(a, e) : -1;",
    "        s_kind[tid] = ok ? dm_tier(a, e) : (e < 0 ? -2 : -1);"
)
patch(
    "src/models/qwen4exp/kernels/dec_moe_kernels.cuh",
    "        if (s_kind[tid] < 0) atomicAdd(&s_ncpu, 1);",
    "        if (s_kind[tid] == -1) atomicAdd(&s_ncpu, 1);"
)

# 8. s2_expert_grouped_body.inc
patch(
    "src/models/qwen4exp/kernels/s2_expert_grouped_body.inc",
    """    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    __syncthreads();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    __syncthreads();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }""",
    """    int first = i, rank = 0, size = 0;
    if (i < n && e >= 0) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && e >= 0 && first == i) ? size : 0;
    __syncthreads();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (e_s[j] >= 0 && first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    __syncthreads();
    if (i < n && e >= 0) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }"""
)

# 9. mtp/forward.cpp
patch(
    "src/models/qwen4exp/decode/mtp/forward.cpp",
    "        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff), grp_ptr_,",
    """        static const int lab_mtp_moe_k = []() {
            const char* s = std::getenv("BASALT_LAB_MTP_MOE_K");
            int v = (s && *s) ? std::atoi(s) : 0;
            return (v >= 1 && v <= 9) ? v : 0;
        }();
        static const bool lab_mtp_moe_renorm = []() {
            const char* s = std::getenv("BASALT_LAB_MTP_MOE_RENORM");
            return !(s && *s && std::atoi(s) == 0);
        }();
        if (lab_mtp_moe_k > 0 && (int) (T * K) <= 128) {
            lab_route_weight_prune(ids_, w_, (int) (T * K), (int) K, lab_mtp_moe_k, 1.0f, lab_mtp_moe_renorm, cs);
        }
        moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff), grp_ptr_,"""
)

print("ALL_PATCHES_APPLIED_CLEANLY")
