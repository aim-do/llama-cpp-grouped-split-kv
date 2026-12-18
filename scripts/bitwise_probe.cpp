// Standalone bitwise `cb_eval` invariance probe (n=1 vs n=5)
// plus multi-slot (0..4) & full-logit verification timing (V_1/3/4/5/8)
// on llama.cpp commit 7bc939427c7bb76d770e90d944790db5bc3eabfd.
//
// Compiles cleanly against BOTH unmodified `stock` and `patched` trees (with
// `-DGGML_CPU_REPACK=OFF` and optionally `REPACK=ON`) with zero custom hooks in ops.cpp.
//
// For a deterministic S_prefix-token prefix on a given GGUF model (e.g. Llama-3.1-8B-Instruct):
//   1. Prefills S_prefix tokens in chunks of 512 with FlashAttention enabled (-fa 1).
//   2. Verifies n=1 repeatability (two back-to-back n=1 decodes at pos = S_prefix -> memcmp == 0).
//   3. Runs node-by-node `cb_eval` bitwise comparison (slot 0) AND all-5-slot (0..4) logit comparison
//      (sequential n=1 vs batched n=5) at:
//        - pos = S_prefix     (mid-block: nek1 = 32256 for both n=1 and n=5 at 32K)
//        - pos = S_prefix+29  (32-pad boundary check)
//        - pos = S_prefix+253 (256-pad boundary: nek1 = 32256 -> 32512 at 32K, slots 0..2 cross!)
//   4. Runs a 25-token greedy rollout comparing step-by-step n=1 vs self-verified n=5 chains.
//   5. Times full-logit (`batch.logits[0..N-1]=1`) V_1, V_3, V_4, V_5, V_8 alongside last-logit-only
//      (`llama-bench -p N` style) N=3,5,8 at pos = S_prefix with cb_eval disabled.
//   6. Dumps raw float32 pos=S_prefix logits next to --out-json for direct patched vs stock diff,
//      and emits structured JSON to --out-json.

#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <utility>
#include <vector>

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20) out += (char) c;
    }
    return out;
}

static long get_peak_rss_kb() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return ru.ru_maxrss; // KiB on Linux
    }
    return -1;
}

static uint64_t fnv1a_64_bytes(const void * data, size_t nbytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static std::string hex_u64(uint64_t v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return std::string(buf);
}

static bool write_f32_file(const std::string & path, const std::vector<float> & v) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t nw = fwrite(v.data(), sizeof(float), v.size(), f);
    fclose(f);
    return nw == v.size();
}

struct Top2Info {
    llama_token top1 = -1;
    llama_token top2 = -1;
    float v1 = -INFINITY;
    float v2 = -INFINITY;
    float margin = 0.0f;
};

static Top2Info compute_top2(const float * logits, int32_t n_vocab) {
    Top2Info r;
    for (int32_t i = 0; i < n_vocab; ++i) {
        float v = logits[i];
        if (v > r.v1) {
            r.v2 = r.v1; r.top2 = r.top1;
            r.v1 = v;    r.top1 = i;
        } else if (v > r.v2) {
            r.v2 = v;    r.top2 = i;
        }
    }
    r.margin = r.v1 - r.v2;
    return r;
}

static int decode_chunked(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, int32_t chunk_sz, bool need_last_logit) {
    llama_batch batch = llama_batch_init(chunk_sz, 0, 1);
    const int32_t N = (int32_t) toks.size();
    for (int32_t off = 0; off < N; off += chunk_sz) {
        const int32_t cnt = std::min(chunk_sz, N - off);
        batch.n_tokens = cnt;
        for (int32_t i = 0; i < cnt; ++i) {
            batch.token[i]     = toks[(size_t) (off + i)];
            batch.pos[i]       = pos0 + off + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (need_last_logit && (off + i == N - 1)) ? 1 : 0;
        }
        int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            return rc;
        }
    }
    llama_batch_free(batch);
    return 0;
}

static int decode_one(llama_context * ctx, llama_token tok, int32_t pos, bool want_logits) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens     = 1;
    batch.token[0]     = tok;
    batch.pos[0]       = pos;
    batch.n_seq_id[0]  = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0]    = want_logits ? 1 : 0;
    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static int decode_batch(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0, bool all_logits) {
    const int32_t n = (int32_t) toks.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i]     = toks[(size_t) i];
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (all_logits || i == n - 1) ? 1 : 0;
    }
    int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

static int decode_chain(llama_context * ctx, const std::vector<llama_token> & toks, int32_t pos0) {
    return decode_batch(ctx, toks, pos0, true);
}

struct CapturedNode {
    int node_order = 0;
    std::string name;
    std::string op;
    int64_t ne[4] = {0, 0, 0, 0};
    std::vector<float> tok0_data;
};

struct ProbeState {
    bool enabled = false;
    bool record_nodes = true;
    int cur_n_tokens = 1;
    int counter = 0;
    int64_t first_fa_nek1 = -1;
    std::vector<CapturedNode> nodes;
};

static bool probe_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = reinterpret_cast<ProbeState *>(user_data);
    if (!st || !st->enabled) {
        return false;
    }
    if (ask) {
        if (!t) return false;
        if (!st->record_nodes) {
            return (t->op == GGML_OP_FLASH_ATTN_EXT && st->first_fa_nek1 < 0);
        }
        if (t->type != GGML_TYPE_F32) return false;
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            return false;
        }
        return true;
    }
    if (!t) return true;
    if (t->op == GGML_OP_FLASH_ATTN_EXT && st->first_fa_nek1 < 0 && t->src[1] != nullptr) {
        st->first_fa_nek1 = t->src[1]->ne[1];
    }
    if (!st->record_nodes) return true;
    if (!t->data || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return true;

    const int nt = st->cur_n_tokens;
    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    if (ne3 != 1) return true;

    std::vector<float> vec;
    const char * base = (const char *) t->data;
    if (nt == 1) {
        const int64_t tot = ne0 * ne1 * ne2;
        if (tot <= 0 || tot > 200000) return true;
        vec.reserve((size_t) tot);
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const float * row = (const float *)(base + (size_t) i2 * t->nb[2] + (size_t) i1 * t->nb[1]);
                for (int64_t i0 = 0; i0 < ne0; ++i0) vec.push_back(row[i0]);
            }
        }
    } else {
        if (ne2 == 1 && ne1 == nt) {
            if (ne0 <= 0 || ne0 > 200000) return true;
            vec.assign((const float *) base, (const float *) base + ne0);
        } else if (ne2 == nt) {
            const int64_t tot = ne0 * ne1;
            if (tot <= 0 || tot > 200000) return true;
            vec.reserve((size_t) tot);
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const float * row = (const float *)(base + (size_t) i1 * t->nb[1]);
                for (int64_t i0 = 0; i0 < ne0; ++i0) vec.push_back(row[i0]);
            }
        } else if (ne1 == nt && ne2 > 1) {
            const int64_t tot = ne0 * ne2;
            if (tot <= 0 || tot > 200000) return true;
            vec.reserve((size_t) tot);
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                const float * row = (const float *)(base + (size_t) i2 * t->nb[2]);
                for (int64_t i0 = 0; i0 < ne0; ++i0) vec.push_back(row[i0]);
            }
        } else {
            return true;
        }
    }

    CapturedNode cn;
    cn.node_order = st->counter++;
    cn.name = t->name[0] ? std::string(t->name) : std::string("unnamed");
    cn.op = ggml_op_name(t->op);
    cn.ne[0] = ne0; cn.ne[1] = ne1; cn.ne[2] = ne2; cn.ne[3] = ne3;
    cn.tok0_data = std::move(vec);
    st->nodes.push_back(std::move(cn));
    return true;
}

struct NodeDiffSummary {
    int node_order = -1;
    std::string name;
    std::string op;
    int64_t ne_n1[3] = {0, 0, 0};
    int64_t ne_n5[3] = {0, 0, 0};
    size_t n_elems = 0;
    float max_abs_diff = 0.0f;
    int first_diff_idx = -1;
    float val_n1 = 0.0f;
    float val_n5 = 0.0f;
};

struct SlotDiffSummary {
    int slot = 0;
    int32_t pos = 0;
    int64_t nek1_n1 = -1;
    int64_t nek1_n5 = -1;
    bool logits_bitwise_equal = true;
    float logits_max_abs_diff = 0.0f;
    bool argmax_equal = true;
    Top2Info n1_top2;
    Top2Info n5_top2;
};

struct ProbeResult {
    std::string label;
    int32_t pos = 0;
    int64_t nek1_n1 = -1;
    int64_t nek1_n5 = -1;
    int total_matched_nodes = 0;
    int bitwise_equal_nodes = 0;
    int diverging_nodes = 0;
    bool found_first_div = false;
    NodeDiffSummary first_div;
    bool found_first_mulmat_div = false;
    NodeDiffSummary first_mulmat_div;
    bool found_first_attn_div = false;
    NodeDiffSummary first_attn_div;
    std::vector<NodeDiffSummary> first_8_divs;
    float logits_max_abs_diff = 0.0f;
    bool logits_bitwise_equal = true;
    Top2Info n1_top2;
    Top2Info n5_top2;
    bool argmax_equal = true;
    std::vector<SlotDiffSummary> all_slots;
    std::vector<float> slot0_n1_logits;
    std::vector<float> slot0_n5_logits;
};

static ProbeResult run_probe(
        const std::string & label,
        llama_context * ctx,
        ProbeState & pstate,
        int32_t n_vocab,
        int32_t pos,
        const std::vector<llama_token> & chain5,
        bool keep_slot0_logits = false) {
    ProbeResult res;
    res.label = label;
    res.pos = pos;
    const size_t n_slots = chain5.size();

    llama_memory_t mem = llama_get_memory(ctx);

    // 1. Run sequential n=1 across ALL slots (0..n_slots-1); capture full nodes on slot 0 and nek1 + logits on every slot
    llama_memory_seq_rm(mem, 0, pos, -1);
    std::vector<CapturedNode> nodes1;
    std::vector<std::vector<float>> lg1_slots(n_slots);
    std::vector<int64_t> nek1_n1_slots(n_slots, -1);
    for (size_t s = 0; s < n_slots; ++s) {
        pstate.nodes.clear();
        pstate.counter = 0;
        pstate.first_fa_nek1 = -1;
        pstate.cur_n_tokens = 1;
        pstate.record_nodes = (s == 0);
        pstate.enabled = true;
        int rc1 = decode_one(ctx, chain5[s], pos + (int32_t) s, true);
        pstate.enabled = false;
        pstate.record_nodes = true;
        if (rc1 != 0) { fprintf(stderr, "Probe n=1 slot=%zu failed rc=%d\n", s, rc1); std::exit(61); }
        nek1_n1_slots[s] = pstate.first_fa_nek1;
        const float * p_lg = llama_get_logits_ith(ctx, 0);
        if (!p_lg) { fprintf(stderr, "Probe n=1 slot=%zu logits NULL\n", s); std::exit(61); }
        lg1_slots[s].assign(p_lg, p_lg + n_vocab);
        if (s == 0) {
            res.nek1_n1 = pstate.first_fa_nek1;
            nodes1 = std::move(pstate.nodes);
        }
    }

    // 2. Restore exact KV and run batched n=5 for chain5[0..4] (all_logits=true)
    llama_memory_seq_rm(mem, 0, pos, -1);
    pstate.nodes.clear();
    pstate.counter = 0;
    pstate.first_fa_nek1 = -1;
    pstate.cur_n_tokens = (int) n_slots;
    pstate.record_nodes = true;
    pstate.enabled = true;
    int rc5 = decode_chain(ctx, chain5, pos);
    pstate.enabled = false;
    if (rc5 != 0) { fprintf(stderr, "Probe n=5 failed rc=%d\n", rc5); std::exit(62); }
    res.nek1_n5 = pstate.first_fa_nek1;
    std::vector<CapturedNode> nodes5 = std::move(pstate.nodes);
    std::vector<std::vector<float>> lg5_slots(n_slots);
    for (size_t s = 0; s < n_slots; ++s) {
        const float * p_lg = llama_get_logits_ith(ctx, (int32_t) s);
        if (!p_lg) { fprintf(stderr, "Probe n=5 slot=%zu logits NULL\n", s); std::exit(62); }
        lg5_slots[s].assign(p_lg, p_lg + n_vocab);
    }

    // Clean KV tail
    llama_memory_seq_rm(mem, 0, pos, -1);

    // 3. Compare logits across ALL slots (0..n_slots-1)
    res.all_slots.reserve(n_slots);
    for (size_t s = 0; s < n_slots; ++s) {
        SlotDiffSummary sd;
        sd.slot = (int) s;
        sd.pos = pos + (int32_t) s;
        sd.nek1_n1 = nek1_n1_slots[s];
        sd.nek1_n5 = res.nek1_n5;
        sd.n1_top2 = compute_top2(lg1_slots[s].data(), n_vocab);
        sd.n5_top2 = compute_top2(lg5_slots[s].data(), n_vocab);
        sd.argmax_equal = (sd.n1_top2.top1 == sd.n5_top2.top1);
        sd.logits_bitwise_equal = (memcmp(lg1_slots[s].data(), lg5_slots[s].data(), sizeof(float) * (size_t) n_vocab) == 0);
        float lmax = 0.0f;
        for (int32_t i = 0; i < n_vocab; ++i) {
            float df = fabsf(lg1_slots[s][(size_t) i] - lg5_slots[s][(size_t) i]);
            if (df > lmax) lmax = df;
        }
        sd.logits_max_abs_diff = lmax;
        res.all_slots.push_back(sd);
    }
    res.n1_top2 = res.all_slots[0].n1_top2;
    res.n5_top2 = res.all_slots[0].n5_top2;
    res.logits_bitwise_equal = res.all_slots[0].logits_bitwise_equal;
    res.logits_max_abs_diff = res.all_slots[0].logits_max_abs_diff;
    res.argmax_equal = res.all_slots[0].argmax_equal;
    if (keep_slot0_logits) {
        res.slot0_n1_logits = std::move(lg1_slots[0]);
        res.slot0_n5_logits = std::move(lg5_slots[0]);
    }

    size_t j5 = 0;
    for (size_t i1 = 0; i1 < nodes1.size(); ++i1) {
        const auto & a = nodes1[i1];
        size_t match_j = nodes5.size();
        for (size_t k = j5; k < nodes5.size(); ++k) {
            if (nodes5[k].name == a.name && nodes5[k].op == a.op && nodes5[k].tok0_data.size() == a.tok0_data.size()) {
                match_j = k;
                break;
            }
        }
        if (match_j == nodes5.size()) continue;
        j5 = match_j + 1;
        const auto & b = nodes5[match_j];
        res.total_matched_nodes++;

        const size_t n_el = a.tok0_data.size();
        if (memcmp(a.tok0_data.data(), b.tok0_data.data(), sizeof(float) * n_el) == 0) {
            res.bitwise_equal_nodes++;
            continue;
        }
        res.diverging_nodes++;
        NodeDiffSummary nd;
        nd.node_order = a.node_order;
        nd.name = a.name;
        nd.op = a.op;
        for (int q = 0; q < 3; ++q) { nd.ne_n1[q] = a.ne[q]; nd.ne_n5[q] = b.ne[q]; }
        nd.n_elems = n_el;
        for (size_t idx = 0; idx < n_el; ++idx) {
            uint32_t u1, u2;
            memcpy(&u1, &a.tok0_data[idx], 4);
            memcpy(&u2, &b.tok0_data[idx], 4);
            if (u1 != u2 && nd.first_diff_idx < 0) {
                nd.first_diff_idx = (int) idx;
                nd.val_n1 = a.tok0_data[idx];
                nd.val_n5 = b.tok0_data[idx];
            }
            float df = fabsf(a.tok0_data[idx] - b.tok0_data[idx]);
            if (df > nd.max_abs_diff) nd.max_abs_diff = df;
        }
        if (!res.found_first_div) { res.found_first_div = true; res.first_div = nd; }
        if (!res.found_first_mulmat_div && nd.op.find("MUL_MAT") != std::string::npos) {
            res.found_first_mulmat_div = true; res.first_mulmat_div = nd;
        }
        if (!res.found_first_attn_div && nd.op.find("FLASH_ATTN") != std::string::npos) {
            res.found_first_attn_div = true; res.first_attn_div = nd;
        }
        if (res.first_8_divs.size() < 8) res.first_8_divs.push_back(nd);
    }

    printf("  [PROBE %s pos=%d nek1=%lld/%lld] matched=%d eq=%d div=%d | first_div=%s(%s max=%.3e) | first_attn=%s(%.3e) | s0_logits_max=%.3e eq=%d\n",
           label.c_str(), pos, (long long) res.nek1_n1, (long long) res.nek1_n5,
           res.total_matched_nodes, res.bitwise_equal_nodes, res.diverging_nodes,
           res.found_first_div ? res.first_div.name.c_str() : "NONE",
           res.found_first_div ? res.first_div.op.c_str() : "NONE",
           res.found_first_div ? res.first_div.max_abs_diff : 0.0f,
           res.found_first_attn_div ? res.first_attn_div.name.c_str() : "NONE",
           res.found_first_attn_div ? res.first_attn_div.max_abs_diff : 0.0f,
           res.logits_max_abs_diff, (int) res.logits_bitwise_equal);
    for (const auto & sd : res.all_slots) {
        printf("    slot=%d pos=%d nek1=%lld/%lld logits_max=%.3e eq=%d argmax_eq=%d (top1=%d/%d margin=%.4f)\n",
               sd.slot, sd.pos, (long long) sd.nek1_n1, (long long) sd.nek1_n5,
               sd.logits_max_abs_diff, (int) sd.logits_bitwise_equal, (int) sd.argmax_equal,
               (int) sd.n1_top2.top1, (int) sd.n5_top2.top1, sd.n1_top2.margin);
    }
    fflush(stdout);
    return res;
}

struct VerifyBenchEntry {
    int n_tokens = 1;
    bool all_logits = true;
    int reps = 1;
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double tok_per_s = 0.0;
    std::vector<double> samples_ms;
};

static std::vector<VerifyBenchEntry> run_full_logit_verify_bench(
        llama_context * ctx,
        ProbeState & pstate,
        int32_t pos0,
        const std::vector<llama_token> & toks8,
        int reps) {
    pstate.enabled = false;
    llama_memory_t mem = llama_get_memory(ctx);
    const std::vector<std::pair<int, bool>> specs = {
        {1, true}, {3, true}, {4, true}, {5, true}, {8, true},
        {3, false}, {5, false}, {8, false},
    };
    std::vector<VerifyBenchEntry> out;
    out.reserve(specs.size());
    for (const auto & sp : specs) {
        const int n = sp.first;
        const bool all_lg = sp.second;
        std::vector<llama_token> sub(toks8.begin(), toks8.begin() + n);
        // 1 warmup pass
        llama_memory_seq_rm(mem, 0, pos0, -1);
        int rc_w = decode_batch(ctx, sub, pos0, all_lg);
        llama_synchronize(ctx);
        if (rc_w != 0) {
            fprintf(stderr, "Verify bench warmup failed n=%d all_logits=%d rc=%d\n", n, (int) all_lg, rc_w);
            std::exit(63);
        }
        VerifyBenchEntry e;
        e.n_tokens = n;
        e.all_logits = all_lg;
        e.reps = reps;
        e.min_ms = 1e30;
        e.max_ms = 0.0;
        double sum_ms = 0.0;
        for (int r = 0; r < reps; ++r) {
            llama_memory_seq_rm(mem, 0, pos0, -1);
            auto t0 = std::chrono::steady_clock::now();
            int rc = decode_batch(ctx, sub, pos0, all_lg);
            llama_synchronize(ctx);
            auto t1 = std::chrono::steady_clock::now();
            if (rc != 0) {
                fprintf(stderr, "Verify bench failed n=%d all_logits=%d r=%d rc=%d\n", n, (int) all_lg, r, rc);
                std::exit(64);
            }
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            e.samples_ms.push_back(ms);
            sum_ms += ms;
            if (ms < e.min_ms) e.min_ms = ms;
            if (ms > e.max_ms) e.max_ms = ms;
        }
        e.mean_ms = sum_ms / (double) reps;
        e.tok_per_s = (e.mean_ms > 0.0) ? ((double) n * 1000.0 / e.mean_ms) : 0.0;
        printf("  [VERIFY_BENCH pos=%d N=%d all_logits=%d reps=%d] mean=%.2f ms (min=%.2f max=%.2f) | %.2f tok/s\n",
               pos0, n, (int) all_lg, reps, e.mean_ms, e.min_ms, e.max_ms, e.tok_per_s);
        fflush(stdout);
        out.push_back(std::move(e));
    }
    llama_memory_seq_rm(mem, 0, pos0, -1);
    return out;
}

static void write_node_diff(FILE * f, const NodeDiffSummary & nd) {
    fprintf(f, "{\"node_order\":%d,\"name\":\"%s\",\"op\":\"%s\",\"ne_n1\":[%lld,%lld,%lld],\"ne_n5\":[%lld,%lld,%lld],\"n_elems\":%zu,\"max_abs_diff\":%.9g,\"first_diff_idx\":%d,\"val_n1\":%.9g,\"val_n5\":%.9g}",
            nd.node_order, json_escape(nd.name).c_str(), json_escape(nd.op).c_str(),
            (long long) nd.ne_n1[0], (long long) nd.ne_n1[1], (long long) nd.ne_n1[2],
            (long long) nd.ne_n5[0], (long long) nd.ne_n5[1], (long long) nd.ne_n5[2],
            nd.n_elems, nd.max_abs_diff, nd.first_diff_idx, nd.val_n1, nd.val_n5);
}

static void write_probe(FILE * f, const ProbeResult & r) {
    fprintf(f, "{\"label\":\"%s\",\"pos\":%d,\"nek1_n1\":%lld,\"nek1_n5\":%lld,\"total_matched_nodes\":%d,\"bitwise_equal_nodes\":%d,\"diverging_nodes\":%d,\"logits_bitwise_equal\":%s,\"logits_max_abs_diff\":%.9g,\"argmax_equal\":%s,\"n1_top1\":%d,\"n1_margin\":%.9g,\"n5_top1\":%d,\"n5_margin\":%.9g",
            json_escape(r.label).c_str(), r.pos, (long long) r.nek1_n1, (long long) r.nek1_n5,
            r.total_matched_nodes, r.bitwise_equal_nodes, r.diverging_nodes,
            r.logits_bitwise_equal ? "true" : "false", r.logits_max_abs_diff,
            r.argmax_equal ? "true" : "false",
            (int) r.n1_top2.top1, r.n1_top2.margin, (int) r.n5_top2.top1, r.n5_top2.margin);
    fprintf(f, ",\"first_div\":");
    if (r.found_first_div) write_node_diff(f, r.first_div); else fprintf(f, "null");
    fprintf(f, ",\"first_mulmat_div\":");
    if (r.found_first_mulmat_div) write_node_diff(f, r.first_mulmat_div); else fprintf(f, "null");
    fprintf(f, ",\"first_attn_div\":");
    if (r.found_first_attn_div) write_node_diff(f, r.first_attn_div); else fprintf(f, "null");
    fprintf(f, ",\"first_8_divs\":[");
    for (size_t i = 0; i < r.first_8_divs.size(); ++i) {
        if (i > 0) fprintf(f, ",");
        write_node_diff(f, r.first_8_divs[i]);
    }
    fprintf(f, "],\"all_slots\":[");
    for (size_t i = 0; i < r.all_slots.size(); ++i) {
        const auto & sd = r.all_slots[i];
        if (i > 0) fprintf(f, ",");
        fprintf(f, "{\"slot\":%d,\"pos\":%d,\"nek1_n1\":%lld,\"nek1_n5\":%lld,\"logits_bitwise_equal\":%s,\"logits_max_abs_diff\":%.9g,\"argmax_equal\":%s,\"n1_top1\":%d,\"n1_margin\":%.9g,\"n5_top1\":%d,\"n5_margin\":%.9g}",
                sd.slot, sd.pos, (long long) sd.nek1_n1, (long long) sd.nek1_n5,
                sd.logits_bitwise_equal ? "true" : "false", sd.logits_max_abs_diff,
                sd.argmax_equal ? "true" : "false",
                (int) sd.n1_top2.top1, sd.n1_top2.margin, (int) sd.n5_top2.top1, sd.n5_top2.margin);
    }
    fprintf(f, "]}");
}

static void write_verify_bench(FILE * f, const std::vector<VerifyBenchEntry> & vb) {
    fprintf(f, "[");
    for (size_t i = 0; i < vb.size(); ++i) {
        const auto & e = vb[i];
        if (i > 0) fprintf(f, ",");
        fprintf(f, "{\"n_tokens\":%d,\"all_logits\":%s,\"reps\":%d,\"mean_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"tok_per_s\":%.4f,\"samples_ms\":[",
                e.n_tokens, e.all_logits ? "true" : "false", e.reps, e.mean_ms, e.min_ms, e.max_ms, e.tok_per_s);
        for (size_t j = 0; j < e.samples_ms.size(); ++j) {
            if (j > 0) fprintf(f, ",");
            fprintf(f, "%.4f", e.samples_ms[j]);
        }
        fprintf(f, "]}");
    }
    fprintf(f, "]");
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string out_json;
    std::string build_tag = "unknown";
    int n_threads = 8;
    int s_prefix = 32000;
    int fa_mode = 1; // 1=enabled, 0=disabled, -1=auto

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--build-tag" && i + 1 < argc) build_tag = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--prefix" && i + 1 < argc) s_prefix = std::atoi(argv[++i]);
        else if (a == "--fa" && i + 1 < argc) fa_mode = std::atoi(argv[++i]);
        else if (a == "--self-test") {
            printf("bitwise_probe self-test OK (build_tag=%s)\n", build_tag.c_str());
            return 0;
        }
    }
    if (model_path.empty() || out_json.empty()) {
        fprintf(stderr, "Usage: %s --model <gguf> --out-json <path> [--build-tag TAG] [--threads 8] [--prefix 32000] [--fa 1]\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 3;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    ProbeState pstate;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) (s_prefix + 512);
    cparams.n_batch           = 512;
    cparams.n_ubatch          = 512;
    cparams.n_threads         = n_threads;
    cparams.n_threads_batch   = n_threads;
    cparams.type_k            = GGML_TYPE_F16;
    cparams.type_v            = GGML_TYPE_F16;
    cparams.flash_attn_type   = (fa_mode > 0) ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                              : (fa_mode == 0) ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                               : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.cb_eval           = probe_cb_eval;
    cparams.cb_eval_user_data = &pstate;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to init context\n");
        return 4;
    }

    // Build a deterministic S_prefix + 40 token sequence by tokenizing clean English text repeatedly.
    const std::string seed_text =
        "The memory bandwidth of modern desktop CPUs limits autoregressive language model decoding at long context lengths. "
        "When grouped-query attention re-reads each key-value head separately for every query head and verification token, "
        "effective DRAM traffic multiplies by G times N, causing both single-token generation and small verification batches "
        "to slow down sharply relative to single-pass tiled execution. ";
    std::vector<llama_token> base_toks(512);
    int n_tok = llama_tokenize(vocab, seed_text.c_str(), (int32_t) seed_text.size(), base_toks.data(), (int32_t) base_toks.size(), true, false);
    if (n_tok < 32) {
        fprintf(stderr, "Tokenization failed: n_tok=%d\n", n_tok);
        return 5;
    }
    base_toks.resize((size_t) n_tok);

    std::vector<llama_token> prefix_toks;
    prefix_toks.reserve((size_t) s_prefix);
    prefix_toks.push_back(base_toks[0]);
    while ((int) prefix_toks.size() < s_prefix) {
        for (size_t i = 1; i < base_toks.size() && (int) prefix_toks.size() < s_prefix; ++i) {
            prefix_toks.push_back(base_toks[i]);
        }
    }

    // Prefill S_prefix tokens
    auto t0 = std::chrono::steady_clock::now();
    int rc_pre = decode_chunked(ctx, prefix_toks, 0, 512, true);
    auto t1 = std::chrono::steady_clock::now();
    double prefill_s = std::chrono::duration<double>(t1 - t0).count();
    if (rc_pre != 0) { fprintf(stderr, "Prefill failed rc=%d\n", rc_pre); return 6; }
    printf("[%s] Prefilled %d tokens in %.2f s\n", build_tag.c_str(), s_prefix, prefill_s);
    fflush(stdout);

    // Generate a deterministic 35-token greedy continuation at n=1 to form realistic chains at pos=s_prefix and pos=s_prefix+29
    const float * lg_pre = llama_get_logits_ith(ctx, -1);
    if (!lg_pre) { fprintf(stderr, "Prefill logits_ith(-1) returned NULL\n"); return 7; }
    llama_token first_tok = compute_top2(lg_pre, n_vocab).top1;
    std::vector<llama_token> cont_n1;
    cont_n1.reserve(35);
    cont_n1.push_back(first_tok);
    for (int step = 0; step < 34; ++step) {
        int rc = decode_one(ctx, cont_n1.back(), s_prefix + step, true);
        if (rc != 0) { fprintf(stderr, "Greedy rollout failed at %d\n", step); return 7; }
        const float * lg_step = llama_get_logits_ith(ctx, 0);
        if (!lg_step) { fprintf(stderr, "Greedy rollout logits_ith(0) NULL at %d\n", step); return 7; }
        cont_n1.push_back(compute_top2(lg_step, n_vocab).top1);
    }

    // 1. Repeatability check at pos = s_prefix (n=1 vs n=1)
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, s_prefix, -1);
    decode_one(ctx, cont_n1[0], s_prefix, true);
    std::vector<float> r1(llama_get_logits_ith(ctx, 0), llama_get_logits_ith(ctx, 0) + n_vocab);
    llama_memory_seq_rm(mem, 0, s_prefix, -1);
    decode_one(ctx, cont_n1[0], s_prefix, true);
    std::vector<float> r2(llama_get_logits_ith(ctx, 0), llama_get_logits_ith(ctx, 0) + n_vocab);
    bool repeat_n1_exact = (memcmp(r1.data(), r2.data(), sizeof(float) * (size_t) n_vocab) == 0);
    llama_memory_seq_rm(mem, 0, s_prefix, -1);

    // 2. Probe A: mid-block at pos = s_prefix (32000: nek1 = 32256 for both n=1 and n=5)
    std::vector<llama_token> chain_a(cont_n1.begin(), cont_n1.begin() + 5);
    ProbeResult probe_mid = run_probe("pos0_midblock", ctx, pstate, n_vocab, s_prefix, chain_a, true);
    const std::string n1_dump_path = out_json + ".n1_logits.f32";
    const std::string n5_dump_path = out_json + ".n5_s0_logits.f32";
    bool dumped_n1 = write_f32_file(n1_dump_path, probe_mid.slot0_n1_logits);
    bool dumped_n5 = write_f32_file(n5_dump_path, probe_mid.slot0_n5_logits);
    std::string n1_fnv1a = hex_u64(fnv1a_64_bytes(probe_mid.slot0_n1_logits.data(), sizeof(float) * probe_mid.slot0_n1_logits.size()));
    std::string n5_fnv1a = hex_u64(fnv1a_64_bytes(probe_mid.slot0_n5_logits.data(), sizeof(float) * probe_mid.slot0_n5_logits.size()));

    // 3. Advance exact 29 tokens so pos = s_prefix + 29 (32029: 32-pad boundary check)
    std::vector<llama_token> bridge29(cont_n1.begin(), cont_n1.begin() + 29);
    int rc_b = decode_chunked(ctx, bridge29, s_prefix, 29, false);
    if (rc_b != 0) { fprintf(stderr, "Bridge29 failed rc=%d\n", rc_b); return 8; }
    std::vector<llama_token> chain_b(cont_n1.begin() + 29, cont_n1.begin() + 34);
    ProbeResult probe_pad32 = run_probe("pos29_padcross32", ctx, pstate, n_vocab, s_prefix + 29, chain_b);

    // 4. Advance to pos = s_prefix + 253 (32253: crosses 32-, 64-, AND 256-token KV alignment boundaries 32256 -> 32512)
    std::vector<llama_token> bridge224;
    bridge224.reserve(224);
    for (int i = 0; i < 224; ++i) {
        bridge224.push_back(base_toks[(size_t) (1 + (i % (base_toks.size() - 1)))]);
    }
    int rc_b2 = decode_chunked(ctx, bridge224, s_prefix + 29, 224, false);
    if (rc_b2 != 0) { fprintf(stderr, "Bridge224 failed rc=%d\n", rc_b2); return 8; }
    ProbeResult probe_pad256 = run_probe("pos253_padcross256", ctx, pstate, n_vocab, s_prefix + 253, chain_b);

    // 5. Multi-step 25-token n=5 self-verify chain check starting at pos = s_prefix
    llama_memory_seq_rm(mem, 0, s_prefix, -1);
    int n5_rollout_exact_toks = 0;
    for (int blk = 0; blk < 5; ++blk) {
        int pos = s_prefix + blk * 5;
        std::vector<llama_token> ch(cont_n1.begin() + blk * 5, cont_n1.begin() + blk * 5 + 5);
        int rc = decode_chain(ctx, ch, pos);
        if (rc != 0) { fprintf(stderr, "Chain rollout failed blk=%d\n", blk); return 9; }
        for (int j = 0; j < 5; ++j) {
            llama_token pred = compute_top2(llama_get_logits_ith(ctx, j), n_vocab).top1;
            if (pred == cont_n1[(size_t) (blk * 5 + j + 1)]) {
                n5_rollout_exact_toks++;
            }
        }
    }

    // 6. Full-logit vs last-logit-only verification timing (V_1, V_3, V_4, V_5, V_8) at pos = s_prefix (cb_eval disabled)
    std::vector<llama_token> toks8(cont_n1.begin(), cont_n1.begin() + 8);
    const int vb_reps = (s_prefix >= 8192) ? 3 : 1;
    std::vector<VerifyBenchEntry> verify_bench = run_full_logit_verify_bench(ctx, pstate, s_prefix, toks8, vb_reps);

    long peak_rss_kb = get_peak_rss_kb();

    FILE * f = fopen(out_json.c_str(), "w");
    if (!f) { fprintf(stderr, "Cannot open %s\n", out_json.c_str()); return 10; }
    fprintf(f, "{\n");
    fprintf(f, "  \"build_tag\": \"%s\",\n", json_escape(build_tag).c_str());
    fprintf(f, "  \"model_path\": \"%s\",\n", json_escape(model_path).c_str());
    fprintf(f, "  \"threads\": %d,\n", n_threads);
    fprintf(f, "  \"s_prefix\": %d,\n", s_prefix);
    fprintf(f, "  \"fa_mode\": %d,\n", fa_mode);
    fprintf(f, "  \"n_vocab\": %d,\n", n_vocab);
    fprintf(f, "  \"prefill_s\": %.3f,\n", prefill_s);
    fprintf(f, "  \"peak_rss_kb\": %ld,\n", peak_rss_kb);
    fprintf(f, "  \"repeat_n1_logits_bitwise_equal\": %s,\n", repeat_n1_exact ? "true" : "false");
    fprintf(f, "  \"n5_rollout_exact_next_tokens\": %d,\n", n5_rollout_exact_toks);
    fprintf(f, "  \"n5_rollout_total_tokens\": 25,\n");
    fprintf(f, "  \"pos0_n1_logits_fnv1a_64\": \"%s\",\n", n1_fnv1a.c_str());
    fprintf(f, "  \"pos0_n5_s0_logits_fnv1a_64\": \"%s\",\n", n5_fnv1a.c_str());
    fprintf(f, "  \"dumped_logits_files\": {\"n1\": %s, \"n5_s0\": %s},\n",
            dumped_n1 ? "true" : "false", dumped_n5 ? "true" : "false");
    fprintf(f, "  \"probes\": [\n    ");
    write_probe(f, probe_mid);
    fprintf(f, ",\n    ");
    write_probe(f, probe_pad32);
    fprintf(f, ",\n    ");
    write_probe(f, probe_pad256);
    fprintf(f, "\n  ],\n");
    fprintf(f, "  \"full_logit_verify_bench\": ");
    write_verify_bench(f, verify_bench);
    fprintf(f, "\n}\n");
    fclose(f);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
