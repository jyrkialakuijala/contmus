// Fast exact order-D interpolated byte language model per class with exact LOO on training rows.
// Compiled by codelen_bench.py: g++ -O3 -shared -fPIC codelen_core.cpp -o codelen_core.so
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

// Pack context (length d <= 5) + optional next byte into uint64_t.
// Layout: [d: 4 bits][ctx bytes: 8*d bits][next_byte: 8 bits]
inline uint64_t pack_pair(int d, uint64_t ctx, uint8_t b) {
    return (static_cast<uint64_t>(d) << 56) | (ctx << 8) | static_cast<uint64_t>(b);
}
inline uint64_t pack_ctx(int d, uint64_t ctx) {
    return (static_cast<uint64_t>(d) << 56) | ctx;
}

struct ClassLM {
    int max_order = 5;
    std::vector<uint32_t> unigram;          // 256
    uint64_t total_bytes = 0;
    std::unordered_map<uint64_t, uint32_t> pair_cnt;
    std::unordered_map<uint64_t, uint32_t> ctx_cnt;

    explicit ClassLM(int D) : max_order(D), unigram(256, 0) {
        if (D > 0) {
            pair_cnt.reserve(1 << 16);
            ctx_cnt.reserve(1 << 15);
        }
    }

    void add_doc(const uint8_t* data, int len) {
        uint64_t ctx = 0;
        for (int i = 0; i < len; ++i) {
            uint8_t b = data[i];
            unigram[b]++;
            total_bytes++;
            uint64_t mask = 0;
            int lim = i < max_order ? i : max_order;
            for (int d = 1; d <= lim; ++d) {
                mask = (mask << 8) | 0xFFULL;
                uint64_t c = ctx & mask;
                pair_cnt[pack_pair(d, c, b)]++;
                ctx_cnt[pack_ctx(d, c)]++;
            }
            ctx = (ctx << 8) | static_cast<uint64_t>(b);
        }
    }

    // Score document in bits (base-2) for each alpha in alphas[0..n_alpha-1].
    // If is_loo is true, subtract this document's own counts (exact leave-one-out).
    void score_doc(const uint8_t* data, int len, const double* alphas, int n_alpha,
                   bool is_loo, double* out_bits) const {
        std::vector<uint32_t> doc_uni;
        std::unordered_map<uint64_t, uint32_t> doc_pair, doc_ctx;
        if (is_loo) {
            doc_uni.assign(256, 0);
            uint64_t ctx = 0;
            for (int i = 0; i < len; ++i) {
                uint8_t b = data[i];
                doc_uni[b]++;
                uint64_t mask = 0;
                int lim = i < max_order ? i : max_order;
                for (int d = 1; d <= lim; ++d) {
                    mask = (mask << 8) | 0xFFULL;
                    uint64_t c = ctx & mask;
                    doc_pair[pack_pair(d, c, b)]++;
                    doc_ctx[pack_ctx(d, c)]++;
                }
                ctx = (ctx << 8) | static_cast<uint64_t>(b);
            }
        }

        for (int a = 0; a < n_alpha; ++a) out_bits[a] = 0.0;
        double tot0 = static_cast<double>(total_bytes - (is_loo ? static_cast<uint64_t>(len) : 0ULL));
        std::vector<double> p(n_alpha);
        const double inv_ln2 = 1.4426950408889634;

        uint64_t ctx = 0;
        for (int i = 0; i < len; ++i) {
            uint8_t b = data[i];
            double c0 = static_cast<double>(unigram[b] - (is_loo ? doc_uni[b] : 0U));
            double p0 = (c0 + 0.5) / (tot0 + 128.0);
            for (int a = 0; a < n_alpha; ++a) p[a] = p0;

            uint64_t mask = 0;
            int lim = i < max_order ? i : max_order;
            for (int d = 1; d <= lim; ++d) {
                mask = (mask << 8) | 0xFFULL;
                uint64_t c = ctx & mask;
                uint64_t ck = pack_ctx(d, c);
                auto it_n = ctx_cnt.find(ck);
                if (it_n == ctx_cnt.end()) break;  // higher orders also unseen
                uint32_t nc = it_n->second;
                if (is_loo) {
                    auto it_dn = doc_ctx.find(ck);
                    if (it_dn != doc_ctx.end()) nc -= it_dn->second;
                }
                if (nc == 0) break;
                uint64_t pk = pack_pair(d, c, b);
                uint32_t pc = 0;
                auto it_p = pair_cnt.find(pk);
                if (it_p != pair_cnt.end()) {
                    pc = it_p->second;
                    if (is_loo) {
                        auto it_dp = doc_pair.find(pk);
                        if (it_dp != doc_pair.end()) pc -= it_dp->second;
                    }
                }
                double nd = static_cast<double>(nc);
                double pd = static_cast<double>(pc);
                for (int a = 0; a < n_alpha; ++a) {
                    double al = alphas[a];
                    p[a] = (pd + al * p[a]) / (nd + al);
                }
            }
            for (int a = 0; a < n_alpha; ++a) {
                out_bits[a] -= std::log(p[a]) * inv_ln2;
            }
            ctx = (ctx << 8) | static_cast<uint64_t>(b);
        }
    }
};

}  // namespace

extern "C" {

// Compute code lengths (in bits) for training docs (exact LOO) and eval docs under K class LMs.
// buf: concatenated bytes; offsets: len (n_tr + n_ev + 1); y_tr: len n_tr in [0, K-1]
// out_tr: (n_alpha, n_tr, K), out_ev: (n_alpha, n_ev, K)
void codelen_fit_score(
    const uint8_t* buf, const int64_t* offsets,
    int n_tr, int n_ev, const int32_t* y_tr, int K, int max_order,
    const double* alphas, int n_alpha,
    double* out_tr, double* out_ev) {

    std::vector<ClassLM> lms;
    lms.reserve(K);
    for (int k = 0; k < K; ++k) lms.emplace_back(max_order);

    for (int i = 0; i < n_tr; ++i) {
        int len = static_cast<int>(offsets[i + 1] - offsets[i]);
        lms[y_tr[i]].add_doc(buf + offsets[i], len);
    }

    std::vector<double> tmp(n_alpha);
    for (int i = 0; i < n_tr; ++i) {
        int len = static_cast<int>(offsets[i + 1] - offsets[i]);
        const uint8_t* ptr = buf + offsets[i];
        int yi = y_tr[i];
        for (int k = 0; k < K; ++k) {
            lms[k].score_doc(ptr, len, alphas, n_alpha, k == yi, tmp.data());
            for (int a = 0; a < n_alpha; ++a) {
                out_tr[(static_cast<size_t>(a) * n_tr + i) * K + k] = tmp[a];
            }
        }
    }
    for (int i = 0; i < n_ev; ++i) {
        int idx = n_tr + i;
        int len = static_cast<int>(offsets[idx + 1] - offsets[idx]);
        const uint8_t* ptr = buf + offsets[idx];
        for (int k = 0; k < K; ++k) {
            lms[k].score_doc(ptr, len, alphas, n_alpha, false, tmp.data());
            for (int a = 0; a < n_alpha; ++a) {
                out_ev[(static_cast<size_t>(a) * n_ev + i) * K + k] = tmp[a];
            }
        }
    }
}

}  // extern "C"
