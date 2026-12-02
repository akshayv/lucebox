// Shared GPU cache snapshots for independent-slot/solo differential tests.
#pragma once
#include "qwen4exp_cache.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace qwen4exp_test {
using namespace luce::common;
struct SavedTensor { ggml_tensor * tensor; std::vector<uint8_t> bytes; };
struct SavedCache {
    std::vector<SavedTensor> tensors;
    std::vector<int32_t> ple_prev;
    int indexer_blocks = 0, cur_pos = 0;
};

inline std::vector<ggml_tensor *> state_tensors(Qwen4ExpCache & c) {
    std::vector<ggml_tensor *> out;
    auto add = [&](const std::vector<ggml_tensor *> & v) { out.insert(out.end(), v.begin(), v.end()); };
    add(c.attn_k); add(c.attn_v); add(c.indexer_k); add(c.indexer_raw); add(c.ssm_state);
    add(c.conv_state); add(c.ple_conv_state);
    out.erase(std::remove(out.begin(), out.end(), nullptr), out.end());
    return out;
}
inline SavedCache save_cache(Qwen4ExpCache & c) {
    SavedCache out; out.ple_prev = c.ple_prev; out.indexer_blocks = c.indexer_blocks; out.cur_pos = c.cur_pos;
    for (ggml_tensor * t : state_tensors(c)) {
        SavedTensor v{t, std::vector<uint8_t>(ggml_nbytes(t))};
        ggml_backend_tensor_get(t, v.bytes.data(), 0, v.bytes.size());
        out.tensors.push_back(std::move(v));
    }
    return out;
}
inline void restore_cache(Qwen4ExpCache & c, const SavedCache & in) {
    for (const SavedTensor & v : in.tensors)
        ggml_backend_tensor_set(v.tensor, v.bytes.data(), 0, v.bytes.size());
    c.ple_prev = in.ple_prev; c.indexer_blocks = in.indexer_blocks; c.cur_pos = in.cur_pos;
}
inline bool equal_cache(Qwen4ExpCache & c, const SavedCache & in) {
    if (c.ple_prev != in.ple_prev || c.indexer_blocks != in.indexer_blocks || c.cur_pos != in.cur_pos) return false;
    for (const SavedTensor & v : in.tensors) {
        std::vector<uint8_t> now(v.bytes.size());
        ggml_backend_tensor_get(v.tensor, now.data(), 0, now.size());
        if (now != v.bytes) return false;
    }
    return true;
}

// Poison raw and pooled capacity so the written-row mask is checked exactly,
// including after reset/reuse. Finite (0x3f3f3f3f = 0.747f): stable QSA decode
// scores the masked bucket suffix, which reused caches hold as stale finite keys.
constexpr uint8_t kIndexerPoison = 0x3f;
constexpr uint32_t kIndexerPoisonBits = 0x3f3f3f3fu;
inline void poison_indexer(Qwen4ExpCache & c) {
    for (const auto * tensors : {&c.indexer_raw, &c.indexer_k})
        for (auto * t : *tensors)
            if (t) ggml_backend_tensor_memset(t, kIndexerPoison, 0, ggml_nbytes(t));
}
struct SavedIndexer {
    int blocks;
    std::vector<std::vector<uint8_t>> rows;
};
// Index keys may be F32 or F16 (indexer_k); compare raw elements of the tensor's own type.
inline float indexer_value(const ggml_tensor * t, const uint8_t * p) {
    if (t->type == GGML_TYPE_F16) { ggml_fp16_t h; std::memcpy(&h, p, sizeof(h)); return ggml_fp16_to_fp32(h); }
    float f; std::memcpy(&f, p, sizeof(f)); return f;
}
inline SavedIndexer save_indexer(Qwen4ExpCache & c, int end) {
    SavedIndexer saved{c.indexer_blocks, {}};
    for (const auto * tensors : {&c.indexer_raw, &c.indexer_k}) {
        for (auto * t : *tensors) {
            if (!t) continue;
            const int count = tensors == &c.indexer_raw ? end : c.indexer_blocks;
            saved.rows.emplace_back((size_t) t->nb[1] * count);
            auto & row = saved.rows.back();
            if (!row.empty()) ggml_backend_tensor_get(t, row.data(), 0, row.size());
        }
    }
    return saved;
}
inline bool equal_indexer(Qwen4ExpCache & c, const SavedIndexer & expected, int end) {
    if (c.indexer_blocks != expected.blocks) {
        std::fprintf(stderr, "[indexer] blocks solo=%d actual=%d\n", expected.blocks, c.indexer_blocks);
        return false;
    }
    size_t tensor = 0;
    for (const auto * tensors : {&c.indexer_raw, &c.indexer_k}) {
        for (auto * t : *tensors) {
            if (!t) continue;
            if (tensor >= expected.rows.size()) return false;
            const auto & b = expected.rows[tensor++];
            const size_t count = tensors == &c.indexer_raw ? end : c.indexer_blocks;
            const size_t row_bytes = (size_t) t->nb[1];
            const size_t esize = ggml_type_size(t->type);
            if (b.size() != count * row_bytes) return false;
            std::vector<uint8_t> a(ggml_nbytes(t));
            ggml_backend_tensor_get(t, a.data(), 0, a.size());
            for (size_t i = 0; i < b.size(); i += esize) {
                const float fa = indexer_value(t, &a[i]), fb = indexer_value(t, &b[i]);
                if (!std::isfinite(fa) || !std::isfinite(fb) || std::memcmp(&a[i], &b[i], esize) != 0) {
                    std::fprintf(stderr, "[indexer] tensor=%zu row=%zu col=%zu solo=%g actual=%g\n",
                                 tensor - 1, i / row_bytes, (i % row_bytes) / esize, fb, fa);
                    return false;
                }
            }
            // indexer_k's last row is the stable decode graph's permanent scratch row.
            const size_t checked = tensors == &c.indexer_k ? a.size() - row_bytes : a.size();
            for (size_t i = b.size(); i < checked; ++i) {
                if (a[i] != kIndexerPoison) { // no writes outside the solo prefix
                    std::fprintf(stderr, "[indexer] tensor=%zu write outside prefix row=%zu (end=%d blocks=%d)\n",
                                 tensor - 1, i / row_bytes, end, c.indexer_blocks);
                    return false;
                }
            }
        }
    }
    std::printf("[indexer] end=%d blocks=%d exact=1\n", end, c.indexer_blocks);
    return tensor == expected.rows.size();
}
} // namespace qwen4exp_test
