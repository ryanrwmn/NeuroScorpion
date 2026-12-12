#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "neuroscorpion_control.hpp"
#include "neuroscorpion_shm_tap.hpp"
#include "neuroscorpion_steering.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace neuroscorpion {

struct TapState {
    ShmTapWriter writer;
    ShmControlReader ctrl_reader;
    ShmSteeringReader steer_reader;
    std::atomic<uint64_t> step{0};
    uint32_t total_layers = 36;
    uint32_t max_layer_seen = 0;
    bool initialized = false;
    std::mutex mu;
    std::unordered_map<uint32_t, std::vector<int32_t>> pending_experts;
    std::vector<float> scratch_f32;
    std::vector<int32_t> scratch_i32;

    static TapState & instance() {
        static TapState st;
        return st;
    }

    void ensure_init(uint32_t total_layers_hint = 36) {
        std::lock_guard<std::mutex> lock(mu);
        if (!initialized) {
            const char * env_layers = std::getenv("NEUROSCORPION_LAYERS");
            uint32_t layers = env_layers ? static_cast<uint32_t>(std::atoi(env_layers)) : total_layers_hint;
            if (layers == 0) layers = 36;
            total_layers = layers;
            initialized = writer.init(layers);
        }
    }
};

inline bool parse_layer_suffix(const char * name, const char * prefix, uint32_t & out_layer) {
    const size_t plen = std::strlen(prefix);
    if (std::strncmp(name, prefix, plen) != 0) return false;
    const char * p = name + plen;
    if (*p < '0' || *p > '9') return false;
    out_layer = static_cast<uint32_t>(std::strtoul(p, nullptr, 10));
    return true;
}

inline bool ggml_eval_tap_callback(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (!t || !t->name[0]) return false;

    uint32_t layer_idx = 0;
    const bool is_l_out = parse_layer_suffix(t->name, "l_out-", layer_idx);
    const bool is_moe_topk = !is_l_out && parse_layer_suffix(t->name, "ffn_moe_topk-", layer_idx);

    if (!is_l_out && !is_moe_topk) {
        return false;
    }

    if (ask) {
        return true;
    }

    TapState & st = TapState::instance();
    st.ensure_init();
    if (!st.initialized) return true;

    std::lock_guard<std::mutex> lock(st.mu);

    if (is_moe_topk && t->type == GGML_TYPE_I32) {
        const size_t n_elem = static_cast<size_t>(t->ne[0]);
        if (n_elem > 0 && n_elem <= 64) {
            st.scratch_i32.resize(n_elem);
            const size_t n_rows = static_cast<size_t>(t->ne[1] > 0 ? t->ne[1] : 1);
            const size_t row_bytes = n_elem * sizeof(int32_t);
            const size_t offset = (n_rows - 1) * static_cast<size_t>(t->nb[1]);
            ggml_backend_tensor_get(t, st.scratch_i32.data(), offset, row_bytes);
            std::vector<int32_t> exps(st.scratch_i32.begin(),
                                      st.scratch_i32.begin() + std::min<size_t>(n_elem, 8));
            st.pending_experts[layer_idx] = std::move(exps);
        }
        return true;
    }

    if (is_l_out && t->type == GGML_TYPE_F32) {
        if (layer_idx == 0) {
            st.step.fetch_add(1, std::memory_order_relaxed);
        }
        if (layer_idx + 1 > st.max_layer_seen) {
            st.max_layer_seen = layer_idx + 1;
        }

        const size_t n_embd = static_cast<size_t>(t->ne[0]);
        const size_t n_tokens = static_cast<size_t>(t->ne[1] > 0 ? t->ne[1] : 1);
        if (n_embd == 0 || n_embd > 65536) return true;

        st.scratch_f32.resize(n_embd);
        const size_t offset = (n_tokens - 1) * static_cast<size_t>(t->nb[1]);
        const size_t nbytes = n_embd * sizeof(float);
        ggml_backend_tensor_get(t, st.scratch_f32.data(), offset, nbytes);

        bool dirty = false;

        // 1. Directional manifold steering: h' = h + alpha * delta[layer]
        if (st.steer_reader.apply(layer_idx, st.scratch_f32.data(), n_embd)) {
            dirty = true;
        }

        // 2. Scalar region gain / bias / clamp (4D Scope sliders)
        const ShmControlBlock * ctrl = st.ctrl_reader.get();
        if (ctrl && __atomic_load_n(&ctrl->enabled, __ATOMIC_ACQUIRE) == 1u) {
            const uint32_t layers = ctrl->total_layers > 0 ? ctrl->total_layers : st.total_layers;
            const uint32_t reg = region_index_for_layer(layer_idx, layers);
            const float gain = ctrl->region_gain[reg];
            const float clamp_lim = ctrl->region_clamp[reg];
            const float bias = ctrl->region_bias[reg];

            if (gain != 1.0f || clamp_lim > 0.0f || bias != 0.0f) {
                for (size_t i = 0; i < n_embd; ++i) {
                    float v = st.scratch_f32[i] * gain + bias;
                    if (clamp_lim > 0.0f) {
                        v = std::clamp(v, -clamp_lim, clamp_lim);
                    }
                    st.scratch_f32[i] = v;
                }
                dirty = true;
            }
        }

        if (dirty) {
            ggml_backend_tensor_set(t, st.scratch_f32.data(), offset, nbytes);
        }

        double sum_sq = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < n_embd; ++i) {
            const float v = st.scratch_f32[i];
            const float av = std::fabs(v);
            if (av > max_abs) max_abs = av;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n_embd)));
        const float norm_energy = std::tanh(rms / 3.5f);

        const int32_t * exp_ptr = nullptr;
        uint32_t n_exp = 0;
        auto it = st.pending_experts.find(layer_idx);
        if (it != st.pending_experts.end() && !it->second.empty()) {
            exp_ptr = it->second.data();
            n_exp = static_cast<uint32_t>(it->second.size());
        }

        st.writer.push(
            st.step.load(std::memory_order_relaxed),
            layer_idx,
            norm_energy,
            max_abs,
            exp_ptr,
            nullptr,
            n_exp
        );
    }

    return true;
}

inline bool is_shm_tap_enabled() {
    const char * env = std::getenv("NEUROSCORPION_SHM_TAP");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

} // namespace neuroscorpion
