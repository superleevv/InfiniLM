#pragma once

#include "../../config/model_config.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infinilm::models::gemma4 {

struct Gemma4RopeSpec {
    std::string rope_type{"default"};
    double rope_theta{10000.0};
    double partial_rotary_factor{1.0};
    double factor{1.0};
    size_t head_dim{256};
};

struct Gemma4LayerSpec {
    size_t layer_idx{0};
    std::string layer_type{"sliding_attention"};
    bool is_sliding{true};
    size_t head_dim{256};
    size_t num_kv_heads{1};
    size_t intermediate_size{0};
    bool is_kv_shared{false};
    size_t kv_source_layer_idx{0};
    bool use_k_eq_v{false};
    int64_t sliding_window{-1};
};

struct Gemma4TextSpec {
    size_t vocab_size{262144};
    size_t hidden_size{1536};
    size_t intermediate_size{6144};
    size_t num_hidden_layers{35};
    size_t num_attention_heads{8};
    size_t num_key_value_heads{1};
    size_t head_dim{256};
    size_t global_head_dim{512};
    std::optional<size_t> num_global_key_value_heads;
    size_t max_position_embeddings{131072};
    double rms_norm_eps{1e-6};
    bool attention_bias{false};
    bool attention_k_eq_v{false};
    size_t sliding_window{512};
    size_t num_kv_shared_layers{0};
    bool use_double_wide_mlp{false};
    bool tie_word_embeddings{true};
    double final_logit_softcapping{0.0};
    std::string hidden_activation{"gelu_pytorch_tanh"};

    // Per-Layer Embeddings (PLE)
    size_t hidden_size_per_layer_input{0};
    size_t vocab_size_per_layer_input{262144};

    // MoE (parsed now for Stage 2)
    bool enable_moe_block{false};
    size_t num_experts{0};
    size_t top_k_experts{0};
    size_t moe_intermediate_size{0};

    std::vector<Gemma4LayerSpec> layers;
    std::unordered_map<std::string, Gemma4RopeSpec> rope_by_layer_type;
};

Gemma4TextSpec parse_gemma4_text_spec(const std::shared_ptr<infinilm::config::ModelConfig> &model_config);

std::shared_ptr<infinilm::config::ModelConfig> prepare_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4

#include <cstring>

namespace infinilm::models::gemma4 {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = 1u << (shift - 1);
        uint32_t lsb = (mant >> shift) & 1u;
        return static_cast<uint16_t>(sign | ((mant + half - 1u + lsb) >> shift));
    }
    if (exp >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((mant + 0x0FFFu + lsb) >> 13);
    return static_cast<uint16_t>(sign | rounded);
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace infinilm::models::gemma4
