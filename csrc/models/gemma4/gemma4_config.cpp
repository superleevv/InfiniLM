#include "gemma4_config.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace infinilm::models::gemma4 {
namespace {

const nlohmann::json &resolve_text_json(const nlohmann::json &root) {
    if (root.contains("text_config") && root.at("text_config").is_object()) {
        return root.at("text_config");
    }
    return root;
}

template <typename T>
T json_get_or(const nlohmann::json &obj, const char *key, const T &fallback) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return fallback;
    }
    return it->get<T>();
}

} // namespace

Gemma4TextSpec parse_gemma4_text_spec(const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 requires a non-null ModelConfig");
    }
    const nlohmann::json &root = model_config->get_config_json();
    const nlohmann::json &tj = resolve_text_json(root);

    Gemma4TextSpec spec;
    spec.vocab_size = json_get_or<size_t>(tj, "vocab_size", 262144);
    spec.hidden_size = json_get_or<size_t>(tj, "hidden_size", 1536);
    spec.intermediate_size = json_get_or<size_t>(tj, "intermediate_size", 6144);
    spec.num_hidden_layers = json_get_or<size_t>(tj, "num_hidden_layers", 30);
    spec.num_attention_heads = json_get_or<size_t>(tj, "num_attention_heads", 8);
    spec.num_key_value_heads = json_get_or<size_t>(tj, "num_key_value_heads", 1);
    spec.head_dim = json_get_or<size_t>(tj, "head_dim", 256);
    spec.global_head_dim = json_get_or<size_t>(tj, "global_head_dim", 512);
    if (tj.contains("num_global_key_value_heads") && !tj.at("num_global_key_value_heads").is_null()) {
        spec.num_global_key_value_heads = tj.at("num_global_key_value_heads").get<size_t>();
    }
    spec.max_position_embeddings = json_get_or<size_t>(tj, "max_position_embeddings", 131072);
    spec.rms_norm_eps = json_get_or<double>(tj, "rms_norm_eps", 1e-6);
    spec.attention_bias = json_get_or<bool>(tj, "attention_bias", false);
    spec.attention_k_eq_v = json_get_or<bool>(tj, "attention_k_eq_v", false);
    spec.sliding_window = json_get_or<size_t>(tj, "sliding_window", 512);
    spec.num_kv_shared_layers = json_get_or<size_t>(tj, "num_kv_shared_layers", 0);
    spec.use_double_wide_mlp = json_get_or<bool>(tj, "use_double_wide_mlp", false);
    spec.tie_word_embeddings = json_get_or<bool>(tj, "tie_word_embeddings",
                                                 json_get_or<bool>(root, "tie_word_embeddings", true));
    spec.final_logit_softcapping = json_get_or<double>(tj, "final_logit_softcapping", 0.0);
    spec.hidden_activation = json_get_or<std::string>(tj, "hidden_activation", "gelu_pytorch_tanh");

    spec.hidden_size_per_layer_input = json_get_or<size_t>(tj, "hidden_size_per_layer_input", 0);
    spec.vocab_size_per_layer_input = json_get_or<size_t>(tj, "vocab_size_per_layer_input", spec.vocab_size);

    spec.enable_moe_block = json_get_or<bool>(tj, "enable_moe_block", false);
    spec.num_experts = json_get_or<size_t>(tj, "num_experts", 0);
    spec.top_k_experts = json_get_or<size_t>(tj, "top_k_experts", 0);
    spec.moe_intermediate_size = json_get_or<size_t>(
        tj, "moe_intermediate_size", json_get_or<size_t>(tj, "expert_intermediate_size", 0));

    if (spec.hidden_size == 0 || spec.vocab_size == 0 || spec.num_hidden_layers == 0
        || spec.num_attention_heads == 0 || spec.num_key_value_heads == 0 || spec.head_dim == 0) {
        throw std::invalid_argument("Gemma4TextSpec requires positive core dimensions");
    }
    if (spec.num_kv_shared_layers >= spec.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 num_kv_shared_layers must be smaller than num_hidden_layers");
    }
    if (!std::isfinite(spec.rms_norm_eps) || spec.rms_norm_eps <= 0.0) {
        throw std::invalid_argument("Gemma4 requires finite positive rms_norm_eps");
    }

    std::vector<std::string> layer_types;
    if (tj.contains("layer_types") && tj.at("layer_types").is_array()) {
        layer_types = tj.at("layer_types").get<std::vector<std::string>>();
    } else {
        layer_types.reserve(spec.num_hidden_layers);
        for (size_t i = 0; i < spec.num_hidden_layers; ++i) {
            layer_types.push_back(((i + 1) % 6 != 0) ? "sliding_attention" : "full_attention");
        }
        if (!layer_types.empty()) {
            layer_types.back() = "full_attention";
        }
    }
    if (layer_types.size() != spec.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 layer_types length must equal num_hidden_layers");
    }

    const size_t first_kv_shared_layer_idx = spec.num_kv_shared_layers > 0 ? (spec.num_hidden_layers - spec.num_kv_shared_layers)
                                                                           : spec.num_hidden_layers;

    std::unordered_map<std::string, size_t> last_non_shared_by_type;
    for (size_t i = 0; i < first_kv_shared_layer_idx; ++i) {
        last_non_shared_by_type[layer_types[i]] = i;
    }

    spec.layers.resize(spec.num_hidden_layers);
    for (size_t i = 0; i < spec.num_hidden_layers; ++i) {
        Gemma4LayerSpec ls;
        ls.layer_idx = i;
        ls.layer_type = layer_types[i];
        if (ls.layer_type != "sliding_attention" && ls.layer_type != "full_attention") {
            throw std::invalid_argument("Gemma4 unsupported layer_type: " + ls.layer_type);
        }
        ls.is_sliding = (ls.layer_type == "sliding_attention");
        ls.head_dim = ls.is_sliding ? spec.head_dim : spec.global_head_dim;
        ls.use_k_eq_v = spec.attention_k_eq_v && !ls.is_sliding;
        if (!ls.is_sliding && spec.attention_k_eq_v && spec.num_global_key_value_heads.has_value()) {
            ls.num_kv_heads = *spec.num_global_key_value_heads;
        } else {
            ls.num_kv_heads = spec.num_key_value_heads;
        }
        if (ls.num_kv_heads == 0 || spec.num_attention_heads % ls.num_kv_heads != 0) {
            throw std::invalid_argument("Gemma4 invalid GQA head count for layer " + std::to_string(i));
        }

        ls.is_kv_shared = (spec.num_kv_shared_layers > 0 && i >= first_kv_shared_layer_idx);
        if (ls.is_kv_shared) {
            auto it = last_non_shared_by_type.find(ls.layer_type);
            if (it == last_non_shared_by_type.end()) {
                throw std::invalid_argument("Gemma4 shared KV layer has no non-shared source layer of type " + ls.layer_type);
            }
            ls.kv_source_layer_idx = it->second;
        } else {
            ls.kv_source_layer_idx = i;
        }

        const bool double_wide = spec.use_double_wide_mlp && ls.is_kv_shared;
        ls.intermediate_size = spec.intermediate_size * (double_wide ? 2 : 1);
        ls.sliding_window = ls.is_sliding ? static_cast<int64_t>(spec.sliding_window) : -1;
        spec.layers[i] = ls;
    }

    // Parse per-layer-type RoPE specs
    auto parse_rope_entry = [&](const std::string &ltype, size_t hdim, double default_theta,
                                const std::string &default_type, double default_partial) {
        Gemma4RopeSpec rs;
        rs.head_dim = hdim;
        rs.rope_type = default_type;
        rs.rope_theta = default_theta;
        rs.partial_rotary_factor = default_partial;
        rs.factor = 1.0;
        if (tj.contains("rope_parameters") && tj.at("rope_parameters").is_object()
            && tj.at("rope_parameters").contains(ltype)
            && tj.at("rope_parameters").at(ltype).is_object()) {
            const auto &rp = tj.at("rope_parameters").at(ltype);
            rs.rope_type = json_get_or<std::string>(rp, "rope_type", rs.rope_type);
            rs.rope_theta = json_get_or<double>(rp, "rope_theta", rs.rope_theta);
            rs.partial_rotary_factor = json_get_or<double>(rp, "partial_rotary_factor", rs.partial_rotary_factor);
            rs.factor = json_get_or<double>(rp, "factor", 1.0);
        }
        if (!std::isfinite(rs.rope_theta) || rs.rope_theta <= 0.0
            || !std::isfinite(rs.partial_rotary_factor) || rs.partial_rotary_factor <= 0.0 || rs.partial_rotary_factor > 1.0
            || !std::isfinite(rs.factor) || rs.factor <= 0.0) {
            throw std::invalid_argument("Gemma4 invalid rope_parameters for " + ltype);
        }
        spec.rope_by_layer_type[ltype] = rs;
    };

    parse_rope_entry("sliding_attention", spec.head_dim, 10000.0, "default", 1.0);
    parse_rope_entry("full_attention", spec.global_head_dim, 1000000.0, "proportional", 0.25);

    return spec;
}

std::shared_ptr<infinilm::config::ModelConfig> prepare_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 requires configuration");
    }
    nlohmann::json &config_json = model_config->get_config_json();
    if (config_json.contains("text_config") && config_json.at("text_config").is_object()) {
        const nlohmann::json &text_json = config_json.at("text_config");
        for (auto it = text_json.begin(); it != text_json.end(); ++it) {
            if (!config_json.contains(it.key()) || config_json.at(it.key()).is_null()) {
                config_json[it.key()] = it.value();
            }
        }
    }
    if (!config_json.contains("dtype") && config_json.contains("torch_dtype")) {
        config_json["dtype"] = config_json["torch_dtype"];
    }
    if (!config_json.contains("rope_theta")) {
        double theta = 10000.0;
        if (config_json.contains("rope_parameters") && config_json.at("rope_parameters").is_object()) {
            const auto &rp = config_json.at("rope_parameters");
            if (rp.contains("sliding_attention") && rp.at("sliding_attention").is_object()
                && rp.at("sliding_attention").contains("rope_theta")) {
                theta = rp.at("sliding_attention").at("rope_theta").get<double>();
            }
        }
        config_json["rope_theta"] = theta;
    }
    if (!config_json.contains("attention_bias")) {
        config_json["attention_bias"] = false;
    }

    // Validate full text spec upfront before any weight allocations.
    (void)parse_gemma4_text_spec(model_config);
    return model_config;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4") {
        throw std::runtime_error("create_gemma4_model_config: model_type is not gemma4");
    }
    return prepare_gemma4_model_config(std::move(model_config));
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4_text") {
        throw std::runtime_error("create_gemma4_text_model_config: model_type is not gemma4_text");
    }
    return prepare_gemma4_model_config(std::move(model_config));
}

} // namespace infinilm::models::gemma4
