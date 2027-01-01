#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"
#include "gemma4_rope.hpp"
#include <memory>
#include <unordered_map>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4MLP : public infinilm::weights::ModelWeights {
public:
    Gemma4MLP(infinilm::runtime::Runtime &runtime,
              size_t hidden_size,
              size_t intermediate_size,
              const std::string &hidden_activation,
              infinilm::runtime::DataType dtype,
              const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x) const;

private:
    std::string gelu_approx_{"tanh"};
    std::shared_ptr<layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<layers::linear::RowParallelLinear> down_proj_;
};

class Gemma4Router : public infinilm::weights::ModelWeights {
public:
    Gemma4Router(infinilm::runtime::Runtime &runtime,
                 size_t hidden_size,
                 size_t num_experts,
                 size_t top_k_experts,
                 double rms_norm_eps,
                 infinilm::runtime::DataType dtype);

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states_2d) const;

    const infinilm::runtime::Tensor &per_expert_scale() const { return per_expert_scale_.tensor(); }

private:
    size_t hidden_size_{0};
    size_t num_experts_{0};
    size_t top_k_experts_{0};
    double rms_norm_eps_{1e-6};
    infinilm::runtime::Tensor root_size_tensor_;
    infinilm::weights::Weight scale_;
    infinilm::weights::Weight per_expert_scale_;
    std::shared_ptr<layers::linear::ReplicatedLinear> proj_;
};

class Gemma4Experts : public infinilm::weights::ModelWeights {
public:
    Gemma4Experts(infinilm::runtime::Runtime &runtime,
                  size_t hidden_size,
                  size_t moe_intermediate_size,
                  size_t num_experts,
                  size_t top_k_experts,
                  const std::string &hidden_activation,
                  infinilm::runtime::DataType dtype,
                  const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states_2d,
                                      const infinilm::runtime::Tensor &top_k_index,
                                      const infinilm::runtime::Tensor &top_k_weights,
                                      const infinilm::runtime::Tensor &per_expert_scale) const;

private:
    size_t hidden_size_{0};
    size_t moe_intermediate_size_{0};
    size_t num_experts_{0};
    size_t top_k_experts_{0};
    size_t local_expert_start_{0};
    size_t local_num_experts_{0};
    size_t tp_size_{1};
    infinicclComm_t communicator_{nullptr};
    std::string gelu_approx_{"tanh"};
    infinilm::weights::Weight gate_up_proj_;
    infinilm::weights::Weight down_proj_;
    std::shared_ptr<std::vector<float>> cached_per_expert_scale_;
};

class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       const Gemma4TextSpec &text_spec,
                       const Gemma4LayerSpec &layer_spec,
                       std::shared_ptr<Gemma4RoPE> rope,
                       infinilm::runtime::DataType dtype,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &per_layer_input,
                                      global_state::ForwardContext &forward_context,
                                      PagedHostMetadata *host_meta = nullptr) const;

private:
    Gemma4LayerSpec layer_spec_;
    size_t hidden_size_per_layer_input_{0};
    std::string gelu_approx_{"tanh"};

    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<Gemma4MLP> mlp_;
    std::shared_ptr<layers::RMSNorm> input_layernorm_;
    std::shared_ptr<layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<layers::RMSNorm> post_feedforward_layernorm_;
    infinilm::weights::Weight layer_scalar_;

    // MoE components (active when enable_moe_block == true)
    bool enable_moe_block_{false};
    std::shared_ptr<Gemma4Router> router_;
    std::shared_ptr<Gemma4Experts> experts_;
    std::shared_ptr<layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<layers::RMSNorm> post_feedforward_layernorm_2_;

    // PLE per-layer residual components
    std::shared_ptr<layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<layers::RMSNorm> post_per_layer_input_norm_;
};

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor embed_tokens(const infinilm::runtime::Tensor &input_ids,
                                           infinilm::runtime::Runtime &runtime) const;

    infinilm::runtime::Tensor compute_per_layer_inputs(const infinilm::runtime::Tensor &input_ids,
                                                       const infinilm::runtime::Tensor &inputs_embeds,
                                                       infinilm::runtime::Runtime &runtime) const;

    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &per_layer_inputs,
                                             const infinilm::runtime::Tensor &positions,
                                             global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward(const InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) const;

    const Gemma4TextSpec &spec() const { return spec_; }

private:
    std::shared_ptr<config::ModelConfig> model_config_;
    Gemma4TextSpec spec_;
    infinilm::runtime::DataType dtype_;
    double embed_scale_{1.0};
    double ple_embed_scale_{1.0};
    double ple_proj_scale_{1.0};
    double ple_combine_scale_{1.0};
    infinilm::runtime::Tensor embed_scale_tensor_;
    infinilm::runtime::Tensor ple_embed_scale_tensor_;
    infinilm::runtime::Tensor ple_proj_scale_tensor_;
    infinilm::runtime::Tensor ple_combine_scale_tensor_;

    std::shared_ptr<layers::Embedding> embed_tokens_;
    std::shared_ptr<layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<layers::RMSNorm> per_layer_projection_norm_;

    std::unordered_map<std::string, std::shared_ptr<Gemma4RoPE>> ropes_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<layers::RMSNorm> norm_;
};

} // namespace infinilm::models::gemma4
