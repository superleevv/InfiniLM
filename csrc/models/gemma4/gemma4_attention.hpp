#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_rope.hpp"
#include <memory>
#include <unordered_map>
#include <vector>

namespace infinilm::models::gemma4 {

struct CachedPagedKV {
    infinilm::runtime::Tensor k; // [num_kv_heads, out_len, head_dim]
    infinilm::runtime::Tensor v; // [num_kv_heads, out_len, head_dim]
    size_t kv_start{0};
    size_t kv_len{0};
};

struct PagedHostMetadata {
    std::vector<int32_t> seqlens;
    std::vector<int32_t> block_tables;
    std::vector<int32_t> q_offs;
    size_t max_blocks_per_req{0};
    bool valid{false};
    std::unordered_map<size_t, CachedPagedKV> cached_kv_by_source;
    std::unordered_map<uint64_t, infinilm::runtime::Tensor> cached_attn_masks;
};

class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextSpec &text_spec,
                    const Gemma4LayerSpec &layer_spec,
                    std::shared_ptr<Gemma4RoPE> rope,
                    infinilm::runtime::DataType dtype,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      global_state::ForwardContext &forward_context,
                                      PagedHostMetadata *host_meta = nullptr) const;

    const Gemma4LayerSpec &layer_spec() const { return layer_spec_; }

private:
    infinilm::runtime::Tensor apply_rmsnorm_last_dim_(infinilm::runtime::Runtime &runtime,
                                                      const infinilm::runtime::Tensor &x,
                                                      const infinilm::runtime::Tensor &weight) const;

    infinilm::runtime::Tensor forward_paged_(const infinilm::runtime::Tensor &positions,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             global_state::ForwardContext &forward_context,
                                             PagedHostMetadata *host_meta = nullptr) const;

    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              global_state::ForwardContext &forward_context) const;

    Gemma4LayerSpec layer_spec_;
    size_t hidden_size_{0};
    size_t num_heads_{0};
    size_t num_kv_heads_{0};
    size_t head_dim_{0};
    double rms_norm_eps_{1e-6};
    std::vector<int64_t> window_size_{-1, -1};
    backends::AttentionBackend attention_backend_;
    infinilm::runtime::Device device_;

    std::shared_ptr<Gemma4RoPE> rope_;
    std::shared_ptr<layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<layers::linear::ColumnParallelLinear> k_proj_;
    std::shared_ptr<layers::linear::ColumnParallelLinear> v_proj_;
    std::shared_ptr<layers::linear::RowParallelLinear> o_proj_;

    std::shared_ptr<layers::RMSNorm> q_norm_;
    std::shared_ptr<layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_ones_; // Non-checkpoint unit scale for with_scale=False
};

} // namespace infinilm::models::gemma4
