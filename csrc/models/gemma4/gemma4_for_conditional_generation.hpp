#pragma once

#include "../../layers/linear/linear.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_config.hpp"
#include "gemma4_text.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(infinilm::runtime::Runtime &runtime,
                std::shared_ptr<config::ModelConfig> model_config,
                const engine::distributed::RankInfo &rank_info,
                backends::AttentionBackend attention_backend,
                const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) const;

    const Gemma4TextSpec &text_spec() const { return language_model_->spec(); }

private:
    std::shared_ptr<Gemma4TextModel> language_model_;
};

template <typename BackboneT>
class Gemma4CausalLMBase : public InfinilmModel {
public:
    Gemma4CausalLMBase(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<config::ModelConfig> model_config,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) override;

protected:
    std::shared_ptr<BackboneT> model_;
    std::shared_ptr<layers::linear::ReplicatedLinear> lm_head_;
    double final_logit_softcapping_{0.0};
    infinilm::runtime::Tensor softcap_tensor_;
    infinilm::runtime::Tensor inv_softcap_tensor_;
    infinilm::runtime::Tensor last_token_shift_;
};

using Gemma4ForConditionalGeneration = Gemma4CausalLMBase<Gemma4Model>;
using Gemma4ForCausalLM = Gemma4CausalLMBase<Gemma4TextModel>;

} // namespace infinilm::models::gemma4
