#include "gemma4_for_conditional_generation.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include <base/add.h>
#include <base/embedding.h>
#include <base/mul.h>
#include <base/tanh.h>
#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4 {

Gemma4Model::Gemma4Model(infinilm::runtime::Runtime &runtime,
                         std::shared_ptr<config::ModelConfig> model_config,
                         const engine::distributed::RankInfo &rank_info,
                         backends::AttentionBackend attention_backend,
                         const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    language_model_ = this->bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, std::move(model_config), rank_info, attention_backend, ep_config));
}

infinilm::runtime::Tensor Gemma4Model::forward(
    const InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
    return language_model_->forward(input, forward_context);
}

void Gemma4Model::reset_cache(const cache::CacheConfig *cache_config,
                              global_state::ForwardContext &forward_context,
                              backends::AttentionBackend attention_backend,
                              const engine::distributed::RankInfo &rank_info) const {
    language_model_->reset_cache(cache_config, forward_context, attention_backend, rank_info);
}

template <typename BackboneT>
Gemma4CausalLMBase<BackboneT>::Gemma4CausalLMBase(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    int32_t shift_value = -1;
    infinilm::runtime::Tensor shift_host;
    try {
        model_config_ = model_config;
        const auto spec = parse_gemma4_text_spec(model_config_);
        final_logit_softcapping_ = spec.final_logit_softcapping;
        const auto dtype = model_config_->get_dtype();

        model_ = this->bind_child(
            "model",
            std::make_shared<BackboneT>(runtime, model_config_, rank_info, attention_backend, ep_config));
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<layers::linear::ReplicatedLinear>(
                runtime, spec.hidden_size, spec.vocab_size, false, dtype));

        shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);

        if (final_logit_softcapping_ > 0.0) {
            using infinilm::runtime::DataType;
            using infinilm::runtime::Tensor;
            auto make_sc = [&](double val) {
                auto t = Tensor::empty(runtime, {1}, dtype);
                if (dtype == DataType::kFloat32) {
                    float v = static_cast<float>(val);
                    runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
                } else if (dtype == DataType::kBFloat16) {
                    uint16_t v = f32_to_bf16(static_cast<float>(val));
                    runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
                } else if (dtype == DataType::kFloat16) {
                    uint16_t v = f32_to_fp16(static_cast<float>(val));
                    runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
                } else {
                    throw std::invalid_argument("Gemma4 softcap requires floating dtype");
                }
                return t;
            };
            softcap_tensor_ = make_sc(final_logit_softcapping_);
            inv_softcap_tensor_ = make_sc(1.0 / final_logit_softcapping_);
        }

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

template <typename BackboneT>
InfinilmModel::Output Gemma4CausalLMBase<BackboneT>::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);

    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                       && hidden_states->size(0) == 1
                                       && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow({{0, 1, num_requests}});
            auto last_pos = infinilm::runtime::Tensor::empty(runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Config::Automatic(),
                end_offsets, last_token_shift_, last_pos);
            auto packed_hidden = hidden_states->view({hidden_states->size(1), hidden_states->size(2)});
            auto gathered = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Config::Automatic(),
                last_pos, packed_hidden, gathered);
            lm_head_input = gathered->view({1, num_requests, hidden_states->size(2)});
        }
    }

    auto logits = lm_head_->forward(runtime, lm_head_input);
    if (final_logit_softcapping_ > 0.0) {
        auto scaled = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Config::Automatic(),
            logits, inv_softcap_tensor_, scaled);
        auto tanhed = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Tanh>(
            runtime, infini::ops::Config::Automatic(),
            scaled, tanhed);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Config::Automatic(),
            tanhed, softcap_tensor_, logits);
    }

    return {logits, hidden_states};
}

template <typename BackboneT>
void Gemma4CausalLMBase<BackboneT>::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config != nullptr) {
        cache::validate_cache_runtime(forward_context.require_runtime(), rank_info);
    }
    if (cache_config == nullptr) {
        this->cache_config_.reset();
    } else {
        this->cache_config_ = cache_config->unique_copy();
    }
    this->model_->reset_cache(cache_config, forward_context, attention_backend, rank_info);
}

template class Gemma4CausalLMBase<Gemma4Model>;
template class Gemma4CausalLMBase<Gemma4TextModel>;

} // namespace infinilm::models::gemma4

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_text,
    infinilm::models::gemma4::Gemma4ForCausalLM,
    infinilm::models::gemma4::create_gemma4_text_model_config);
} // namespace
