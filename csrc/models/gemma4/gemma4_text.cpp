#include "gemma4_text.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include <base/add.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <cmath>
#include <stdexcept>

namespace infinilm::models::gemma4 {
namespace {

double quantize_scalar_for_dtype(double value, infinilm::runtime::DataType dtype) {
    using infinilm::runtime::DataType;
    if (dtype == DataType::kBFloat16) {
        return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(value))));
    }
    if (dtype == DataType::kFloat16) {
        return static_cast<double>(fp16_to_f32(f32_to_fp16(static_cast<float>(value))));
    }
    return value;
}

infinilm::runtime::Tensor make_scalar_tensor(infinilm::runtime::Runtime &runtime,
                                             double value,
                                             infinilm::runtime::DataType dtype) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Tensor;
    auto t = Tensor::empty(runtime, {1}, dtype);
    if (dtype == DataType::kFloat32) {
        float v = static_cast<float>(value);
        runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
    } else if (dtype == DataType::kBFloat16) {
        uint16_t v = f32_to_bf16(static_cast<float>(value));
        runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
    } else if (dtype == DataType::kFloat16) {
        uint16_t v = f32_to_fp16(static_cast<float>(value));
        runtime.memcpyH2D(t->data(), &v, sizeof(v), false);
    } else {
        throw std::invalid_argument("Gemma4 make_scalar_tensor requires floating dtype");
    }
    return t;
}



infinilm::runtime::Tensor add_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Config::Automatic(),
        a, b, out);
    return out;
}

infinilm::runtime::Tensor mul_tensors(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &a,
                                      const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Config::Automatic(),
        a, b, out);
    return out;
}

infinilm::runtime::Tensor apply_gelu(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &x,
                                     const std::string &approx) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Config::Automatic(),
        x, approx, out);
    return out;
}

void add_into(infinilm::runtime::Runtime &runtime,
              const infinilm::runtime::Tensor &a,
              const infinilm::runtime::Tensor &b,
              infinilm::runtime::Tensor &out) {
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Config::Automatic(),
        a, b, out);
}

void mul_into(infinilm::runtime::Runtime &runtime,
              const infinilm::runtime::Tensor &a,
              const infinilm::runtime::Tensor &b,
              infinilm::runtime::Tensor &out) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Config::Automatic(),
        a, b, out);
}

void gelu_inplace(infinilm::runtime::Runtime &runtime,
                  infinilm::runtime::Tensor &x,
                  const std::string &approx) {
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Config::Automatic(),
        x, approx, x);
}

infinilm::runtime::Tensor apply_rmsnorm_2d(infinilm::runtime::Runtime &runtime,
                                           const infinilm::runtime::Tensor &x,
                                           const layers::RMSNorm &norm) {
    const auto orig_shape = x->shape();
    const size_t dim = orig_shape.back();
    const size_t rows = x->numel() / dim;
    auto flat_in = x->is_contiguous() ? x->view({rows, dim}) : x->contiguous(runtime)->view({rows, dim});
    auto flat_out = infinilm::runtime::Tensor::empty(runtime, {rows, dim}, x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::Config::Automatic(),
        flat_in, norm.weight(), static_cast<float>(norm.eps()), flat_out);
    return flat_out->view(orig_shape);
}

void apply_rmsnorm_2d_inplace(infinilm::runtime::Runtime &runtime,
                              infinilm::runtime::Tensor &x,
                              const layers::RMSNorm &norm) {
    const auto orig_shape = x->shape();
    const size_t dim = orig_shape.back();
    const size_t rows = x->numel() / dim;
    if (!x->is_contiguous()) {
        x = x->contiguous(runtime);
    }
    auto flat = x->view({rows, dim});
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::Config::Automatic(),
        flat, norm.weight(), static_cast<float>(norm.eps()), flat);
}

void apply_fused_add_rmsnorm_2d(infinilm::runtime::Runtime &runtime,
                                infinilm::runtime::Tensor &x,
                                infinilm::runtime::Tensor &residual,
                                const layers::RMSNorm &norm) {
    const auto orig_shape = x->shape();
    const size_t dim = orig_shape.back();
    const size_t rows = x->numel() / dim;
    if (!x->is_contiguous()) {
        x = x->contiguous(runtime);
    }
    if (!residual->is_contiguous()) {
        residual = residual->contiguous(runtime);
    }
    auto x_2d = x->view({rows, dim});
    auto r_2d = residual->view({rows, dim});
    norm.forward_inplace(runtime, x_2d, r_2d);
}

std::string resolve_gelu_approx(const std::string &act) {
    if (act == "gelu_pytorch_tanh" || act == "gelu_new" || act == "gelu_fast") {
        return "tanh";
    }
    return "none";
}

} // namespace

Gemma4MLP::Gemma4MLP(infinilm::runtime::Runtime &runtime,
                     size_t hidden_size,
                     size_t intermediate_size,
                     const std::string &hidden_activation,
                     infinilm::runtime::DataType dtype,
                     const engine::distributed::RankInfo &rank_info)
    : gelu_approx_(resolve_gelu_approx(hidden_activation)) {
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const size_t tp_rank = static_cast<size_t>(rank_info.tp_rank);
    auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) {
        this->bind_weight(n, std::move(p));
    };
    auto no_quant = std::make_shared<infinilm::quantization::NoneQuantization>();
    gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
        runtime, hidden_size, intermediate_size, "gate_proj", "up_proj", register_fn,
        no_quant, false, dtype, rank_info);
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size, hidden_size, false, dtype, tp_rank, tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4MLP::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &x) const {
    auto x_mut = x;
    infinilm::runtime::Tensor gate;
    infinilm::runtime::Tensor up;
    if (x->ndim() == 3 && x->size(0) == 1 && x->size(1) == 1) {
        auto out = gate_up_proj_->forward(runtime, x_mut);
        const size_t total = out->size(2);
        const size_t half = total / 2;
        auto flat = out->view({total});
        gate = flat->narrow({{0, 0, half}})->view({1, 1, half});
        up = flat->narrow({{0, half, half}})->view({1, 1, half});
    } else {
        auto [gate_raw, up_raw] = gate_up_proj_->forward_split(runtime, x_mut);
        gate = gate_raw->is_contiguous() ? gate_raw : gate_raw->contiguous(runtime);
        up = up_raw->is_contiguous() ? up_raw : up_raw->contiguous(runtime);
    }
    gelu_inplace(runtime, gate, gelu_approx_);
    mul_into(runtime, gate, up, gate);
    return down_proj_->forward(runtime, gate);
}

Gemma4DecoderLayer::Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                       const Gemma4TextSpec &text_spec,
                                       const Gemma4LayerSpec &layer_spec,
                                       std::shared_ptr<Gemma4RoPE> rope,
                                       infinilm::runtime::DataType dtype,
                                       const engine::distributed::RankInfo &rank_info,
                                       backends::AttentionBackend attention_backend)
    : layer_spec_(layer_spec),
      hidden_size_per_layer_input_(text_spec.hidden_size_per_layer_input),
      gelu_approx_(resolve_gelu_approx(text_spec.hidden_activation)) {
    const size_t h = text_spec.hidden_size;
    const double eps = text_spec.rms_norm_eps;

    self_attn_ = this->bind_child(
        "self_attn",
        std::make_shared<Gemma4Attention>(runtime, text_spec, layer_spec, std::move(rope),
                                          dtype, rank_info, attention_backend));
    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<Gemma4MLP>(runtime, h, layer_spec.intermediate_size,
                                    text_spec.hidden_activation, dtype, rank_info));

    input_layernorm_ = this->bind_child("input_layernorm", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
    post_attention_layernorm_ = this->bind_child("post_attention_layernorm", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
    pre_feedforward_layernorm_ = this->bind_child("pre_feedforward_layernorm", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
    post_feedforward_layernorm_ = this->bind_child("post_feedforward_layernorm", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));

    layer_scalar_ = infinilm::weights::Weight(runtime, {1}, dtype);
    this->bind_weight("layer_scalar", layer_scalar_);

    if (hidden_size_per_layer_input_ > 0) {
        per_layer_input_gate_ = this->bind_child(
            "per_layer_input_gate",
            std::make_shared<layers::linear::ReplicatedLinear>(runtime, h, hidden_size_per_layer_input_, false, dtype));
        per_layer_projection_ = this->bind_child(
            "per_layer_projection",
            std::make_shared<layers::linear::ReplicatedLinear>(runtime, hidden_size_per_layer_input_, h, false, dtype));
        post_per_layer_input_norm_ = this->bind_child(
            "post_per_layer_input_norm",
            std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
    }
}

infinilm::runtime::Tensor Gemma4DecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    global_state::ForwardContext &forward_context,
    PagedHostMetadata *host_meta) const {
    auto &runtime = forward_context.require_runtime();

    // 1. Attention block
    auto residual = hidden_states;
    auto h = apply_rmsnorm_2d(runtime, hidden_states, *input_layernorm_);
    h = self_attn_->forward(positions, h, forward_context, host_meta);
    apply_rmsnorm_2d_inplace(runtime, h, *post_attention_layernorm_);
    // Fuse residual add + pre_feedforward_layernorm: residual += h; h = rmsnorm(residual)
    apply_fused_add_rmsnorm_2d(runtime, h, residual, *pre_feedforward_layernorm_);
    auto out = residual;

    // 2. Feed-forward block
    h = mlp_->forward(runtime, h);
    apply_rmsnorm_2d_inplace(runtime, h, *post_feedforward_layernorm_);
    add_into(runtime, out, h, out);

    // 3. Per-Layer Embedding (PLE) residual block
    if (hidden_size_per_layer_input_ > 0 && per_layer_input) {
        auto out_mut = out;
        auto gate = per_layer_input_gate_->forward(runtime, out_mut);
        gelu_inplace(runtime, gate, gelu_approx_);
        mul_into(runtime, gate, per_layer_input, gate);
        auto proj = per_layer_projection_->forward(runtime, gate);
        apply_rmsnorm_2d_inplace(runtime, proj, *post_per_layer_input_norm_);
        add_into(runtime, out, proj, out);
    }

    // 4. Layer scalar
    mul_into(runtime, out, layer_scalar_.tensor(), out);
    return out;
}

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend,
                                 const layers::moe::EPConfig & /*ep_config*/)
    : model_config_(std::move(model_config)),
      spec_(parse_gemma4_text_spec(model_config_)),
      dtype_(model_config_->get_dtype()) {
    embed_scale_ = quantize_scalar_for_dtype(std::sqrt(static_cast<double>(spec_.hidden_size)), dtype_);
    ple_embed_scale_ = spec_.hidden_size_per_layer_input > 0
                           ? quantize_scalar_for_dtype(std::sqrt(static_cast<double>(spec_.hidden_size_per_layer_input)), dtype_)
                           : 1.0;
    ple_proj_scale_ = std::pow(static_cast<double>(spec_.hidden_size), -0.5);
    ple_combine_scale_ = std::pow(2.0, -0.5);
    embed_scale_tensor_ = make_scalar_tensor(runtime, embed_scale_, dtype_);
    if (spec_.hidden_size_per_layer_input > 0) {
        ple_embed_scale_tensor_ = make_scalar_tensor(runtime, ple_embed_scale_, dtype_);
        ple_proj_scale_tensor_ = make_scalar_tensor(runtime, ple_proj_scale_, dtype_);
        ple_combine_scale_tensor_ = make_scalar_tensor(runtime, ple_combine_scale_, dtype_);
    }

    embed_tokens_ = this->bind_child(
        "embed_tokens",
        std::make_shared<layers::Embedding>(runtime, spec_.vocab_size, spec_.hidden_size, std::nullopt, dtype_));

    if (spec_.hidden_size_per_layer_input > 0) {
        const size_t total_ple_dim = spec_.num_hidden_layers * spec_.hidden_size_per_layer_input;
        embed_tokens_per_layer_ = this->bind_child(
            "embed_tokens_per_layer",
            std::make_shared<layers::Embedding>(runtime, spec_.vocab_size_per_layer_input, total_ple_dim, std::nullopt, dtype_));
        per_layer_model_projection_ = this->bind_child(
            "per_layer_model_projection",
            std::make_shared<layers::linear::ReplicatedLinear>(runtime, spec_.hidden_size, total_ple_dim, false, dtype_));
        per_layer_projection_norm_ = this->bind_child(
            "per_layer_projection_norm",
            std::make_shared<layers::RMSNorm>(runtime, spec_.hidden_size_per_layer_input, spec_.rms_norm_eps, dtype_));
    }

    // Build shared RoPE tables per layer_type (only 2 tables for the entire model)
    for (const auto &[ltype, rspec] : spec_.rope_by_layer_type) {
        ropes_[ltype] = std::make_shared<Gemma4RoPE>(runtime, rspec, spec_.max_position_embeddings, dtype_);
    }

    layers_.reserve(spec_.num_hidden_layers);
    for (size_t i = 0; i < spec_.num_hidden_layers; ++i) {
        const auto &lspec = spec_.layers[i];
        auto layer = std::make_shared<Gemma4DecoderLayer>(
            runtime, spec_, lspec, ropes_.at(lspec.layer_type), dtype_, rank_info, attention_backend);
        this->bind_child("layers." + std::to_string(i), layer);
        layers_.push_back(std::move(layer));
    }

    norm_ = this->bind_child(
        "norm",
        std::make_shared<layers::RMSNorm>(runtime, spec_.hidden_size, spec_.rms_norm_eps, dtype_));
}

infinilm::runtime::Tensor Gemma4TextModel::embed_tokens(
    const infinilm::runtime::Tensor &input_ids,
    infinilm::runtime::Runtime &runtime) const {
    auto embeds = embed_tokens_->forward(runtime, input_ids);
    mul_into(runtime, embeds, embed_scale_tensor_, embeds);
    return embeds;
}

infinilm::runtime::Tensor Gemma4TextModel::compute_per_layer_inputs(
    const infinilm::runtime::Tensor &input_ids,
    const infinilm::runtime::Tensor &inputs_embeds,
    infinilm::runtime::Runtime &runtime) const {
    if (spec_.hidden_size_per_layer_input == 0) {
        return {};
    }
    const size_t b = inputs_embeds->size(0);
    const size_t s = inputs_embeds->size(1);
    const size_t nl = spec_.num_hidden_layers;
    const size_t ple_dim = spec_.hidden_size_per_layer_input;

    auto ie_mut = inputs_embeds;
    auto proj = per_layer_model_projection_->forward(runtime, ie_mut);
    mul_into(runtime, proj, ple_proj_scale_tensor_, proj);
    auto proj_2d = proj->view({b * s * nl, ple_dim});
    apply_rmsnorm_2d_inplace(runtime, proj_2d, *per_layer_projection_norm_);

    if (!input_ids) {
        return proj_2d->view({b, s, nl, ple_dim});
    }

    auto tok_ple = embed_tokens_per_layer_->forward(runtime, input_ids);
    mul_into(runtime, tok_ple, ple_embed_scale_tensor_, tok_ple);
    auto tok_ple_2d = tok_ple->view({b * s * nl, ple_dim});
    add_into(runtime, proj_2d, tok_ple_2d, proj_2d);
    mul_into(runtime, proj_2d, ple_combine_scale_tensor_, proj_2d);
    return proj_2d->view({b, s, nl, ple_dim});
}

infinilm::runtime::Tensor Gemma4TextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &per_layer_inputs,
    const infinilm::runtime::Tensor &positions,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = inputs_embeds;

    const size_t b = hidden_states->size(0);
    const size_t s = hidden_states->size(1);
    const size_t ple_dim = spec_.hidden_size_per_layer_input;
    PagedHostMetadata host_meta;
    const bool zero_copy_ple = (ple_dim > 0 && per_layer_inputs && b == 1 && s == 1
                                && per_layer_inputs->is_contiguous());
    auto ple_2d = zero_copy_ple
                      ? per_layer_inputs->view({spec_.num_hidden_layers, ple_dim})
                      : infinilm::runtime::Tensor{};

    for (size_t i = 0; i < spec_.num_hidden_layers; ++i) {
        infinilm::runtime::Tensor pli;
        if (ple_dim > 0 && per_layer_inputs) {
            if (zero_copy_ple) {
                pli = ple_2d->narrow({{0, i, 1}})->view({1, 1, ple_dim});
            } else {
                pli = per_layer_inputs->narrow({{2, i, 1}})->squeeze(2)->contiguous(runtime);
            }
        }
        hidden_states = layers_[i]->forward(positions, hidden_states, pli, forward_context, &host_meta);
    }

    return apply_rmsnorm_2d(runtime, hidden_states, *norm_);
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4TextModel::forward requires input_ids and position_ids");
    }
    auto inputs_embeds = embed_tokens(input.input_ids.value(), runtime);
    if (input.pixel_values.has_value() && !input.pixel_values->empty()) {
        if (!input.image_bound.has_value() || !input.input_offsets.has_value()
            || !forward_context.mm_metadata.image_req_ids.has_value()) {
            throw std::runtime_error("Gemma4: image_bound, input_offsets, and image_req_ids are required");
        }
        const auto &req_ids = *forward_context.mm_metadata.image_req_ids;
        auto offsets_cpu = input.input_offsets.value()->device().type() == infinilm::runtime::Device::Type::kCpu
                             ? input.input_offsets.value()
                             : input.input_offsets.value()->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        const auto *offsets = reinterpret_cast<const int32_t *>(offsets_cpu->data());
        for (size_t i = 0; i < input.pixel_values->size(); ++i) {
            auto bound_cpu = input.image_bound->at(i)->device().type() == infinilm::runtime::Device::Type::kCpu
                               ? input.image_bound->at(i)
                               : input.image_bound->at(i)->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
            const auto *bound = reinterpret_cast<const int64_t *>(bound_cpu->data());
            const size_t req_start = static_cast<size_t>(offsets[req_ids.at(i)]);
            const size_t img_start = static_cast<size_t>(bound[0]);
            const size_t img_len = static_cast<size_t>(bound[1] - bound[0]);
            auto img_emb = input.pixel_values->at(i);
            if (img_emb->device().type() != runtime.device().type()) {
                img_emb = img_emb->to(runtime, runtime.device());
            }
            if (img_emb->size(0) != img_len) {
                throw std::runtime_error("Gemma4: image_embeds length mismatch");
            }
            inputs_embeds->narrow({{1, req_start + img_start, img_len}})
                ->copy_from(runtime, img_emb->unsqueeze(0));
        }
    }
    auto ple = compute_per_layer_inputs(input.input_ids.value(), inputs_embeds, runtime);
    return forward_embeds(inputs_embeds, ple, input.position_ids.value(), forward_context);
}

void Gemma4TextModel::reset_cache(const cache::CacheConfig *cache_config,
                                  global_state::ForwardContext &forward_context,
                                  backends::AttentionBackend attention_backend,
                                  const engine::distributed::RankInfo &rank_info) const {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config != nullptr) {
        cache::validate_cache_runtime(forward_context.require_runtime(), rank_info);
    }
    forward_context.kv_cache_vec.clear();
    if (cache_config == nullptr) {
        return;
    }

    auto &runtime = forward_context.require_runtime();
    const auto kv_dtype = model_config_->get_kv_cache_dtype();
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);

    forward_context.kv_cache_vec.resize(spec_.num_hidden_layers);

    for (size_t i = 0; i < spec_.num_hidden_layers; ++i) {
        const auto &ls = spec_.layers[i];
        if (ls.is_kv_shared) {
            // Alias source layer's KV cache tensor: zero additional GPU memory!
            forward_context.kv_cache_vec[i] = forward_context.kv_cache_vec[ls.kv_source_layer_idx];
            continue;
        }
        // If num_kv_heads < tp_size, allocate full kv_heads on each rank (matching Attention replication).
        engine::distributed::RankInfo kv_rank = rank_info;
        if (ls.num_kv_heads < tp_size) {
            kv_rank.tp_size = 1;
            kv_rank.tp_rank = 0;
        }

        if (const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config)) {
            forward_context.kv_cache_vec[i] = cache::StaticKVCache::create_layer_kv_cache(
                runtime, kv_rank,
                ls.head_dim, ls.head_dim,
                ls.num_kv_heads, ls.num_kv_heads,
                spec_.max_position_embeddings, kv_dtype, *static_cfg);
        } else if (const auto *paged_cfg = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config)) {
            forward_context.kv_cache_vec[i] = cache::PagedKVCache::create_layer_kv_cache(
                runtime, kv_rank,
                ls.head_dim, ls.head_dim,
                ls.num_kv_heads, ls.num_kv_heads,
                kv_dtype, *paged_cfg);
        } else {
            throw std::invalid_argument("Gemma4TextModel unsupported CacheConfig type");
        }
    }
}

} // namespace infinilm::models::gemma4
