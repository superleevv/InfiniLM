#include "gemma4_text.hpp"

#include "../../execution/graph/graph.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../utils.hpp"
#include <base/add.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/topk_softmax.h>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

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

Gemma4Router::Gemma4Router(infinilm::runtime::Runtime &runtime,
                           size_t hidden_size,
                           size_t num_experts,
                           size_t top_k_experts,
                           double rms_norm_eps,
                           infinilm::runtime::DataType dtype)
    : hidden_size_(hidden_size),
      num_experts_(num_experts),
      top_k_experts_(top_k_experts),
      rms_norm_eps_(rms_norm_eps) {
    if (hidden_size_ == 0 || num_experts_ == 0 || top_k_experts_ == 0 || top_k_experts_ > num_experts_) {
        throw std::invalid_argument("Gemma4Router invalid geometry");
    }
    root_size_tensor_ = make_scalar_tensor(runtime, std::pow(static_cast<double>(hidden_size_), -0.5), dtype);
    scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype);
    this->bind_weight("scale", scale_);
    per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype);
    this->bind_weight("per_expert_scale", per_expert_scale_);
    proj_ = this->bind_child(
        "proj",
        std::make_shared<layers::linear::ReplicatedLinear>(runtime, hidden_size_, num_experts_, false, dtype));
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4Router::forward(infinilm::runtime::Runtime &runtime,
                      const infinilm::runtime::Tensor &hidden_states_2d) const {
    const size_t ntoken = hidden_states_2d->size(0);
    auto normed = infinilm::runtime::Tensor::empty(runtime, {ntoken, hidden_size_}, hidden_states_2d->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::Config::Automatic(),
        hidden_states_2d, scale_.tensor(), static_cast<float>(rms_norm_eps_), normed);
    mul_into(runtime, normed, root_size_tensor_, normed);

    auto expert_scores = proj_->forward(runtime, normed);

    auto topk_weights = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kFloat32);
    auto topk_indices = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kInt32);
    auto topk_scratch = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kInt32);

    infini::ops::TopkSoftmaxConfig topk_config{0.0f, 0.0f};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, topk_config,
        expert_scores,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        true /* norm_topk_prob */,
        topk_weights, topk_indices, topk_scratch);

    return std::make_tuple(topk_weights, topk_indices);
}

Gemma4Experts::Gemma4Experts(infinilm::runtime::Runtime &runtime,
                             size_t hidden_size,
                             size_t moe_intermediate_size,
                             size_t num_experts,
                             size_t top_k_experts,
                             const std::string &hidden_activation,
                             infinilm::runtime::DataType dtype,
                             const engine::distributed::RankInfo &rank_info)
    : hidden_size_(hidden_size),
      moe_intermediate_size_(moe_intermediate_size),
      num_experts_(num_experts),
      top_k_experts_(top_k_experts),
      tp_size_(static_cast<size_t>(rank_info.tp_size)),
      communicator_(rank_info.comm),
      gelu_approx_(resolve_gelu_approx(hidden_activation)),
      cached_per_expert_scale_(std::make_shared<std::vector<float>>()) {
    const size_t tp_rank = static_cast<size_t>(rank_info.tp_rank);
    if (num_experts_ == 0 || moe_intermediate_size_ == 0 || num_experts_ % tp_size_ != 0) {
        throw std::invalid_argument("Gemma4Experts requires positive dimensions and num_experts divisible by tp_size");
    }
    local_num_experts_ = num_experts_ / tp_size_;
    local_expert_start_ = tp_rank * local_num_experts_;

    gate_up_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, 2 * moe_intermediate_size_, hidden_size_}, dtype, 0, tp_rank, tp_size_);
    this->bind_weight("gate_up_proj", gate_up_proj_);

    down_proj_ = infinilm::weights::Weight(
        runtime, {num_experts_, hidden_size_, moe_intermediate_size_}, dtype, 0, tp_rank, tp_size_);
    this->bind_weight("down_proj", down_proj_);
}

infinilm::runtime::Tensor Gemma4Experts::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states_2d,
    const infinilm::runtime::Tensor &top_k_index,
    const infinilm::runtime::Tensor &top_k_weights,
    const infinilm::runtime::Tensor &per_expert_scale) const {
    runtime.assertOwnerThread();
    auto final_hidden_states = infinilm::runtime::Tensor::empty(
        runtime, hidden_states_2d->shape(), hidden_states_2d->dtype());

    const auto execute = [](infinilm::runtime::Runtime &rt,
                            const infinilm::runtime::Tensor &x,
                            const infinilm::runtime::Tensor &indices,
                            const infinilm::runtime::Tensor &weights,
                            const infinilm::runtime::Tensor &expert_scale_dev,
                            infinilm::runtime::Tensor out,
                            const infinilm::runtime::Tensor &w_gu_all,
                            const infinilm::runtime::Tensor &w_down_all,
                            const std::shared_ptr<std::vector<float>> &scale_cache,
                            size_t num_experts,
                            size_t local_start,
                            size_t local_count,
                            size_t top_k,
                            size_t inter_dim,
                            const std::string &gelu_approx) {
        rt.assertOwnerThread();
        const auto dtype = x->dtype();
        const auto dev_type = rt.device().type();

        if (scale_cache->empty()) {
            scale_cache->resize(num_experts, 1.0f);
            auto sc_contig = expert_scale_dev->is_contiguous() ? expert_scale_dev : expert_scale_dev->contiguous(rt);
            if (sc_contig->dtype() == infinilm::runtime::DataType::kFloat32) {
                rt.memcpyD2H(scale_cache->data(), sc_contig->data(), num_experts * sizeof(float));
            } else if (sc_contig->dtype() == infinilm::runtime::DataType::kBFloat16) {
                std::vector<uint16_t> raw(num_experts);
                rt.memcpyD2H(raw.data(), sc_contig->data(), num_experts * sizeof(uint16_t));
                for (size_t i = 0; i < num_experts; ++i) {
                    (*scale_cache)[i] = bf16_to_f32(raw[i]);
                }
            } else if (sc_contig->dtype() == infinilm::runtime::DataType::kFloat16) {
                std::vector<uint16_t> raw(num_experts);
                rt.memcpyD2H(raw.data(), sc_contig->data(), num_experts * sizeof(uint16_t));
                for (size_t i = 0; i < num_experts; ++i) {
                    (*scale_cache)[i] = fp16_to_f32(raw[i]);
                }
            }
        }

        auto contig_w = weights->is_contiguous() ? weights : weights->contiguous(rt);
        auto contig_i = indices->is_contiguous() ? indices : indices->contiguous(rt);
        std::vector<float> host_w(contig_w->numel());
        std::vector<int32_t> host_i(contig_i->numel());
        rt.memcpyD2H(host_w.data(), contig_w->data(), contig_w->nbytes());
        rt.memcpyD2H(host_i.data(), contig_i->data(), contig_i->nbytes());

        const size_t ntoken = x->size(0);
        const size_t hdim = x->size(1);
        const size_t local_end = local_start + local_count;
        const auto &es = *scale_cache;

        if (ntoken == 1) {
            bool has_local = false;
            for (size_t k = 0; k < top_k; ++k) {
                const int e = host_i[k];
                if (e < 0 || static_cast<size_t>(e) < local_start || static_cast<size_t>(e) >= local_end) {
                    continue;
                }
                const size_t le = static_cast<size_t>(e) - local_start;
                const float score = host_w[k] * es[static_cast<size_t>(e)];
                auto w_gu = w_gu_all->narrow({{0, le, 1}})->squeeze(0);
                auto w_down = w_down_all->narrow({{0, le, 1}})->squeeze(0);
                auto gu = infinilm::layers::linear::dense_projection(rt, x, w_gu, std::nullopt, 1.0f);
                auto flat = gu->view({2 * inter_dim});
                auto gate = flat->narrow({{0, 0, inter_dim}})->view({1, inter_dim});
                auto up = flat->narrow({{0, inter_dim, inter_dim}})->view({1, inter_dim});
                gelu_inplace(rt, gate, gelu_approx);
                mul_into(rt, gate, up, gate);
                auto down = infinilm::layers::linear::dense_projection(rt, gate, w_down, std::nullopt, score);
                if (!has_local) {
                    out->copy_from(rt, down);
                    has_local = true;
                } else {
                    add_into(rt, out, down, out);
                }
            }
            if (!has_local) {
                infinilm::execution::submit<infini::ops::Fill>(
                    rt, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fill::DefaultConfig(dev_type), out, 0.0, out);
            }
            return;
        }

        // Prefill / multi-token path: bucket tokens by local expert for batched GEMM
        infinilm::execution::submit<infini::ops::Fill>(
            rt, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(dev_type), out, 0.0, out);

        std::vector<std::vector<std::pair<size_t, float>>> buckets(local_count);
        for (size_t t = 0; t < ntoken; ++t) {
            const size_t base = t * top_k;
            for (size_t k = 0; k < top_k; ++k) {
                const int e = host_i[base + k];
                if (e >= 0 && static_cast<size_t>(e) >= local_start && static_cast<size_t>(e) < local_end) {
                    buckets[static_cast<size_t>(e) - local_start].emplace_back(
                        t, host_w[base + k] * es[static_cast<size_t>(e)]);
                }
            }
        }

        for (size_t le = 0; le < local_count; ++le) {
            const auto &items = buckets[le];
            if (items.empty()) {
                continue;
            }
            auto w_gu = w_gu_all->narrow({{0, le, 1}})->squeeze(0);
            auto w_down = w_down_all->narrow({{0, le, 1}})->squeeze(0);
            const size_t m = items.size();

            if (m == 1) {
                const size_t tok = items[0].first;
                const float score = items[0].second;
                auto x_row = x->narrow({{0, tok, 1}});
                auto gu = infinilm::layers::linear::dense_projection(rt, x_row, w_gu, std::nullopt, 1.0f);
                auto flat = gu->view({2 * inter_dim});
                auto gate = flat->narrow({{0, 0, inter_dim}})->view({1, inter_dim});
                auto up = flat->narrow({{0, inter_dim, inter_dim}})->view({1, inter_dim});
                gelu_inplace(rt, gate, gelu_approx);
                mul_into(rt, gate, up, gate);
                auto down = infinilm::layers::linear::dense_projection(rt, gate, w_down, std::nullopt, score);
                auto dst_row = out->narrow({{0, tok, 1}});
                add_into(rt, dst_row, down, dst_row);
                continue;
            }

            auto x_bucket = infinilm::runtime::Tensor::empty(rt, {m, hdim}, dtype);
            for (size_t j = 0; j < m; ++j) {
                x_bucket->narrow({{0, j, 1}})->copy_from(rt, x->narrow({{0, items[j].first, 1}}));
            }
            auto gu = infinilm::layers::linear::dense_projection(rt, x_bucket, w_gu, std::nullopt, 1.0f);
            auto gate = gu->narrow({{1, 0, inter_dim}})->contiguous(rt);
            auto up = gu->narrow({{1, inter_dim, inter_dim}})->contiguous(rt);
            gelu_inplace(rt, gate, gelu_approx);
            mul_into(rt, gate, up, gate);
            auto down = infinilm::layers::linear::dense_projection(rt, gate, w_down, std::nullopt, 1.0f);

            auto scales = infinilm::runtime::Tensor::empty(rt, {m, 1}, dtype);
            if (dtype == infinilm::runtime::DataType::kBFloat16) {
                std::vector<uint16_t> sv(m);
                for (size_t j = 0; j < m; ++j) {
                    sv[j] = f32_to_bf16(items[j].second);
                }
                rt.memcpyH2D(scales->data(), sv.data(), m * sizeof(uint16_t), false);
            } else if (dtype == infinilm::runtime::DataType::kFloat16) {
                std::vector<uint16_t> sv(m);
                for (size_t j = 0; j < m; ++j) {
                    sv[j] = f32_to_fp16(items[j].second);
                }
                rt.memcpyH2D(scales->data(), sv.data(), m * sizeof(uint16_t), false);
            } else {
                std::vector<float> sv(m);
                for (size_t j = 0; j < m; ++j) {
                    sv[j] = items[j].second;
                }
                rt.memcpyH2D(scales->data(), sv.data(), m * sizeof(float), false);
            }
            mul_into(rt, down, scales, down);

            for (size_t j = 0; j < m; ++j) {
                auto dst_row = out->narrow({{0, items[j].first, 1}});
                auto src_row = down->narrow({{0, j, 1}});
                add_into(rt, dst_row, src_row, dst_row);
            }
        }
    };

    if (runtime.isGraphRecording()) {
        infinilm::execution::graph::GraphTensor g_x{runtime, hidden_states_2d};
        infinilm::execution::graph::GraphTensor g_idx{runtime, top_k_index};
        infinilm::execution::graph::GraphTensor g_w{runtime, top_k_weights};
        infinilm::execution::graph::GraphTensor g_es{runtime, per_expert_scale};
        infinilm::execution::graph::GraphTensor g_out{runtime, final_hidden_states};
        runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
            [execute, g_x, g_idx, g_w, g_es, g_out,
             w_gu = gate_up_proj_.tensor(), w_down = down_proj_.tensor(),
             scale_cache = cached_per_expert_scale_,
             num_experts = num_experts_, local_start = local_expert_start_,
             local_count = local_num_experts_, top_k = top_k_experts_,
             inter_dim = moe_intermediate_size_, gelu_approx = gelu_approx_,
             owner = runtime.shared_from_this()]() mutable {
                execute(*owner, g_x, g_idx, g_w, g_es, g_out,
                        w_gu, w_down, scale_cache,
                        num_experts, local_start, local_count, top_k, inter_dim, gelu_approx);
            },
            false));
    } else {
        execute(runtime, hidden_states_2d, top_k_index, top_k_weights, per_expert_scale,
                final_hidden_states, gate_up_proj_.tensor(), down_proj_.tensor(),
                cached_per_expert_scale_, num_experts_, local_expert_start_,
                local_num_experts_, top_k_experts_, moe_intermediate_size_, gelu_approx_);
    }

    if (tp_size_ > 1 && communicator_ != nullptr) {
        infinilm::engine::distributed::allreduce_(
            runtime, final_hidden_states, final_hidden_states, infinicclSum, communicator_);
    }
    return final_hidden_states;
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
      gelu_approx_(resolve_gelu_approx(text_spec.hidden_activation)),
      enable_moe_block_(text_spec.enable_moe_block) {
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

    if (enable_moe_block_) {
        router_ = this->bind_child(
            "router",
            std::make_shared<Gemma4Router>(
                runtime, h, text_spec.num_experts, text_spec.top_k_experts, eps, dtype));
        experts_ = this->bind_child(
            "experts",
            std::make_shared<Gemma4Experts>(
                runtime, h, text_spec.moe_intermediate_size, text_spec.num_experts,
                text_spec.top_k_experts, text_spec.hidden_activation, dtype, rank_info));
        pre_feedforward_layernorm_2_ = this->bind_child(
            "pre_feedforward_layernorm_2", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
        post_feedforward_layernorm_1_ = this->bind_child(
            "post_feedforward_layernorm_1", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
        post_feedforward_layernorm_2_ = this->bind_child(
            "post_feedforward_layernorm_2", std::make_shared<layers::RMSNorm>(runtime, h, eps, dtype));
    }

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
    if (enable_moe_block_) {
        apply_rmsnorm_2d_inplace(runtime, h, *post_feedforward_layernorm_1_);

        const auto orig_shape = out->shape();
        const size_t dim = orig_shape.back();
        const size_t rows = out->numel() / dim;
        auto residual_flat = out->is_contiguous()
                               ? out->view({rows, dim})
                               : out->contiguous(runtime)->view({rows, dim});

        auto [top_k_weights, top_k_index] = router_->forward(runtime, residual_flat);
        auto moe_in = apply_rmsnorm_2d(runtime, residual_flat, *pre_feedforward_layernorm_2_);
        auto h2 = experts_->forward(runtime, moe_in, top_k_index, top_k_weights, router_->per_expert_scale());
        h2 = h2->view(orig_shape);
        apply_rmsnorm_2d_inplace(runtime, h2, *post_feedforward_layernorm_2_);
        add_into(runtime, h, h2, h);
    }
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
