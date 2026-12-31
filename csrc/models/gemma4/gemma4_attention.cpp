#include "gemma4_attention.hpp"

#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/attention/attention_checks.hpp"
#include "../../utils.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/fill.h>
#include <base/flash_attn_varlen_func.h>
#include <base/flash_attn_with_kvcache.h>
#include <base/gemm.h>
#include <base/reshape_and_cache_flash.h>
#include <base/rms_norm.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

infinilm::runtime::Tensor make_unit_weight(infinilm::runtime::Runtime &runtime,
                                           size_t dim,
                                           infinilm::runtime::DataType dtype) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;

    const Device cpu_dev(Device::Type::kCpu, 0);
    auto out = Tensor::empty_parameter(runtime, {dim}, dtype);
    if (dtype == DataType::kFloat32) {
        std::vector<float> ones(dim, 1.0f);
        auto host = Tensor::from_blob(ones.data(), {dim}, dtype, cpu_dev);
        out->copy_from(runtime, host);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<uint16_t> ones(dim, f32_to_bf16(1.0f));
        auto host = Tensor::from_blob(ones.data(), {dim}, dtype, cpu_dev);
        out->copy_from(runtime, host);
    } else if (dtype == DataType::kFloat16) {
        std::vector<uint16_t> ones(dim, f32_to_fp16(1.0f));
        auto host = Tensor::from_blob(ones.data(), {dim}, dtype, cpu_dev);
        out->copy_from(runtime, host);
    } else {
        throw std::invalid_argument("Gemma4Attention unit weight requires floating dtype");
    }
    if (runtime.device().type() != Device::Type::kCpu) {
        runtime.syncStream();
    }
    return out;
}

std::vector<int32_t> read_i32_vec(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &t) {
    std::vector<int32_t> host(t->numel());
    if (t->numel() == 0) {
        return host;
    }
    if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(host.data(), t->data(), t->nbytes());
    } else {
        auto cont = t->is_contiguous() ? t : t->contiguous(runtime);
        runtime.memcpyD2H(host.data(), cont->data(), cont->nbytes());
        runtime.syncStream();
    }
    return host;
}

size_t read_first_i32(infinilm::runtime::Runtime &runtime,
                      const std::optional<size_t> &snapshot,
                      const std::optional<infinilm::runtime::Tensor> &tensor_opt) {
    if (snapshot.has_value()) {
        return *snapshot;
    }
    if (!tensor_opt.has_value() || !*tensor_opt) {
        throw std::invalid_argument("Gemma4Attention static path requires sequence length metadata");
    }
    const auto &t = *tensor_opt;
    int32_t val = 0;
    if (t->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(&val, t->data(), sizeof(val));
    } else {
        runtime.memcpyD2H(&val, t->data(), sizeof(val));
        runtime.syncStream();
    }
    if (val < 0) {
        throw std::invalid_argument("Gemma4Attention negative sequence length");
    }
    return static_cast<size_t>(val);
}

// Generic GQA causal (and optional sliding-window) attention via Gemm + Softmax.
// Works for arbitrary head_dim (including Gemma 4's global_head_dim=512) on all backends.
// q_seq: [q_len, num_heads, head_dim]
// k_seq: [kv_len, num_kv_heads, head_dim]
// v_seq: [kv_len, num_kv_heads, head_dim]
// Returns: [q_len, num_heads, head_dim]
infinilm::runtime::Tensor compute_generic_sdpa_single(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_seq,
    const infinilm::runtime::Tensor &k_seq,
    const infinilm::runtime::Tensor &v_seq,
    size_t num_heads,
    size_t num_kv_heads,
    size_t head_dim,
    float scale,
    const std::vector<int64_t> &window_size,
    bool kv_already_hsd = false,
    std::unordered_map<uint64_t, infinilm::runtime::Tensor> *mask_cache = nullptr) {
    const size_t q_len = q_seq->size(0);
    const size_t kv_len = kv_already_hsd ? k_seq->size(1) : k_seq->size(0);
    if (q_len > kv_len) {
        throw std::invalid_argument("Gemma4Attention generic SDPA requires q_len <= kv_len");
    }
    const size_t ngroup = num_heads / num_kv_heads;

    // Q: [num_kv_heads, ngroup * q_len, head_dim]
    auto Q = (q_len == 1 && q_seq->is_contiguous())
                 ? q_seq->view({num_kv_heads, ngroup, head_dim})
                 : q_seq->permute({1, 0, 2})->contiguous(runtime)->view({num_kv_heads, ngroup * q_len, head_dim});
    // K: [num_kv_heads, kv_len, head_dim] -> K_T: [num_kv_heads, head_dim, kv_len]
    auto K = kv_already_hsd
                 ? k_seq
                 : ((num_kv_heads == 1 && k_seq->is_contiguous())
                        ? k_seq->view({1, kv_len, head_dim})
                        : k_seq->permute({1, 0, 2})->contiguous(runtime)->view({num_kv_heads, kv_len, head_dim}));
    auto K_T = K->permute({0, 2, 1});
    // V: [num_kv_heads, kv_len, head_dim]
    auto V = kv_already_hsd
                 ? v_seq
                 : ((num_kv_heads == 1 && v_seq->is_contiguous())
                        ? v_seq->view({1, kv_len, head_dim})
                        : v_seq->permute({1, 0, 2})->contiguous(runtime)->view({num_kv_heads, kv_len, head_dim}));

    auto attn_weights = infinilm::runtime::Tensor::empty(
        runtime, {num_kv_heads, ngroup * q_len, kv_len}, Q->dtype());

    const auto gemm_device = runtime.device().type();
    const auto selected = infini::ops::Gemm::DefaultConfig(gemm_device);
    infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());

    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, Q, K_T,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{scale},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weights);

    auto scores = attn_weights->view({num_heads, q_len, kv_len});
    const int64_t rows = static_cast<int64_t>(q_len);
    const int64_t cols = static_cast<int64_t>(kv_len);
    const int64_t diag_offset = cols - rows;
    const bool need_causal = (q_len > 1);
    const bool need_left_window = (window_size[0] >= 0 && (diag_offset - window_size[0]) > 0);

    constexpr auto kPolicy = infinilm::execution::RecordingPolicy::DeviceOnly;
    if (need_causal || need_left_window) {
        const int64_t left_diag = need_left_window ? (diag_offset - window_size[0]) : -1;
        infinilm::runtime::Tensor combined_mask;
        const uint64_t mask_key = (static_cast<uint64_t>(q_len) << 40)
                                  ^ (static_cast<uint64_t>(kv_len) << 16)
                                  ^ static_cast<uint64_t>(left_diag + 1)
                                  ^ (need_causal ? (1ULL << 63) : 0ULL);
        if (mask_cache != nullptr) {
            auto it = mask_cache->find(mask_key);
            if (it != mask_cache->end()) {
                combined_mask = it->second;
            }
        }
        if (!combined_mask) {
            if (need_causal) {
                combined_mask = infinilm::runtime::Tensor::empty(runtime, {q_len, kv_len}, scores->dtype());
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, kPolicy, infini::ops::Config::Automatic(),
                    combined_mask, -std::numeric_limits<double>::infinity(), combined_mask);
                infinilm::execution::submit<infini::ops::Triu>(
                    runtime, kPolicy, infini::ops::Config::Automatic(),
                    combined_mask, diag_offset + 1, combined_mask);
            }
            if (need_left_window) {
                auto lmask = infinilm::runtime::Tensor::empty(runtime, {q_len, kv_len}, scores->dtype());
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, kPolicy, infini::ops::Config::Automatic(),
                    lmask, -std::numeric_limits<double>::infinity(), lmask);
                infinilm::execution::submit<infini::ops::Tril>(
                    runtime, kPolicy, infini::ops::Config::Automatic(),
                    lmask, left_diag - 1, lmask);
                if (combined_mask) {
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, kPolicy, infini::ops::Config::Automatic(),
                        combined_mask, lmask, combined_mask);
                } else {
                    combined_mask = std::move(lmask);
                }
            }
            if (mask_cache != nullptr) {
                (*mask_cache)[mask_key] = combined_mask;
            }
        }
        if (need_causal) {
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, kPolicy, infini::ops::Config::Automatic(),
                scores, diag_offset, scores);
        }
        if (need_left_window) {
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, kPolicy, infini::ops::Config::Automatic(),
                scores, left_diag, scores);
        }
        infinilm::execution::submit<infini::ops::Add>(
            runtime, kPolicy, infini::ops::Config::Automatic(),
            scores, combined_mask, scores);
    }

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, kPolicy, infini::ops::Config::Automatic(),
        scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);

    auto out = infinilm::runtime::Tensor::empty(
        runtime, {num_kv_heads, ngroup * q_len, head_dim}, scores->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, attn_weights, V,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);

    if (q_len == 1) {
        return out->view({1, num_heads, head_dim});
    }
    return out->view({num_heads, q_len, head_dim})->permute({1, 0, 2})->contiguous(runtime);
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> gather_paged_kv_for_req(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &k_cache_layer,
    const infinilm::runtime::Tensor &v_cache_layer,
    const int32_t *req_blocks,
    size_t kv_start,
    size_t kv_len,
    size_t num_kv_heads,
    size_t head_dim) {
    const size_t out_len = kv_len - kv_start;
    const size_t block_size = k_cache_layer->size(1);
    const size_t first_block = kv_start / block_size;
    const size_t last_block = (kv_len - 1) / block_size;
    if (first_block == last_block) {
        const size_t blk = static_cast<size_t>(req_blocks[first_block]);
        const size_t in_blk_start = kv_start - first_block * block_size;
        auto k_seq = k_cache_layer->narrow({{0, blk, 1}})->squeeze(0)->narrow({{0, in_blk_start, out_len}});
        auto v_seq = v_cache_layer->narrow({{0, blk, 1}})->squeeze(0)->narrow({{0, in_blk_start, out_len}});
        return {k_seq, v_seq};
    }

    const bool cache_contig = k_cache_layer->is_contiguous() && v_cache_layer->is_contiguous();
    auto slice_run = [&](const infinilm::runtime::Tensor &cache, size_t first_phys, size_t run_blocks,
                         size_t seg_start, size_t take) {
        if (run_blocks == 1) {
            return cache->narrow({{0, first_phys, 1}})->squeeze(0)->narrow({{0, seg_start, take}});
        }
        return cache->narrow({{0, first_phys, run_blocks}})
            ->view({run_blocks * block_size, num_kv_heads, head_dim})
            ->narrow({{0, seg_start, take}});
    };

    if (cache_contig) {
        bool all_contig = true;
        for (size_t i = first_block; i < last_block; ++i) {
            if (req_blocks[i + 1] != req_blocks[i] + 1) {
                all_contig = false;
                break;
            }
        }
        if (all_contig) {
            const size_t first_phys = static_cast<size_t>(req_blocks[first_block]);
            const size_t run_blocks = last_block - first_block + 1;
            const size_t seg_start = kv_start - first_block * block_size;
            return {
                slice_run(k_cache_layer, first_phys, run_blocks, seg_start, out_len),
                slice_run(v_cache_layer, first_phys, run_blocks, seg_start, out_len),
            };
        }
    }

    auto k_seq = infinilm::runtime::Tensor::empty(runtime, {out_len, num_kv_heads, head_dim}, k_cache_layer->dtype());
    auto v_seq = infinilm::runtime::Tensor::empty(runtime, {out_len, num_kv_heads, head_dim}, v_cache_layer->dtype());
    size_t dst_offset = 0;
    size_t b = first_block;
    while (b <= last_block) {
        size_t run_end = b;
        if (cache_contig) {
            while (run_end + 1 <= last_block && req_blocks[run_end + 1] == req_blocks[run_end] + 1) {
                ++run_end;
            }
        }
        const size_t first_phys = static_cast<size_t>(req_blocks[b]);
        const size_t run_blocks = run_end - b + 1;
        const size_t seg_start = (b == first_block) ? (kv_start - b * block_size) : 0;
        const size_t seg_end = (run_end == last_block)
                                   ? ((run_blocks - 1) * block_size + (kv_len - run_end * block_size))
                                   : (run_blocks * block_size);
        const size_t take = seg_end - seg_start;
        auto k_src = slice_run(k_cache_layer, first_phys, run_blocks, seg_start, take);
        auto v_src = slice_run(v_cache_layer, first_phys, run_blocks, seg_start, take);
        k_seq->narrow({{0, dst_offset, take}})->copy_from(runtime, k_src);
        v_seq->narrow({{0, dst_offset, take}})->copy_from(runtime, v_src);
        dst_offset += take;
        b = run_end + 1;
    }
    return {k_seq, v_seq};
}

} // namespace

Gemma4Attention::Gemma4Attention(infinilm::runtime::Runtime &runtime,
                                 const Gemma4TextSpec &text_spec,
                                 const Gemma4LayerSpec &layer_spec,
                                 std::shared_ptr<Gemma4RoPE> rope,
                                 infinilm::runtime::DataType dtype,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend)
    : layer_spec_(layer_spec),
      hidden_size_(text_spec.hidden_size),
      head_dim_(layer_spec.head_dim),
      rms_norm_eps_(text_spec.rms_norm_eps),
      attention_backend_(attention_backend),
      device_(runtime.device()),
      rope_(std::move(rope)) {
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const size_t tp_rank = static_cast<size_t>(rank_info.tp_rank);
    if (text_spec.num_attention_heads % tp_size != 0) {
        throw std::invalid_argument("Gemma4Attention num_attention_heads must be divisible by tp_size");
    }
    num_heads_ = text_spec.num_attention_heads / tp_size;
    // If num_kv_heads < tp_size (e.g. E2B num_kv_heads=1 on multi-GPU), replicate KV heads across ranks.
    const bool replicate_kv = layer_spec_.num_kv_heads < tp_size;
    if (!replicate_kv && layer_spec_.num_kv_heads % tp_size != 0) {
        throw std::invalid_argument("Gemma4Attention num_kv_heads must divide or be divisible by tp_size");
    }
    num_kv_heads_ = replicate_kv ? layer_spec_.num_kv_heads : (layer_spec_.num_kv_heads / tp_size);

    if (layer_spec_.is_sliding && layer_spec_.sliding_window > 0) {
        window_size_ = {layer_spec_.sliding_window - 1, 0};
    } else {
        window_size_ = {-1, -1};
    }

    const size_t q_out = text_spec.num_attention_heads * head_dim_;
    const size_t kv_out = layer_spec_.num_kv_heads * head_dim_;
    const size_t kv_tp_size = replicate_kv ? 1 : tp_size;
    const size_t kv_tp_rank = replicate_kv ? 0 : tp_rank;

    q_norm_ = this->bind_child(
        "q_norm",
        std::make_shared<layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

    if (!layer_spec_.is_kv_shared && !layer_spec_.use_k_eq_v) {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) {
            this->bind_weight(n, std::move(p));
        };
        auto no_quant = std::make_shared<infinilm::quantization::NoneQuantization>();
        qkv_proj_ = std::make_shared<layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, text_spec.num_attention_heads, layer_spec_.num_kv_heads,
            "q_proj", "k_proj", "v_proj", register_fn,
            no_quant, text_spec.attention_bias, dtype, rank_info);
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        v_norm_ones_ = make_unit_weight(runtime, head_dim_, dtype);
    } else {
        q_proj_ = this->bind_child(
            "q_proj",
            std::make_shared<layers::linear::ColumnParallelLinear>(
                runtime, hidden_size_, q_out, text_spec.attention_bias, dtype, tp_rank, tp_size));
        if (!layer_spec_.is_kv_shared) {
            k_proj_ = this->bind_child(
                "k_proj",
                std::make_shared<layers::linear::ColumnParallelLinear>(
                    runtime, hidden_size_, kv_out, text_spec.attention_bias, dtype, kv_tp_rank, kv_tp_size));
            k_norm_ = this->bind_child(
                "k_norm",
                std::make_shared<layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
            v_norm_ones_ = make_unit_weight(runtime, head_dim_, dtype);
        }
    }

    o_proj_ = this->bind_child(
        "o_proj",
        std::make_shared<layers::linear::RowParallelLinear>(
            runtime, q_out, hidden_size_, text_spec.attention_bias, dtype, tp_rank, tp_size, rank_info.comm));
}

infinilm::runtime::Tensor Gemma4Attention::apply_rmsnorm_last_dim_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight) const {
    const auto orig_shape = x->shape();
    const size_t dim = orig_shape.back();
    const size_t rows = x->numel() / dim;
    auto flat_in = x->is_contiguous() ? x->view({rows, dim}) : x->contiguous(runtime)->view({rows, dim});
    auto flat_out = infinilm::runtime::Tensor::empty(runtime, {rows, dim}, x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime,
        infini::ops::Config::Automatic(),
        flat_in, weight, static_cast<float>(rms_norm_eps_), flat_out);
    return flat_out->view(orig_shape);
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context,
    PagedHostMetadata *host_meta) const {
    if (attention_backend_ == backends::AttentionBackend::STATIC_ATTN) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context, host_meta);
}

infinilm::runtime::Tensor Gemma4Attention::forward_paged_(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context,
    PagedHostMetadata *host_meta) const {
    auto &runtime = forward_context.require_runtime();
    const auto &attn_metadata = forward_context.attn_metadata;
    auto hs_mut = hidden_states;

    const size_t seq_len = hidden_states->size(1);
    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor k_raw;
    infinilm::runtime::Tensor v_raw;
    if (qkv_proj_) {
        if (seq_len == 1) {
            auto qkv = qkv_proj_->forward(runtime, hs_mut);
            const size_t q_dim_tot = num_heads_ * head_dim_;
            const size_t kv_dim_tot = num_kv_heads_ * head_dim_;
            auto flat = qkv->view({q_dim_tot + 2 * kv_dim_tot});
            q = flat->narrow({{0, 0, q_dim_tot}})->view({1, num_heads_, head_dim_});
            k_raw = flat->narrow({{0, q_dim_tot, kv_dim_tot}})->view({1, num_kv_heads_, head_dim_});
            v_raw = flat->narrow({{0, q_dim_tot + kv_dim_tot, kv_dim_tot}})->view({1, num_kv_heads_, head_dim_});
        } else {
            auto [q_t, k_t, v_t] = qkv_proj_->forward_split(runtime, hs_mut);
            auto q_c = q_t->is_contiguous() ? q_t : q_t->contiguous(runtime);
            auto k_c = k_t->is_contiguous() ? k_t : k_t->contiguous(runtime);
            auto v_c = v_t->is_contiguous() ? v_t : v_t->contiguous(runtime);
            q = q_c->view({seq_len, num_heads_, head_dim_});
            k_raw = k_c->view({seq_len, num_kv_heads_, head_dim_});
            v_raw = v_c->view({seq_len, num_kv_heads_, head_dim_});
        }
    } else {
        q = q_proj_->forward(runtime, hs_mut)->view({seq_len, num_heads_, head_dim_});
    }
    if (q->is_contiguous()) {
        auto q_flat = q->view({q->numel() / head_dim_, head_dim_});
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::Config::Automatic(),
            q_flat, q_norm_->weight(), static_cast<float>(rms_norm_eps_), q_flat);
    } else {
        q = apply_rmsnorm_last_dim_(runtime, q, q_norm_->weight());
    }

    auto &kv_cache = forward_context.kv_cache_vec.at(layer_spec_.kv_source_layer_idx);
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);

    if (!layer_spec_.is_kv_shared) {
        if (!qkv_proj_) {
            k_raw = k_proj_->forward(runtime, hs_mut)->view({seq_len, num_kv_heads_, head_dim_});
            v_raw = layer_spec_.use_k_eq_v
                        ? k_raw
                        : v_proj_->forward(runtime, hs_mut)->view({seq_len, num_kv_heads_, head_dim_});
        }

        infinilm::runtime::Tensor k;
        if (!layer_spec_.use_k_eq_v && k_raw->is_contiguous()) {
            auto k_flat = k_raw->view({k_raw->numel() / head_dim_, head_dim_});
            infinilm::execution::submit<infini::ops::RmsNorm>(
                runtime, infini::ops::Config::Automatic(),
                k_flat, k_norm_->weight(), static_cast<float>(rms_norm_eps_), k_flat);
            k = k_raw;
        } else {
            k = apply_rmsnorm_last_dim_(runtime, k_raw, k_norm_->weight());
        }
        rope_->forward_qk(runtime, q, k, positions, true);

        infinilm::runtime::Tensor v;
        if (v_raw->is_contiguous()) {
            auto v_flat = v_raw->view({v_raw->numel() / head_dim_, head_dim_});
            infinilm::execution::submit<infini::ops::RmsNorm>(
                runtime, infini::ops::Config::Automatic(),
                v_flat, v_norm_ones_, static_cast<float>(rms_norm_eps_), v_flat);
            v = v_raw;
        } else {
            v = apply_rmsnorm_last_dim_(runtime, v_raw, v_norm_ones_);
        }

        const auto &slot_mapping = attn_metadata.slot_mapping.value();
        const auto paged_config = infinilm::execution::paged_cache_checks::validate(
            runtime, k_cache_layer, v_cache_layer, k, v, slot_mapping);
        if (paged_config) {
            const auto paged_tokens = slot_mapping->size(0);
            const infini::ops::Tensor paged_scale{
                nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
            const std::string paged_mode{"auto"};
            for (infinilm::runtime::Size start = 0; start < paged_tokens;) {
                const auto count = std::min<infinilm::runtime::Size>(32768, paged_tokens - start);
                auto pk = k->narrow({{0, start, count}});
                auto pv = v->narrow({{0, start, count}});
                auto ps = slot_mapping->narrow({{0, start, count}});
                infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                    pk, pv, ps, paged_scale, paged_scale, paged_mode, k_cache_layer, v_cache_layer);
                start += count;
            }
        }
    } else {
        q = rope_->forward(runtime, q, positions, true);
    }

    const auto &total_seqlens = attn_metadata.total_sequence_lengths.value();
    const auto &block_tables = attn_metadata.block_tables.value();
    const size_t num_reqs = total_seqlens->shape()[0];
    const bool is_prefill = (seq_len != num_reqs);
    constexpr double kGemma4AttnScale = 1.0;

    infinilm::runtime::Tensor attn_output;

    const bool use_flash_attn = (head_dim_ <= 256)
                                && !(device_.type() == infinilm::runtime::Device::Type::kMars && head_dim_ >= 256);
    if (use_flash_attn) {
        attn_output = infinilm::runtime::Tensor::empty(
            runtime, {seq_len, num_heads_, head_dim_}, q->dtype());
        if (is_prefill) {
            auto prefill_q = q->is_contiguous() ? q : q->contiguous(runtime);
            auto prefill_bt = block_tables->is_contiguous() ? block_tables : block_tables->contiguous(runtime);
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(),
                prefill_q, k_cache_layer, v_cache_layer,
                attn_metadata.input_offsets.value(), attn_metadata.cu_seqlens.value(),
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{prefill_bt},
                static_cast<int64_t>(attn_metadata.max_query_length),
                static_cast<int64_t>(attn_metadata.max_sequence_length),
                0.0, std::optional<double>{kGemma4AttnScale}, true, window_size_, 0.0, false, false,
                attn_output,
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{});
        } else {
            auto q_4d = q->view({seq_len, 1, num_heads_, head_dim_});
            auto out_4d = attn_output->view({seq_len, 1, num_heads_, head_dim_});
            const auto kv_bound = infinilm::layers::attention::detail::check_kvcache(
                runtime, out_4d, q_4d, k_cache_layer, v_cache_layer, total_seqlens, block_tables,
                std::nullopt, attn_metadata.logical_kv_upper_bound);
            infini::ops::FlashAttnWithKvcacheConfig kv_config(kv_bound);
            kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
            const std::optional<infinilm::runtime::Tensor> kv_none;
            infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                kv_config, q_4d, k_cache_layer, v_cache_layer,
                kv_none, kv_none, kv_none, kv_none,
                std::optional<infinilm::runtime::Tensor>{total_seqlens}, kv_none, kv_none,
                std::optional<infinilm::runtime::Tensor>{block_tables}, kv_none,
                std::optional<double>{kGemma4AttnScale}, true, window_size_, double{0.0}, true,
                int64_t{0}, false, out_4d, kv_none);
        }
    } else {
        // head_dim > 256 (e.g. Gemma 4 full_attention global_head_dim=512):
        // InfiniOps FlashAttn base supports() caps non-MLA head_dim at 256.
        // Gather per-request KV from paged cache and compute exact GQA attention via Gemm + Softmax.
        PagedHostMetadata local_meta;
        PagedHostMetadata *meta = host_meta ? host_meta : &local_meta;
        if (!meta->valid) {
            meta->seqlens = read_i32_vec(runtime, total_seqlens);
            meta->block_tables = read_i32_vec(runtime, block_tables);
            meta->max_blocks_per_req = block_tables->size(1);
            if (is_prefill && attn_metadata.input_offsets.has_value()) {
                meta->q_offs = read_i32_vec(runtime, attn_metadata.input_offsets.value());
            } else {
                meta->q_offs.resize(num_reqs + 1);
                for (size_t r = 0; r <= num_reqs; ++r) {
                    meta->q_offs[r] = static_cast<int32_t>(r);
                }
            }
            meta->valid = true;
        }
        const auto &seqlens_host = meta->seqlens;
        const auto &bt_host = meta->block_tables;
        const auto &q_offs_host = meta->q_offs;
        const size_t max_blocks_per_req = meta->max_blocks_per_req;

        if (num_reqs == 1) {
            const size_t kv_len = static_cast<size_t>(seqlens_host[0]);
            size_t kv_start = 0;
            if (seq_len == 1 && window_size_[0] >= 0) {
                const size_t max_win = static_cast<size_t>(window_size_[0]) + 1;
                if (kv_len > max_win) {
                    kv_start = kv_len - max_win;
                }
            }
            infinilm::runtime::Tensor k_hsd;
            infinilm::runtime::Tensor v_hsd;
            const size_t src_idx = layer_spec_.kv_source_layer_idx;
            auto it = meta->cached_kv_by_source.find(src_idx);
            if (it != meta->cached_kv_by_source.end()
                && it->second.kv_start == kv_start
                && it->second.kv_len == kv_len) {
                k_hsd = it->second.k;
                v_hsd = it->second.v;
            } else {
                auto [k_seq, v_seq] = gather_paged_kv_for_req(
                    runtime, k_cache_layer, v_cache_layer, bt_host.data(),
                    kv_start, kv_len, num_kv_heads_, head_dim_);
                const size_t out_len = kv_len - kv_start;
                k_hsd = (num_kv_heads_ == 1 && k_seq->is_contiguous())
                            ? k_seq->view({1, out_len, head_dim_})
                            : (k_seq->is_contiguous()
                                   ? k_seq->permute({1, 0, 2})
                                   : k_seq->permute({1, 0, 2})->contiguous(runtime)->view({num_kv_heads_, out_len, head_dim_}));
                v_hsd = (num_kv_heads_ == 1 && v_seq->is_contiguous())
                            ? v_seq->view({1, out_len, head_dim_})
                            : (v_seq->is_contiguous()
                                   ? v_seq->permute({1, 0, 2})
                                   : v_seq->permute({1, 0, 2})->contiguous(runtime)->view({num_kv_heads_, out_len, head_dim_}));
                if (host_meta != nullptr) {
                    meta->cached_kv_by_source[src_idx] = CachedPagedKV{k_hsd, v_hsd, kv_start, kv_len};
                }
            }
            attn_output = compute_generic_sdpa_single(
                runtime, q, k_hsd, v_hsd, num_heads_, num_kv_heads_, head_dim_,
                static_cast<float>(kGemma4AttnScale), window_size_, /*kv_already_hsd=*/true,
                host_meta ? &meta->cached_attn_masks : nullptr);
        } else {
            attn_output = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, num_heads_, head_dim_}, q->dtype());
            for (size_t r = 0; r < num_reqs; ++r) {
                const size_t q_start = static_cast<size_t>(q_offs_host[r]);
                const size_t q_len = static_cast<size_t>(q_offs_host[r + 1] - q_offs_host[r]);
                const size_t kv_len = static_cast<size_t>(seqlens_host[r]);
                size_t kv_start = 0;
                if (q_len == 1 && window_size_[0] >= 0) {
                    const size_t max_win = static_cast<size_t>(window_size_[0]) + 1;
                    if (kv_len > max_win) {
                        kv_start = kv_len - max_win;
                    }
                }
                auto q_r = q->narrow({{0, q_start, q_len}});
                auto [k_seq, v_seq] = gather_paged_kv_for_req(
                    runtime, k_cache_layer, v_cache_layer,
                    bt_host.data() + r * max_blocks_per_req,
                    kv_start, kv_len, num_kv_heads_, head_dim_);
                auto out_r = compute_generic_sdpa_single(
                    runtime, q_r, k_seq, v_seq, num_heads_, num_kv_heads_, head_dim_,
                    static_cast<float>(kGemma4AttnScale), window_size_);
                attn_output->narrow({{0, q_start, q_len}})->copy_from(runtime, out_r);
            }
        }
    }

    auto out_3d = attn_output->view({1, seq_len, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, out_3d);
}

infinilm::runtime::Tensor Gemma4Attention::forward_static_(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const auto &attn_metadata = forward_context.attn_metadata;
    auto hs_mut = hidden_states;

    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);

    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor k_raw;
    infinilm::runtime::Tensor v_raw;
    if (qkv_proj_) {
        if (batch_size * seq_len == 1) {
            auto qkv = qkv_proj_->forward(runtime, hs_mut);
            const size_t q_dim_tot = num_heads_ * head_dim_;
            const size_t kv_dim_tot = num_kv_heads_ * head_dim_;
            auto flat = qkv->view({q_dim_tot + 2 * kv_dim_tot});
            q = flat->narrow({{0, 0, q_dim_tot}})->view({1, num_heads_, head_dim_});
            k_raw = flat->narrow({{0, q_dim_tot, kv_dim_tot}})->view({1, num_kv_heads_, head_dim_});
            v_raw = flat->narrow({{0, q_dim_tot + kv_dim_tot, kv_dim_tot}})->view({1, num_kv_heads_, head_dim_});
        } else {
            auto [q_t, k_t, v_t] = qkv_proj_->forward_split(runtime, hs_mut);
            auto q_c = q_t->is_contiguous() ? q_t : q_t->contiguous(runtime);
            auto k_c = k_t->is_contiguous() ? k_t : k_t->contiguous(runtime);
            auto v_c = v_t->is_contiguous() ? v_t : v_t->contiguous(runtime);
            q = q_c->view({batch_size * seq_len, num_heads_, head_dim_});
            k_raw = k_c->view({batch_size * seq_len, num_kv_heads_, head_dim_});
            v_raw = v_c->view({batch_size * seq_len, num_kv_heads_, head_dim_});
        }
    } else {
        q = q_proj_->forward(runtime, hs_mut)->view({batch_size * seq_len, num_heads_, head_dim_});
    }
    q = apply_rmsnorm_last_dim_(runtime, q, q_norm_->weight());
    auto pos_flat = positions->ndim() == 2 ? positions->view({batch_size * seq_len}) : positions;

    const size_t cache_pos = read_first_i32(
        runtime, attn_metadata.first_past_sequence_length, attn_metadata.past_sequence_lengths);
    const size_t total_seq_len = read_first_i32(
        runtime, attn_metadata.first_total_sequence_length, attn_metadata.total_sequence_lengths);

    auto &kv_cache = forward_context.kv_cache_vec.at(layer_spec_.kv_source_layer_idx);
    // Static KV cache shape: [2, max_batch, num_kv_heads, max_cache_len, head_dim]
    auto k_cache_full = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_full = kv_cache->narrow({{0, 1, 1}})->squeeze(0);

    if (!layer_spec_.is_kv_shared) {
        if (!qkv_proj_) {
            k_raw = k_proj_->forward(runtime, hs_mut)->view({batch_size * seq_len, num_kv_heads_, head_dim_});
            v_raw = layer_spec_.use_k_eq_v
                        ? k_raw
                        : v_proj_->forward(runtime, hs_mut)->view({batch_size * seq_len, num_kv_heads_, head_dim_});
        }

        auto k = apply_rmsnorm_last_dim_(runtime, k_raw, k_norm_->weight());
        rope_->forward_qk(runtime, q, k, pos_flat, true);
        auto v = apply_rmsnorm_last_dim_(runtime, v_raw, v_norm_ones_);

        auto k_bhsd = k->view({batch_size, seq_len, num_kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);
        auto v_bhsd = v->view({batch_size, seq_len, num_kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

        k_cache_full->narrow({{0, 0, batch_size}, {2, cache_pos, seq_len}})->copy_from(runtime, k_bhsd);
        v_cache_full->narrow({{0, 0, batch_size}, {2, cache_pos, seq_len}})->copy_from(runtime, v_bhsd);
    } else {
        q = rope_->forward(runtime, q, pos_flat, true);
    }

    constexpr double kGemma4AttnScale = 1.0;
    infinilm::runtime::Tensor attn_out;

    const bool use_flash_attn = (head_dim_ <= 256)
                                && !(device_.type() == infinilm::runtime::Device::Type::kMars && head_dim_ >= 256);
    if (use_flash_attn) {
        auto k_total = k_cache_full->narrow({{0, 0, batch_size}, {2, 0, total_seq_len}})
                           ->permute({0, 2, 1, 3})
                           ->contiguous(runtime)
                           ->view({batch_size * total_seq_len, num_kv_heads_, head_dim_});
        auto v_total = v_cache_full->narrow({{0, 0, batch_size}, {2, 0, total_seq_len}})
                           ->permute({0, 2, 1, 3})
                           ->contiguous(runtime)
                           ->view({batch_size * total_seq_len, num_kv_heads_, head_dim_});

        std::vector<int32_t> q_offs(batch_size + 1), k_offs(batch_size + 1);
        for (size_t i = 0; i <= batch_size; ++i) {
            q_offs[i] = static_cast<int32_t>(i * seq_len);
            k_offs[i] = static_cast<int32_t>(i * total_seq_len);
        }
        auto cu_q = infinilm::runtime::Tensor::empty(runtime, {batch_size + 1}, infinilm::runtime::DataType::kInt32);
        auto cu_k = infinilm::runtime::Tensor::empty(runtime, {batch_size + 1}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(cu_q->data(), q_offs.data(), q_offs.size() * sizeof(int32_t), false);
        runtime.memcpyH2D(cu_k->data(), k_offs.data(), k_offs.size() * sizeof(int32_t), false);

        auto q_cont = q->is_contiguous() ? q : q->contiguous(runtime);
        attn_out = infinilm::runtime::Tensor::empty(runtime, {batch_size * seq_len, num_heads_, head_dim_}, q->dtype());

        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Config::Automatic(),
            q_cont, k_total, v_total, cu_q, cu_k,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(seq_len), static_cast<int64_t>(total_seq_len),
            0.0, std::optional<double>{kGemma4AttnScale}, true, window_size_, 0.0, false, false,
            attn_out,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{});
    } else {
        attn_out = infinilm::runtime::Tensor::empty(runtime, {batch_size * seq_len, num_heads_, head_dim_}, q->dtype());
        for (size_t b = 0; b < batch_size; ++b) {
            auto q_b = q->narrow({{0, b * seq_len, seq_len}});
            auto k_b = k_cache_full->narrow({{0, b, 1}, {2, 0, total_seq_len}})
                           ->squeeze(0)
                           ->permute({1, 0, 2})
                           ->contiguous(runtime);
            auto v_b = v_cache_full->narrow({{0, b, 1}, {2, 0, total_seq_len}})
                           ->squeeze(0)
                           ->permute({1, 0, 2})
                           ->contiguous(runtime);
            auto out_b = compute_generic_sdpa_single(
                runtime, q_b, k_b, v_b, num_heads_, num_kv_heads_, head_dim_,
                static_cast<float>(kGemma4AttnScale), window_size_);
            attn_out->narrow({{0, b * seq_len, seq_len}})->copy_from(runtime, out_b);
        }
    }

    auto out_3d = attn_out->view({batch_size, seq_len, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, out_3d);
}

} // namespace infinilm::models::gemma4
