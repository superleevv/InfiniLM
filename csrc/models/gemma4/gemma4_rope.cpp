#include "gemma4_rope.hpp"

#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include <base/copy.h>
#include <base/rotary_embedding.h>
#include <base/separate_table_rope.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

template <typename T>
std::vector<T> pack_cos_sin(const std::vector<T> &cos_vals, const std::vector<T> &sin_vals,
                            size_t seq_len, size_t half_dim) {
    std::vector<T> packed(seq_len * half_dim * 2);
    for (size_t pos = 0; pos < seq_len; ++pos) {
        T *row = packed.data() + pos * half_dim * 2;
        std::memcpy(row, cos_vals.data() + pos * half_dim, half_dim * sizeof(T));
        std::memcpy(row + half_dim, sin_vals.data() + pos * half_dim, half_dim * sizeof(T));
    }
    return packed;
}

} // namespace

Gemma4RoPE::Gemma4RoPE(infinilm::runtime::Runtime &runtime,
                       const Gemma4RopeSpec &spec,
                       size_t max_position_embeddings,
                       infinilm::runtime::DataType dtype)
    : head_dim_(spec.head_dim),
      max_seq_len_(max_position_embeddings),
      dtype_(dtype),
      device_(runtime.device()),
      owner_(runtime.shared_from_this()) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;

    if (head_dim_ < 2 || head_dim_ % 2 != 0 || max_seq_len_ == 0) {
        throw std::invalid_argument("Gemma4RoPE requires even head_dim and positive max_seq_len");
    }

    const size_t half_dim = head_dim_ / 2;
    std::vector<float> inv_freq(half_dim, 0.0f);

    if (spec.rope_type == "proportional") {
        // Exact match to HF _compute_proportional_rope_parameters:
        // rope_angles = int(partial_rotary_factor * head_dim // 2)
        // exponent denominator is full head_dim; tail (nope_angles) stays 0.0.
        const size_t rope_angles = static_cast<size_t>(
            std::floor(spec.partial_rotary_factor * static_cast<double>(head_dim_) / 2.0));
        const size_t clamped_angles = std::min(rope_angles, half_dim);
        for (size_t j = 0; j < clamped_angles; ++j) {
            const double exponent = static_cast<double>(2 * j) / static_cast<double>(head_dim_);
            inv_freq[j] = static_cast<float>((1.0 / std::pow(spec.rope_theta, exponent)) / spec.factor);
        }
    } else if (spec.rope_type == "default" || spec.rope_type == "linear") {
        const double scale_factor = (spec.rope_type == "linear") ? spec.factor : 1.0;
        for (size_t j = 0; j < half_dim; ++j) {
            const double exponent = static_cast<double>(2 * j) / static_cast<double>(head_dim_);
            inv_freq[j] = static_cast<float>((1.0 / std::pow(spec.rope_theta, exponent)) / scale_factor);
        }
    } else {
        throw std::invalid_argument("Gemma4RoPE unsupported rope_type: " + spec.rope_type);
    }

    std::vector<float> cos_f32(max_seq_len_ * half_dim);
    std::vector<float> sin_f32(max_seq_len_ * half_dim);
    for (size_t pos = 0; pos < max_seq_len_; ++pos) {
        const float p = static_cast<float>(pos);
        float *c_row = cos_f32.data() + pos * half_dim;
        float *s_row = sin_f32.data() + pos * half_dim;
        for (size_t j = 0; j < half_dim; ++j) {
            const float angle = p * inv_freq[j];
            c_row[j] = std::cos(angle);
            s_row[j] = std::sin(angle);
        }
    }

    const bool use_packed = (device_.type() != Device::Type::kCpu);
    if (use_packed) {
        cos_sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, head_dim_}, dtype_);
    } else {
        cos_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, half_dim}, dtype_);
        sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, half_dim}, dtype_);
    }

    const Device cpu_dev(Device::Type::kCpu, 0);
    auto upload = [&](auto &c_vec, auto &s_vec) {
        if (use_packed) {
            auto packed = pack_cos_sin(c_vec, s_vec, max_seq_len_, half_dim);
            auto host = Tensor::from_blob(packed.data(), {max_seq_len_, head_dim_}, dtype_, cpu_dev);
            cos_sin_cache_->copy_from(runtime, host);
        } else {
            auto c_host = Tensor::from_blob(c_vec.data(), {max_seq_len_, half_dim}, dtype_, cpu_dev);
            auto s_host = Tensor::from_blob(s_vec.data(), {max_seq_len_, half_dim}, dtype_, cpu_dev);
            cos_cache_->copy_from(runtime, c_host);
            sin_cache_->copy_from(runtime, s_host);
        }
    };

    if (dtype_ == DataType::kFloat32) {
        upload(cos_f32, sin_f32);
    } else if (dtype_ == DataType::kBFloat16) {
        std::vector<uint16_t> c_bf16(cos_f32.size());
        std::vector<uint16_t> s_bf16(sin_f32.size());
        for (size_t i = 0; i < cos_f32.size(); ++i) {
            c_bf16[i] = f32_to_bf16(cos_f32[i]);
            s_bf16[i] = f32_to_bf16(sin_f32[i]);
        }
        upload(c_bf16, s_bf16);
    } else if (dtype_ == DataType::kFloat16) {
        std::vector<uint16_t> c_f16(cos_f32.size());
        std::vector<uint16_t> s_f16(sin_f32.size());
        for (size_t i = 0; i < cos_f32.size(); ++i) {
            c_f16[i] = f32_to_fp16(cos_f32[i]);
            s_f16[i] = f32_to_fp16(sin_f32[i]);
        }
        upload(c_f16, s_f16);
    } else {
        throw std::invalid_argument("Gemma4RoPE requires floating dtype");
    }

    if (device_.type() != Device::Type::kCpu) {
        runtime.syncStream();
    }
}

infinilm::runtime::Tensor Gemma4RoPE::forward(infinilm::runtime::Runtime &runtime,
                                              const infinilm::runtime::Tensor &x,
                                              const infinilm::runtime::Tensor &positions,
                                              bool in_place) const {
    runtime.assertOwnerThread();
    infinilm::runtime::Tensor y;
    if (in_place) {
        y = x;
    } else {
        y = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
        if (cos_sin_cache_) {
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Config::Automatic(),
                x, false, y);
        }
    }

    if (cos_sin_cache_) {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Config::Automatic(),
            positions, y, std::optional<infinilm::runtime::Tensor>{}, cos_sin_cache_,
            static_cast<int64_t>(head_dim_), true /* is_neox */, int64_t{0}, false);
        INFINILM_TRACE_OP(RotaryEmbedding, y);
        return y;
    }

    infinilm::execution::submit<infini::ops::SeparateTableRope>(
        runtime, infinilm::execution::RecordingPolicy::HostOnly,
        infini::ops::Config::Automatic(),
        x, positions, sin_cache_, cos_cache_, true /* is_neox */, y);
    INFINILM_TRACE_OP(RoPE, y);
    return y;
}

void Gemma4RoPE::forward_qk(infinilm::runtime::Runtime &runtime,
                            infinilm::runtime::Tensor &q,
                            infinilm::runtime::Tensor &k,
                            const infinilm::runtime::Tensor &positions,
                            bool in_place) const {
    runtime.assertOwnerThread();
    if (!cos_sin_cache_) {
        q = forward(runtime, q, positions, in_place);
        k = forward(runtime, k, positions, in_place);
        return;
    }
    infinilm::runtime::Tensor q_out = q;
    infinilm::runtime::Tensor k_out = k;
    if (!in_place) {
        q_out = infinilm::runtime::Tensor::empty(runtime, q->shape(), q->dtype());
        k_out = infinilm::runtime::Tensor::empty(runtime, k->shape(), k->dtype());
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Config::Automatic(), q, false, q_out);
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Config::Automatic(), k, false, k_out);
    }
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::Config::Automatic(),
        positions, q_out, std::optional<infinilm::runtime::Tensor>{k_out}, cos_sin_cache_,
        static_cast<int64_t>(head_dim_), true /* is_neox */, int64_t{0}, false);
    INFINILM_TRACE_OP(RotaryEmbedding, q_out);
    q = std::move(q_out);
    k = std::move(k_out);
}

} // namespace infinilm::models::gemma4
