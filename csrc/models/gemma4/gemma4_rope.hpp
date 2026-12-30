#pragma once

#include "gemma4_config.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4RoPE {
public:
    Gemma4RoPE(infinilm::runtime::Runtime &runtime,
               const Gemma4RopeSpec &spec,
               size_t max_position_embeddings,
               infinilm::runtime::DataType dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x,
                                      const infinilm::runtime::Tensor &positions,
                                      bool in_place = false) const;

    void forward_qk(infinilm::runtime::Runtime &runtime,
                    infinilm::runtime::Tensor &q,
                    infinilm::runtime::Tensor &k,
                    const infinilm::runtime::Tensor &positions,
                    bool in_place = true) const;

    size_t head_dim() const { return head_dim_; }

private:
    size_t head_dim_{0};
    size_t max_seq_len_{0};
    infinilm::runtime::DataType dtype_;
    infinilm::runtime::Device device_;
    std::shared_ptr<infinilm::runtime::Runtime> owner_;
    infinilm::runtime::Tensor cos_sin_cache_;
    infinilm::runtime::Tensor cos_cache_;
    infinilm::runtime::Tensor sin_cache_;
};

} // namespace infinilm::models::gemma4
