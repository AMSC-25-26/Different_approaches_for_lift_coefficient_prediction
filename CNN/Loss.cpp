#include "Loss.hpp"
#include <cmath>
#include <stdexcept>
#include <numbers>

namespace {
constexpr float kMaskLimitRad = 0.174533f;
constexpr float kTwoPi = std::numbers::pi_v<float> * 2.0f   ;
}

namespace Loss {

float simm_forward(const std::shared_ptr<Tensor>& preds,
                   const std::shared_ptr<Tensor>& targets,
                   const std::shared_ptr<Tensor>& alphas,
                   float lambda_val) {
    if (!preds || !targets || !alphas) {
        throw std::invalid_argument("Loss tensors must not be null.");
    }

    if (preds->size() != targets->size() || preds->size() != alphas->size()) {
        throw std::invalid_argument("preds, targets and alphas must have the same flattened size.");
    }

    const size_t n = preds->size();
    if (n == 0) {
        throw std::invalid_argument("Loss cannot be computed for empty tensors.");
    }

    float* pred_ptr = preds->get_data();
    float* target_ptr = targets->get_data();
    float* alpha_ptr = alphas->get_data();

    float data_term = 0.0f;
    float physics_term = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        const float pred = pred_ptr[i];
        const float target = target_ptr[i];
        const float alpha = alpha_ptr[i];

        const float data_diff = pred - target;
        data_term += data_diff * data_diff;

        const float mask = (std::abs(alpha) <= kMaskLimitRad) ? 1.0f : 0.0f;
        const float physics_diff = pred - (kTwoPi * alpha);
        physics_term += mask * physics_diff * physics_diff;
    }

    return (data_term / static_cast<float>(n)) + lambda_val * (physics_term / static_cast<float>(n));
}

std::shared_ptr<Tensor> simm_backward(const std::shared_ptr<Tensor>& preds,
                                      const std::shared_ptr<Tensor>& targets,
                                      const std::shared_ptr<Tensor>& alphas,
                                      float lambda_val) {
    if (!preds || !targets || !alphas) {
        throw std::invalid_argument("Loss tensors must not be null.");
    }

    if (preds->size() != targets->size() || preds->size() != alphas->size()) {
        throw std::invalid_argument("preds, targets and alphas must have the same flattened size.");
    }

    const size_t n = preds->size();
    if (n == 0) {
        throw std::invalid_argument("Loss gradient cannot be computed for empty tensors.");
    }

    auto grad = std::make_shared<Tensor>(preds->get_shape());

    float* pred_ptr = preds->get_data();
    float* target_ptr = targets->get_data();
    float* alpha_ptr = alphas->get_data();
    float* grad_ptr = grad->get_data();

    const float inv_n = 1.0f / static_cast<float>(n);

    for (size_t i = 0; i < n; ++i) {
        const float pred = pred_ptr[i];
        const float target = target_ptr[i];
        const float alpha = alpha_ptr[i];

        const float mask = (std::abs(alpha) <= kMaskLimitRad) ? 1.0f : 0.0f;

        const float grad_data = 2.0f * inv_n * (pred - target);
        const float grad_physics = 2.0f * lambda_val * mask * inv_n * (pred - (kTwoPi * alpha));
        grad_ptr[i] = grad_data + grad_physics;
    }

    return grad;
}

float cross_entropy_forward(const std::shared_ptr<Tensor>& logits,
                            const std::shared_ptr<Tensor>& targets) {
    if (!logits || !targets) {
        throw std::invalid_argument("Loss tensors must not be null.");
    }

    const std::vector<size_t> log_shape = logits->get_shape();
    const std::vector<size_t> tgt_shape = targets->get_shape();
    if (log_shape.size() != 2 || tgt_shape.size() != 2) {
        throw std::invalid_argument("Cross entropy expects 2D logits and targets.");
    }
    if (log_shape != tgt_shape) {
        throw std::invalid_argument("Logits and targets must have the same shape.");
    }

    const size_t batch = log_shape[0];
    const size_t classes = log_shape[1];
    if (batch == 0 || classes == 0) {
        throw std::invalid_argument("Cross entropy cannot be computed for empty tensors.");
    }

    float* log_ptr = logits->get_data();
    float* tgt_ptr = targets->get_data();
    float loss = 0.0f;

    for (size_t n = 0; n < batch; ++n) {
        const size_t row_offset = n * classes;
        float max_logit = log_ptr[row_offset];
        for (size_t c = 1; c < classes; ++c) {
            const float val = log_ptr[row_offset + c];
            if (val > max_logit) {
                max_logit = val;
            }
        }

        float sum_exp = 0.0f;
        for (size_t c = 0; c < classes; ++c) {
            sum_exp += std::exp(log_ptr[row_offset + c] - max_logit);
        }

        const float log_denom = std::log(sum_exp);
        for (size_t c = 0; c < classes; ++c) {
            const float target = tgt_ptr[row_offset + c];
            if (target > 0.0f) {
                const float log_prob = (log_ptr[row_offset + c] - max_logit) - log_denom;
                loss -= target * log_prob;
            }
        }
    }

    return loss / static_cast<float>(batch);
}

std::shared_ptr<Tensor> cross_entropy_backward(const std::shared_ptr<Tensor>& logits,
                                               const std::shared_ptr<Tensor>& targets) {
    if (!logits || !targets) {
        throw std::invalid_argument("Loss tensors must not be null.");
    }

    const std::vector<size_t> log_shape = logits->get_shape();
    const std::vector<size_t> tgt_shape = targets->get_shape();
    if (log_shape.size() != 2 || tgt_shape.size() != 2) {
        throw std::invalid_argument("Cross entropy expects 2D logits and targets.");
    }
    if (log_shape != tgt_shape) {
        throw std::invalid_argument("Logits and targets must have the same shape.");
    }

    const size_t batch = log_shape[0];
    const size_t classes = log_shape[1];
    if (batch == 0 || classes == 0) {
        throw std::invalid_argument("Cross entropy gradient cannot be computed for empty tensors.");
    }

    auto grad = std::make_shared<Tensor>(log_shape);
    float* log_ptr = logits->get_data();
    float* tgt_ptr = targets->get_data();
    float* grad_ptr = grad->get_data();


    for (size_t n = 0; n < batch; ++n) {
        const size_t row_offset = n * classes;
        float max_logit = log_ptr[row_offset];
        for (size_t c = 1; c < classes; ++c) {
            const float val = log_ptr[row_offset + c];
            if (val > max_logit) {
                max_logit = val;
            }
        }

        float sum_exp = 0.0f;
        for (size_t c = 0; c < classes; ++c) {
            sum_exp += std::exp(log_ptr[row_offset + c] - max_logit);
        }

        for (size_t c = 0; c < classes; ++c) {
            const float prob = std::exp(log_ptr[row_offset + c] - max_logit) / sum_exp;
            grad_ptr[row_offset + c] = (prob - tgt_ptr[row_offset + c]) / static_cast<float>(batch);
        }
    }

    return grad;
}

} // namespace Loss