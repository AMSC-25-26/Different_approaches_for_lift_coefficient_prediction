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

} // namespace Loss