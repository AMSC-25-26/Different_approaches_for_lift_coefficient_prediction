#include "AdamOptimizer.hpp"
#include <cmath>
#include <stdexcept>

AdamOptimizer::AdamOptimizer(float learning_rate,
                             float beta1,
                             float beta2,
                             float epsilon,
                             float weight_decay)
    : _learning_rate(learning_rate),
      _beta1(beta1),
      _beta2(beta2),
      _epsilon(epsilon),
      _weight_decay(weight_decay) {
    if (_learning_rate <= 0.0f) {
        throw std::invalid_argument("Adam learning_rate must be positive.");
    }
    if (_beta1 < 0.0f || _beta1 >= 1.0f) {
        throw std::invalid_argument("Adam beta1 must be in [0, 1).");
    }
    if (_beta2 < 0.0f || _beta2 >= 1.0f) {
        throw std::invalid_argument("Adam beta2 must be in [0, 1).");
    }
    if (_epsilon <= 0.0f) {
        throw std::invalid_argument("Adam epsilon must be positive.");
    }
}

void AdamOptimizer::apply_gradients(float* weights, float* grads, size_t size) {
    if (!weights || !grads) {
        return;
    }
    if (size == 0) {
        return;
    }

    AdamState& state = _state_by_param_ptr[weights];

    if (state.m.size() != size || state.v.size() != size) {
        state.m.assign(size, 0.0f);
        state.v.assign(size, 0.0f);
        state.timestep = 0;
    }

    state.timestep += 1;

    const float bias_corr1 = 1.0f - std::pow(_beta1, static_cast<float>(state.timestep));
    const float bias_corr2 = 1.0f - std::pow(_beta2, static_cast<float>(state.timestep));

    for (size_t i = 0; i < size; ++i) {
        float grad = grads[i];
        if (_weight_decay != 0.0f) {
            grad += _weight_decay * weights[i];
        }

        state.m[i] = _beta1 * state.m[i] + (1.0f - _beta1) * grad;
        state.v[i] = _beta2 * state.v[i] + (1.0f - _beta2) * grad * grad;

        const float m_hat = state.m[i] / bias_corr1;
        const float v_hat = state.v[i] / bias_corr2;

        weights[i] -= _learning_rate * m_hat / (std::sqrt(v_hat) + _epsilon);
        grads[i] = 0.0f;
    }
}