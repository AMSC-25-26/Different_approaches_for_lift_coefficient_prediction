#ifndef ADAMOPTIMIZER_HPP
#define ADAMOPTIMIZER_HPP

#include "Optimizer.hpp"
#include <cstdint>
#include <unordered_map>
#include <vector>

class AdamOptimizer : public Optimizer {
    private:
    struct AdamState {
        std::vector<float> m;
        std::vector<float> v;
        size_t timestep = 0;
    };

    float _learning_rate;
    float _beta1;
    float _beta2;
    float _epsilon;
    float _weight_decay;

    std::unordered_map<float*, AdamState> _state_by_param_ptr;

    public:
    AdamOptimizer(float learning_rate = 1e-3f,
                  float beta1 = 0.9f,
                  float beta2 = 0.999f,
                  float epsilon = 1e-8f,
                  float weight_decay = 0.0f);

    void apply_gradients(float* weights, float* grads, size_t size) override;
};

#endif // ADAMOPTIMIZER_HPP