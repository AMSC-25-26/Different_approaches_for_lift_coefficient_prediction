#ifndef OPTIMIZER_HPP
#define OPTIMIZER_HPP

#include <cstddef>

class Optimizer {
    public:
    virtual ~Optimizer() = default;

    virtual void apply_gradients(float* weights, float* grads, size_t size) = 0; // pure virtual method for performing an optimization step
};

#endif // OPTIMIZER_HPP