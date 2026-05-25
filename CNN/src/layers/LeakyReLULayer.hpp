#ifndef LEAKYRELULAYER_HPP
#define LEAKYRELULAYER_HPP

#include "Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include <memory> // TODO check if we need this include
#include <vector>

class LeakyReLULayer : public Layer {
    private:
    float _alpha; // Slope for negative inputs

    std::shared_ptr<Tensor> _input_cache; // cache the input for use in backward pass

    public:
    LeakyReLULayer(float alpha = 0.05f);

    std::shared_ptr<Tensor> forward(const std::vector<std::shared_ptr<Tensor>> &inputs) override;
    std::vector<std::shared_ptr<Tensor>> backward(std::shared_ptr<Tensor> grad_output) override;

    void update_weights(std::shared_ptr<Optimizer> optimizer) override;
    
    std::pair<float*,float*> get_weights_and_grads() override;
    std::pair<float*,float*> get_biases_and_grads() override;
};

#endif // LEAKYRELULAYER_HPP