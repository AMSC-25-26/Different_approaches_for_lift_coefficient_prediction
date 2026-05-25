#ifndef FLATTENLAYER_HPP
#define FLATTENLAYER_HPP

#include "Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include <memory>
#include <vector>

class FlattenLayer : public Layer {
    private:
    std::vector<size_t> _input_shape_cache;

    public:
    FlattenLayer();

    std::shared_ptr<Tensor> forward(const std::vector<std::shared_ptr<Tensor>>& inputs) override;
    std::vector<std::shared_ptr<Tensor>> backward(std::shared_ptr<Tensor> grad_output) override;

    void update_weights(std::shared_ptr<Optimizer> optimizer) override;

    std::pair<float*, float*> get_weights_and_grads() override;
    std::pair<float*, float*> get_biases_and_grads() override;
};

#endif // FLATTENLAYER_HPP