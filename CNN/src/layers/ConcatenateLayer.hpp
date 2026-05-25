#ifndef CONCATENATELAYER_HPP
#define CONCATENATELAYER_HPP

#include "Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include <memory>
#include <vector>

class ConcatenateLayer : public Layer {
    private:
    size_t _batch_size_cache;
    size_t _features_first_cache;
    size_t _features_second_cache;

    public:
    ConcatenateLayer();

    std::shared_ptr<Tensor> forward(const std::vector<std::shared_ptr<Tensor>>& inputs) override;
    std::vector<std::shared_ptr<Tensor>> backward(std::shared_ptr<Tensor> grad_output) override;

    void update_weights(std::shared_ptr<Optimizer> optimizer) override;
    
    std::pair<float*, float*> get_weights_and_grads() override;
    std::pair<float*, float*> get_biases_and_grads() override;

};

#endif // CONCATENATELAYER_HPP