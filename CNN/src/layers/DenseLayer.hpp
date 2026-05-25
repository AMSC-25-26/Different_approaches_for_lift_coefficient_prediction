#ifndef DENSELAYER_HPP
#define DENSELAYER_HPP

#include "Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include <memory> // TODO check if we need this include
#include <vector>

class DenseLayer : public Layer {
    private:
    int _input_features;
    int _output_features;

    std::shared_ptr<Tensor> _weights;
    std::shared_ptr<Tensor> _biases;

    std::shared_ptr<Tensor> _input_cache; // cache the input for use in backward pass


    public:
    DenseLayer(int input_features, int output_features);

    std::shared_ptr<Tensor> forward(const std::vector<std::shared_ptr<Tensor>> &inputs) override;
    std::vector<std::shared_ptr<Tensor>> backward(std::shared_ptr<Tensor> grad_output) override;

    void update_weights(std::shared_ptr<Optimizer> optimizer) override;
    
    std::pair<float*,float*> get_weights_and_grads() override;
    std::pair<float*,float*> get_biases_and_grads();
    std::shared_ptr<Tensor> get_weights_tensor();
    std::shared_ptr<Tensor> get_biases_tensor();
};

#endif // DENSELAYER_HPP