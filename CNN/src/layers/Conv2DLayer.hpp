#ifndef CONV2DLAYER_HPP
#define CONV2DLAYER_HPP

#include "Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include <memory>
#include <utility>
#include <vector>

class Conv2DLayer : public Layer {
    private:
    int _in_channels;
    int _out_channels;
    int _kernel_size;
    int _stride;
    int _padding;

    std::shared_ptr<Tensor> _weights; // [out_channels, in_channels, kernel, kernel]
    std::shared_ptr<Tensor> _biases;  // [out_channels]

    std::shared_ptr<Tensor> _input_cache; // [batch, in_channels, h, w]

    public:
    Conv2DLayer(int in_channels,
                int out_channels,
                int kernel_size,
                int stride = 1,
                int padding = 0);

    std::shared_ptr<Tensor> forward(const std::vector<std::shared_ptr<Tensor>>& inputs) override;
    std::vector<std::shared_ptr<Tensor>> backward(std::shared_ptr<Tensor> grad_output) override;

    void update_weights(std::shared_ptr<Optimizer> optimizer) override;

    std::pair<float*, float*> get_weights_and_grads() override;
    std::pair<float*, float*> get_biases_and_grads();
    std::shared_ptr<Tensor> get_weights_tensor();
    std::shared_ptr<Tensor> get_biases_tensor();
};

#endif // CONV2DLAYER_HPP