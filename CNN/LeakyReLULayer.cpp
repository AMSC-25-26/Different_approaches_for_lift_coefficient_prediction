#include "LeakyReLULayer.hpp"
#include <cmath>
#include <random>
#include <stdexcept>

//* Constructor
LeakyReLULayer::LeakyReLULayer(float alpha)
    : _alpha(alpha) {
    _layer_name = "LeakyReLULayer( " + std::to_string(alpha) + " )";
}

std::shared_ptr<Tensor> LeakyReLULayer::forward(const std::vector<std::shared_ptr<Tensor>> &inputs) {
    if (inputs.size() != 1) {
        throw std::invalid_argument("LeakyReLULayer expects exactly one input tensor.");
    }

    _input_cache = inputs[0]; // cache the input for use in backward pass
    const std::vector<size_t> &input_shape = _input_cache->get_shape();
    
    auto output = std::make_shared<Tensor>(input_shape);

    float *in_ptr = _input_cache->get_data();
    float *out_ptr = output->get_data();

    // apply Leaky ReLU activation function
    for (size_t i = 0; i < output->size(); ++i) {
        out_ptr[i] = (in_ptr[i] > 0.0f) ? in_ptr[i] : _alpha * in_ptr[i];
    }

    return output;
}

std::vector<std::shared_ptr<Tensor>> LeakyReLULayer::backward(std::shared_ptr<Tensor> grad_output) {
    
    auto grad_input = std::make_shared<Tensor>(_input_cache->get_shape());
    float *dout_ptr = grad_output->get_data();
    float *din_ptr = grad_input->get_data();
    float *cache_ptr = _input_cache->get_data();

    // grad_input = grad_output * derivative of Leaky ReLU
    for (size_t i = 0; i < grad_input->size(); ++i) {
        din_ptr[i] = dout_ptr[i] * ((cache_ptr[i] > 0.0f) ? 1.0f : _alpha);
    }

    return {grad_input};
}

void LeakyReLULayer::update_weights(std::shared_ptr<Optimizer> optimizer) {
    // No weights to update in LeakyReLULayer
}

std::pair<float*,float*> LeakyReLULayer::get_weights_and_grads() {
    return {nullptr, nullptr};
}

std::pair<float*,float*> LeakyReLULayer::get_biases_and_grads() {
    return {nullptr, nullptr};
}