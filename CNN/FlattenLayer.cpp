#include "FlattenLayer.hpp"
#include <stdexcept>

FlattenLayer::FlattenLayer() {
    _layer_name = "FlattenLayer";
}

std::shared_ptr<Tensor> FlattenLayer::forward(const std::vector<std::shared_ptr<Tensor>>& inputs) {
    if (inputs.size() != 1 || !inputs[0]) {
        throw std::invalid_argument("FlattenLayer expects exactly one non-null input tensor.");
    }

    const std::shared_ptr<Tensor>& input = inputs[0];
    _input_shape_cache = input->get_shape();

    if (_input_shape_cache.size() != 4) {
        throw std::invalid_argument("FlattenLayer forward expects a 4D tensor [batch, channels, height, width].");
    }

    const size_t batch_size = _input_shape_cache[0];
    const size_t channels = _input_shape_cache[1];
    const size_t height = _input_shape_cache[2];
    const size_t width = _input_shape_cache[3];
    const size_t flat_features = channels * height * width;

    auto output = std::make_shared<Tensor>(std::vector<size_t>{batch_size, flat_features});

    float* in_ptr = input->get_data();
    float* out_ptr = output->get_data();
    for (size_t i = 0; i < input->size(); ++i) {
        out_ptr[i] = in_ptr[i];
    }

    return output;
}

std::vector<std::shared_ptr<Tensor>> FlattenLayer::backward(std::shared_ptr<Tensor> grad_output) {
    if (!grad_output) {
        throw std::invalid_argument("FlattenLayer backward received null grad_output.");
    }
    if (_input_shape_cache.empty()) {
        throw std::invalid_argument("FlattenLayer backward called before forward.");
    }

    const std::vector<size_t> grad_shape = grad_output->get_shape();
    if (grad_shape.size() != 2) {
        throw std::invalid_argument("FlattenLayer backward expects a 2D gradient tensor.");
    }

    const size_t batch_size = _input_shape_cache[0];
    const size_t flat_features = _input_shape_cache[1] * _input_shape_cache[2] * _input_shape_cache[3];

    if (grad_shape[0] != batch_size || grad_shape[1] != flat_features) {
        throw std::invalid_argument("FlattenLayer backward gradient shape mismatch.");
    }

    auto grad_input = std::make_shared<Tensor>(_input_shape_cache);
    float* grad_out_ptr = grad_output->get_data();
    float* grad_in_ptr = grad_input->get_data();

    for (size_t i = 0; i < grad_output->size(); ++i) {
        grad_in_ptr[i] = grad_out_ptr[i];
    }

    return {grad_input};
}

void FlattenLayer::update_weights(std::shared_ptr<Optimizer> optimizer) {
    // FlattenLayer has no trainable parameters.
}

std::pair<float*, float*> FlattenLayer::get_weights_and_grads() {
    return {nullptr, nullptr};
}

std::pair<float*, float*> FlattenLayer::get_biases_and_grads() {
    return {nullptr, nullptr};
}