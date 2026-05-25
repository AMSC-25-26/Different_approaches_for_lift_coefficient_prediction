#include "ConcatenateLayer.hpp"
#include <stdexcept>

ConcatenateLayer::ConcatenateLayer()
    : _batch_size_cache(0), _features_first_cache(0), _features_second_cache(0) {
    _layer_name = "ConcatenateLayer";
}

std::shared_ptr<Tensor> ConcatenateLayer::forward(const std::vector<std::shared_ptr<Tensor>>& inputs) {
    if (inputs.size() != 2 || !inputs[0] || !inputs[1]) {
        throw std::invalid_argument("ConcatenateLayer expects exactly two non-null input tensors.");
    }

    const std::vector<size_t> shape_a = inputs[0]->get_shape();
    const std::vector<size_t> shape_b = inputs[1]->get_shape();

    if (shape_a.size() != 2 || shape_b.size() != 2) {
        throw std::invalid_argument("ConcatenateLayer forward expects two 2D tensors.");
    }

    if (shape_a[0] != shape_b[0]) {
        throw std::invalid_argument("ConcatenateLayer requires matching batch sizes.");
    }

    if (shape_b[1] != 2) {
        throw std::invalid_argument("ConcatenateLayer expects metadata tensor with exactly 2 features (AoA, Re).");
    }

    _batch_size_cache = shape_a[0];
    _features_first_cache = shape_a[1];
    _features_second_cache = shape_b[1];

    auto output = std::make_shared<Tensor>(
        std::vector<size_t>{_batch_size_cache, _features_first_cache + _features_second_cache});

    float* out_ptr = output->get_data();
    float* a_ptr = inputs[0]->get_data();
    float* b_ptr = inputs[1]->get_data();

    for (size_t n = 0; n < _batch_size_cache; ++n) {
        const size_t a_row_offset = n * _features_first_cache;
        const size_t b_row_offset = n * _features_second_cache;
        const size_t out_row_offset = n * (_features_first_cache + _features_second_cache);

        for (size_t j = 0; j < _features_first_cache; ++j) {
            out_ptr[out_row_offset + j] = a_ptr[a_row_offset + j];
        }
        for (size_t j = 0; j < _features_second_cache; ++j) {
            out_ptr[out_row_offset + _features_first_cache + j] = b_ptr[b_row_offset + j];
        }
    }

    return output;
}

std::vector<std::shared_ptr<Tensor>> ConcatenateLayer::backward(std::shared_ptr<Tensor> grad_output) {
    if (!grad_output) {
        throw std::invalid_argument("ConcatenateLayer backward received null grad_output.");
    }
    if (_batch_size_cache == 0 && (_features_first_cache + _features_second_cache) == 0) {
        throw std::invalid_argument("ConcatenateLayer backward called before forward.");
    }

    const std::vector<size_t> grad_shape = grad_output->get_shape();
    if (grad_shape.size() != 2) {
        throw std::invalid_argument("ConcatenateLayer backward expects a 2D gradient tensor.");
    }

    const size_t total_features = _features_first_cache + _features_second_cache;
    if (grad_shape[0] != _batch_size_cache || grad_shape[1] != total_features) {
        throw std::invalid_argument("ConcatenateLayer backward gradient shape mismatch.");
    }

    auto grad_first = std::make_shared<Tensor>(std::vector<size_t>{_batch_size_cache, _features_first_cache});
    auto grad_second = std::make_shared<Tensor>(std::vector<size_t>{_batch_size_cache, _features_second_cache});

    float* grad_out_ptr = grad_output->get_data();
    float* grad_first_ptr = grad_first->get_data();
    float* grad_second_ptr = grad_second->get_data();

    for (size_t n = 0; n < _batch_size_cache; ++n) {
        const size_t out_row_offset = n * total_features;
        const size_t first_row_offset = n * _features_first_cache;
        const size_t second_row_offset = n * _features_second_cache;

        for (size_t j = 0; j < _features_first_cache; ++j) {
            grad_first_ptr[first_row_offset + j] = grad_out_ptr[out_row_offset + j];
        }
        for (size_t j = 0; j < _features_second_cache; ++j) {
            grad_second_ptr[second_row_offset + j] =
                grad_out_ptr[out_row_offset + _features_first_cache + j];
        }
    }

    return {grad_first, grad_second};
}

void ConcatenateLayer::update_weights(std::shared_ptr<Optimizer> optimizer) {
    // ConcatenateLayer has no trainable parameters.
}

std::pair<float*, float*> ConcatenateLayer::get_weights_and_grads() {
    return {nullptr, nullptr};
}

std::pair<float*, float*> ConcatenateLayer::get_biases_and_grads() {
    return {nullptr, nullptr};
}