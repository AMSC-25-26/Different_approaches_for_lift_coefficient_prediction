#include "DenseLayer.hpp"
#include <cmath>
#include <random>
#include <stdexcept>

//* Constructor
DenseLayer::DenseLayer(int input_features, int output_features)
    : _input_features(input_features), _output_features(output_features) {
    _layer_name = "DenseLayer( " + std::to_string(input_features) + "," + std::to_string(output_features) + " )";

    // Definition of weight for Y = X * W^T
    std::vector<size_t> weight_shape = {(size_t)output_features, (size_t)input_features}; // since W^T we have (output,input)
    // pointer to a tensor of weights of dimension (output_features, input_features)
    // we will not call the object directly but we will use the pointer to call the methods of the Tensor class
    _weights = std::make_shared<Tensor>(weight_shape);
    _biases = std::make_shared<Tensor>(std::vector<size_t>{(size_t)output_features});

    // Weights initialization using Xavier/Glorot initialization
    float limit = std::sqrt(6.0f / (input_features + output_features));
    std::default_random_engine generator(1);
    std::uniform_real_distribution<float> distribution(-limit, limit);

    float* w_ptr = _weights->get_data();
    for (size_t i = 0; i < _weights->size(); ++i) {
        w_ptr[i] = distribution(generator);
    }

    float* b_ptr = _biases->get_data();
    for (size_t i = 0; i < _biases->size(); ++i) {
      b_ptr[i] = 0.0f;
    }
}

  //* Forward Def -> Y = X @ W^T + b
std::shared_ptr<Tensor>
DenseLayer::forward(const std::vector<std::shared_ptr<Tensor>> &inputs) {
    if (inputs.size() != 1) {
        throw std::invalid_argument("DenseLayer expects exactly one input tensor.");
    }

    _input_cache = inputs[0]; // cache the input for use in backward pass

    const std::vector<size_t> &input_shape = _input_cache->get_shape();
    if (input_shape.back() != (size_t)_input_features) {
        throw std::invalid_argument("Input feature size mismatch.");
    }

    size_t batch_size = 1;
    for (size_t i = 0; i < input_shape.size() - 1; ++i) {
        batch_size *= input_shape[i];
    }

    // Output shape: [batch_size, out_features]
    std::vector<size_t> out_shape = input_shape;
    out_shape.back() = (size_t)_output_features;
    auto output = std::make_shared<Tensor>(out_shape);

    float *x_ptr = _input_cache->get_data();
    float *w_ptr = _weights->get_data();
    float *b_ptr = _biases->get_data();
    float *y_ptr = output->get_data();

    // Matrix Multiplication: Y = X * W^T + b
    // Y[b, j] = sum_i X[b, i] * W[j, i] since W^T we multyply W rows by X rows
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t j = 0; j < (size_t)_output_features; ++j) {
        float sum = b_ptr[j];
            for (size_t i = 0; i < (size_t)_input_features; ++i) {
                sum += x_ptr[b * _input_features + i] * w_ptr[j * _input_features + i];
            }
            y_ptr[b * _output_features + j] = sum;
        }
    }
    
    return output;
}

std::vector<std::shared_ptr<Tensor>>
DenseLayer::backward(std::shared_ptr<Tensor> grad_output) {
  // grad_output shape: [batch_size, out_features]
  // _input_cache shape: [batch_size, in_features]
  // _weights shape: [out_features, in_features]

  const std::vector<size_t> &grad_shape = grad_output->get_shape();
  size_t batch_size = 1;
  for (size_t i = 0; i < grad_shape.size() - 1; ++i) {
    batch_size *= grad_shape[i];
  }

  // 1. Compute dX = dY * W
  // dX[b, i] = sum_j dY[b, j] * W[j, i]
  auto grad_input = std::make_shared<Tensor>(_input_cache->get_shape());
  float *dy_ptr = grad_output->get_data();
  float *w_ptr = _weights->get_data();
  float *dx_ptr = grad_input->get_data();

  for (size_t b = 0; b < batch_size; ++b) {
    for (size_t i = 0; i < (size_t)_input_features; ++i) {
      float sum = 0.0f;
      for (size_t j = 0; j < (size_t)_output_features; ++j) {
        sum += dy_ptr[b * _output_features + j] * w_ptr[j * _input_features + i];
      }
      dx_ptr[b * _input_features + i] = sum;
    }
  }

  // 2. Compute dW = dY^T * X
  // dW[j, i] = sum_b dY[b, j] * X[b, i]
  float *dw_ptr = _weights->get_grad();
  float *db_ptr = _biases->get_grad();
  float *x_ptr = _input_cache->get_data();

  for (size_t j = 0; j < (size_t)_output_features; ++j) {
    for (size_t i = 0; i < (size_t)_input_features; ++i) {
      float sum = 0.0f;
      for (size_t b = 0; b < batch_size; ++b) {
        sum += dy_ptr[b * _output_features + j] * x_ptr[b * _input_features + i];
      }
      dw_ptr[j * _input_features + i] += sum; // Accumulate gradients
    }
  }

  // 3. Compute dB = sum_b dY[b, j]
  for (size_t j = 0; j < (size_t)_output_features; ++j) {
    float sum = 0.0f;
    for (size_t b = 0; b < batch_size; ++b) {
      sum += dy_ptr[b * _output_features + j];
    }
    db_ptr[j] += sum;
  }

  return {grad_input};
}

void DenseLayer::update_weights(std::shared_ptr<Optimizer> optimizer) {
  if (optimizer) {
    optimizer->apply_gradients(_weights->get_data(), _weights->get_grad(),
                               _weights->size());
    optimizer->apply_gradients(_biases->get_data(), _biases->get_grad(),
                               _biases->size());
  }
}

std::pair<float *, float *> DenseLayer::get_weights_and_grads() {
  return {_weights->get_data(), _weights->get_grad()};
}

std::pair<float *, float *> DenseLayer::get_biases_and_grads() {
  return {_biases->get_data(), _biases->get_grad()};
}

std::shared_ptr<Tensor> DenseLayer::get_weights_tensor() { return _weights; }

std::shared_ptr<Tensor> DenseLayer::get_biases_tensor() { return _biases; }
