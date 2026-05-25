#include "Conv2DLayer.hpp"
#include <cmath>
#include <random>
#include <stdexcept>

namespace {
size_t idx4(size_t a, size_t b, size_t c, size_t d,
            size_t dim_b, size_t dim_c, size_t dim_d) {
    return ((a * dim_b + b) * dim_c + c) * dim_d + d;
}
} // namespace

Conv2DLayer::Conv2DLayer(int in_channels,
                         int out_channels,
                         int kernel_size,
                         int stride,
                         int padding)
    : _in_channels(in_channels),
      _out_channels(out_channels),
      _kernel_size(kernel_size),
      _stride(stride),
      _padding(padding) {
    if (_in_channels <= 0 || _out_channels <= 0 || _kernel_size <= 0 || _stride <= 0 || _padding < 0) {
        throw std::invalid_argument("Conv2DLayer: invalid constructor arguments.");
    }

    _layer_name = "Conv2DLayer(" + std::to_string(in_channels) + "," +
                  std::to_string(out_channels) + "," + std::to_string(kernel_size) +
                  ", stride=" + std::to_string(stride) + ", padding=" + std::to_string(padding) + ")";

    _weights = std::make_shared<Tensor>(
        std::vector<size_t>{static_cast<size_t>(_out_channels),
                            static_cast<size_t>(_in_channels),
                            static_cast<size_t>(_kernel_size),
                            static_cast<size_t>(_kernel_size)});
    _biases = std::make_shared<Tensor>(std::vector<size_t>{static_cast<size_t>(_out_channels)});

    //* Xavier initialization for convolution kernels
    const float fan_in = static_cast<float>(_in_channels * _kernel_size * _kernel_size);
    const float fan_out = static_cast<float>(_out_channels * _kernel_size * _kernel_size);
    const float stddev = std::sqrt(2.0f / (fan_in + fan_out));
    std::default_random_engine generator(1);
    std::normal_distribution<float> distribution(0.0f, stddev);

    float* w_ptr = _weights->get_data();
    for (size_t i = 0; i < _weights->size(); ++i) {
        w_ptr[i] = distribution(generator);
    }

    float* b_ptr = _biases->get_data();
    for (size_t i = 0; i < _biases->size(); ++i) {
        b_ptr[i] = 0.0f;
    }
}

std::shared_ptr<Tensor> Conv2DLayer::forward(const std::vector<std::shared_ptr<Tensor>>& inputs) {
    if (inputs.size() != 1 || !inputs[0]) {
        throw std::invalid_argument("Conv2DLayer expects exactly one non-null input tensor.");
    }

    _input_cache = inputs[0];
    const std::vector<size_t> in_shape = _input_cache->get_shape();

    if (in_shape.size() != 4) {
        throw std::invalid_argument("Conv2DLayer input must be 4D: [batch, channels, height, width].");
    }

    const size_t batch_size = in_shape[0];
    const size_t in_channels = in_shape[1];
    const size_t in_h = in_shape[2];
    const size_t in_w = in_shape[3];

    if (in_channels != static_cast<size_t>(_in_channels)) {
        throw std::invalid_argument("Conv2DLayer input channel mismatch.");
    }

    if (in_h + 2 * static_cast<size_t>(_padding) < static_cast<size_t>(_kernel_size) ||
        in_w + 2 * static_cast<size_t>(_padding) < static_cast<size_t>(_kernel_size)) {
        throw std::invalid_argument("Conv2DLayer kernel larger than padded input.");
    }

    // output dimensions calculation using O = (I - K + 2P) / S + 1
    const size_t out_h = (in_h + 2 * static_cast<size_t>(_padding) - static_cast<size_t>(_kernel_size)) /
                             static_cast<size_t>(_stride) + 1;
    const size_t out_w = (in_w + 2 * static_cast<size_t>(_padding) - static_cast<size_t>(_kernel_size)) /
                             static_cast<size_t>(_stride) + 1;

    auto output = std::make_shared<Tensor>(
        std::vector<size_t>{batch_size, static_cast<size_t>(_out_channels), out_h, out_w});

    float* x_ptr = _input_cache->get_data();
    float* w_ptr = _weights->get_data();
    float* b_ptr = _biases->get_data();
    float* y_ptr = output->get_data();

    const size_t oc_dim = static_cast<size_t>(_out_channels);
    const size_t ic_dim = static_cast<size_t>(_in_channels);
    const size_t k_dim = static_cast<size_t>(_kernel_size);

    // batch loop for every single image that passes through the convolution layer
    for (size_t n = 0; n < batch_size; ++n) {
        // loop over output channels (filters)
        for (size_t oc = 0; oc < oc_dim; ++oc) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    float sum = b_ptr[oc]; 

                    // loop over input channels
                    for (size_t ic = 0; ic < ic_dim; ++ic) {
                        for (size_t kh = 0; kh < k_dim; ++kh) {
                            for (size_t kw = 0; kw < k_dim; ++kw) {

                                const int ih = static_cast<int>(oh * static_cast<size_t>(_stride) + kh) - _padding;
                                const int iw = static_cast<int>(ow * static_cast<size_t>(_stride) + kw) - _padding;
                                if (ih < 0 || iw < 0 || ih >= static_cast<int>(in_h) || iw >= static_cast<int>(in_w)) {
                                    continue;
                                }

                                const size_t in_index = idx4(n, ic, static_cast<size_t>(ih), static_cast<size_t>(iw),
                                                             ic_dim, in_h, in_w);
                                const size_t w_index = idx4(oc, ic, kh, kw, ic_dim, k_dim, k_dim);

                                sum += x_ptr[in_index] * w_ptr[w_index];
                            }
                        }
                    }

                    const size_t out_index = idx4(n, oc, oh, ow, oc_dim, out_h, out_w);
                    y_ptr[out_index] = sum;
                }
            }
        }
    }

    return output;
}

std::vector<std::shared_ptr<Tensor>> Conv2DLayer::backward(std::shared_ptr<Tensor> grad_output) {
    if (!grad_output || !_input_cache) {
        throw std::invalid_argument("Conv2DLayer backward requires cached input and non-null grad_output.");
    }

    const std::vector<size_t> in_shape = _input_cache->get_shape();
    const std::vector<size_t> gd_shape = grad_output->get_shape();

    if (in_shape.size() != 4 || gd_shape.size() != 4) {
        throw std::invalid_argument("Conv2DLayer backward expects 4D input and grad_output.");
    }

    const size_t batch_size = in_shape[0];
    const size_t in_channels = in_shape[1];
    const size_t in_h = in_shape[2];
    const size_t in_w = in_shape[3];

    const size_t out_channels = gd_shape[1];
    const size_t out_h = gd_shape[2];
    const size_t out_w = gd_shape[3];

    if (in_channels != static_cast<size_t>(_in_channels) ||
        out_channels != static_cast<size_t>(_out_channels) ||
        gd_shape[0] != batch_size) {
        throw std::invalid_argument("Conv2DLayer backward shape mismatch.");
    }

    auto grad_input = std::make_shared<Tensor>(in_shape);

    float* x_ptr = _input_cache->get_data();
    float* dy_ptr = grad_output->get_data();
    float* w_ptr = _weights->get_data();
    float* dw_ptr = _weights->get_grad();
    float* db_ptr = _biases->get_grad();
    float* dx_ptr = grad_input->get_data();

    const size_t oc_dim = static_cast<size_t>(_out_channels);
    const size_t ic_dim = static_cast<size_t>(_in_channels);
    const size_t k_dim = static_cast<size_t>(_kernel_size);

    // dW and dB accumulation.
    for (size_t n = 0; n < batch_size; ++n) {
        for (size_t oc = 0; oc < oc_dim; ++oc) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    const size_t out_index = idx4(n, oc, oh, ow, oc_dim, out_h, out_w);
                    const float grad_val = dy_ptr[out_index];

                    db_ptr[oc] += grad_val;

                    for (size_t ic = 0; ic < ic_dim; ++ic) {
                        for (size_t kh = 0; kh < k_dim; ++kh) {
                            for (size_t kw = 0; kw < k_dim; ++kw) {
                                const int ih = static_cast<int>(oh * static_cast<size_t>(_stride) + kh) - _padding;
                                const int iw = static_cast<int>(ow * static_cast<size_t>(_stride) + kw) - _padding;
                                if (ih < 0 || iw < 0 || ih >= static_cast<int>(in_h) || iw >= static_cast<int>(in_w)) {
                                    continue;
                                }

                                const size_t in_index = idx4(n, ic, static_cast<size_t>(ih), static_cast<size_t>(iw),
                                                             ic_dim, in_h, in_w);
                                const size_t w_index = idx4(oc, ic, kh, kw, ic_dim, k_dim, k_dim);
                                dw_ptr[w_index] += grad_val * x_ptr[in_index];
                            }
                        }
                    }
                }
            }
        }
    }

    // dX via full convolution between dY and flipped filters.
    for (size_t n = 0; n < batch_size; ++n) {
        for (size_t oc = 0; oc < oc_dim; ++oc) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    const size_t out_index = idx4(n, oc, oh, ow, oc_dim, out_h, out_w);
                    const float grad_val = dy_ptr[out_index];

                    for (size_t ic = 0; ic < ic_dim; ++ic) {
                        for (size_t kh = 0; kh < k_dim; ++kh) {
                            for (size_t kw = 0; kw < k_dim; ++kw) {
                                const size_t kh_orig = k_dim - 1 - kh;
                                const size_t kw_orig = k_dim - 1 - kw;

                                const int ih = static_cast<int>(oh * static_cast<size_t>(_stride) + kh_orig) - _padding;
                                const int iw = static_cast<int>(ow * static_cast<size_t>(_stride) + kw_orig) - _padding;

                                if (ih < 0 || iw < 0 || ih >= static_cast<int>(in_h) || iw >= static_cast<int>(in_w)) {
                                    continue;
                                }

                                const size_t in_index = idx4(n, ic, static_cast<size_t>(ih), static_cast<size_t>(iw),
                                                             ic_dim, in_h, in_w);
                                const size_t w_index = idx4(oc, ic, kh_orig, kw_orig, ic_dim, k_dim, k_dim);

                                dx_ptr[in_index] += grad_val * w_ptr[w_index];
                            }
                        }
                    }
                }
            }
        }
    }

    return {grad_input};
}

void Conv2DLayer::update_weights(std::shared_ptr<Optimizer> optimizer) {
    if (!optimizer) {
        return;
    }

    optimizer->apply_gradients(_weights->get_data(), _weights->get_grad(), _weights->size());
    optimizer->apply_gradients(_biases->get_data(), _biases->get_grad(), _biases->size());
}

std::pair<float*, float*> Conv2DLayer::get_weights_and_grads() {
    return {_weights->get_data(), _weights->get_grad()};
}

std::pair<float*, float*> Conv2DLayer::get_biases_and_grads() {
    return {_biases->get_data(), _biases->get_grad()};
}

std::shared_ptr<Tensor> Conv2DLayer::get_weights_tensor() { return _weights; }

std::shared_ptr<Tensor> Conv2DLayer::get_biases_tensor() { return _biases; }