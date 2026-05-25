#include "CNNModel.hpp"
#include "layers/ConcatenateLayer.hpp"
#include "layers/Conv2DLayer.hpp"
#include "layers/DenseLayer.hpp"
#include "core/Loss.hpp"
#include <fstream>
#include <algorithm>
#include <limits>
#include <mpi.h>
#include <stdexcept>

namespace {
void write_tensor_data(std::ofstream& out, const std::shared_ptr<Tensor>& tensor) {
    const bool has_tensor = static_cast<bool>(tensor);
    out.write(reinterpret_cast<const char*>(&has_tensor), sizeof(has_tensor));
    if (!has_tensor) {
        return;
    }

    const std::vector<size_t> shape = tensor->get_shape();
    const size_t rank = shape.size();
    out.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
    out.write(reinterpret_cast<const char*>(shape.data()), sizeof(size_t) * rank);

    const size_t n = tensor->size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(tensor->get_data()), sizeof(float) * n);
}

void write_layer_params(std::ofstream& out, const std::shared_ptr<Layer>& layer) {
    const std::string layer_name = layer->get_layer_name();
    const size_t name_len = layer_name.size();
    out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
    out.write(layer_name.c_str(), static_cast<std::streamsize>(name_len));

    std::shared_ptr<Tensor> weights;
    std::shared_ptr<Tensor> biases;

    if (auto conv = std::dynamic_pointer_cast<Conv2DLayer>(layer)) {
        weights = conv->get_weights_tensor();
        biases = conv->get_biases_tensor();
    } else if (auto dense = std::dynamic_pointer_cast<DenseLayer>(layer)) {
        weights = dense->get_weights_tensor();
        biases = dense->get_biases_tensor();
    }

    write_tensor_data(out, weights);
    write_tensor_data(out, biases);
}

struct TensorPayload {
    bool present = false; // whenever the layer actually saves weights/biases
    std::vector<size_t> shape;
    std::vector<float> data;
};

void read_exact(std::ifstream& in, void* dest, size_t bytes) {
    in.read(reinterpret_cast<char*>(dest), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("Failed to read from weights file.");
    }
}

TensorPayload read_tensor_payload(std::ifstream& in) {
    bool has_tensor = false;
    read_exact(in, &has_tensor, sizeof(has_tensor));
    if (!has_tensor) {
        return {};
    }

    size_t rank = 0;
    read_exact(in, &rank, sizeof(rank));

    std::vector<size_t> shape(rank);
    if (rank > 0) {
        read_exact(in, shape.data(), sizeof(size_t) * rank);
    }

    size_t count = 0;
    read_exact(in, &count, sizeof(count));

    const size_t expected = Tensor::calculate_size(shape);
    if (expected != count) {
        throw std::runtime_error("Tensor element count mismatch while importing weights.");
    }

    std::vector<float> data(count);
    if (count > 0) {
        read_exact(in, data.data(), sizeof(float) * count);
    }

    TensorPayload payload;
    payload.present = true;
    payload.shape = std::move(shape);
    payload.data = std::move(data);
    return payload;
}

void assign_tensor_data(const TensorPayload& payload,
                        const std::shared_ptr<Tensor>& tensor) {
    if (!payload.present) {
        throw std::runtime_error("Missing tensor in weights file.");
    }
    if (!tensor) {
        throw std::runtime_error("Target tensor is null.");
    }
    if (tensor->get_shape() != payload.shape) {
        throw std::runtime_error("Shape mismatch while importing weights.");
    }
    if (tensor->size() != payload.data.size()) {
        throw std::runtime_error("Element count mismatch while importing weights.");
    }

    std::copy(payload.data.begin(), payload.data.end(), tensor->get_data());
    tensor->zero_grad();
}

// this is need to advise that the process is starting
bool mpi_ready() {
    int initialized = 0;
    MPI_Initialized(&initialized);
    return initialized != 0;
}

int mpi_world_size() {
    int world_size = 1; // number of processors active
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    return world_size;
}

// checks if the count can fit in an int for MPI calls
int checked_mpi_count(size_t count) {
    if (count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("MPI buffer too large for int-based count.");
    }
    return static_cast<int>(count);
}

void allreduce_average(float* grad, size_t count, int world_size) {
    if (!grad || count == 0 || world_size <= 1) {
        return;
    }
    const int mpi_count = checked_mpi_count(count);
    MPI_Allreduce(MPI_IN_PLACE, grad, mpi_count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD); // sum in place
    // we average the gradients across all processes (since we sum them in-place, we can just scale by the world size)
    const float inv_world = 1.0f / static_cast<float>(world_size);
    for (size_t i = 0; i < count; ++i) {
        grad[i] *= inv_world;
    }
}

void broadcast_buffer(float* data, size_t count, int root_rank) {
    if (!data || count == 0) {
        return;
    }
    const int mpi_count = checked_mpi_count(count);
    MPI_Bcast(data, mpi_count, MPI_FLOAT, root_rank, MPI_COMM_WORLD);
}
} // namespace

CNNModel::CNNModel(std::shared_ptr<Optimizer> optimizer_ptr, float lambda_val)
    : optimizer(optimizer_ptr), _lambda_val(lambda_val) {
    if (!optimizer) {
        throw std::invalid_argument("CNNModel requires a non-null optimizer.");
    }
    concatenate_layer = std::make_shared<ConcatenateLayer>();
}

void CNNModel::add_conv_layer(std::shared_ptr<Layer> layer) {
    if (!layer) {
        throw std::invalid_argument("add_conv_layer received null layer.");
    }
    conv_blocks.push_back(layer);
}

void CNNModel::add_dense_layer(std::shared_ptr<Layer> layer) {
    if (!layer) {
        throw std::invalid_argument("add_dense_layer received null layer.");
    }
    dense_blocks.push_back(layer);
}

void CNNModel::set_concatenate_layer(std::shared_ptr<Layer> layer) {
    if (!layer) {
        throw std::invalid_argument("set_concatenate_layer received null layer.");
    }
    concatenate_layer = layer;
}

void CNNModel::clear_concatenate_layer() {
    concatenate_layer.reset();
}

std::shared_ptr<Tensor> CNNModel::forward(std::shared_ptr<Tensor> sdf_input,
                                          std::shared_ptr<Tensor> scalar_input) {
    if (!sdf_input) {
        throw std::invalid_argument("CNNModel forward received null input.");
    }

    auto x = sdf_input;
    for (const auto& layer : conv_blocks) {
        x = layer->forward({x});
    }

    if (concatenate_layer) {
        if (!scalar_input) {
            throw std::invalid_argument("CNNModel forward received null scalar_input.");
        }
        x = concatenate_layer->forward({x, scalar_input});
    }

    for (const auto& layer : dense_blocks) {
        x = layer->forward({x});
    }

    return x;
}

void CNNModel::backward(std::shared_ptr<Tensor> loss_grad) {
    if (!loss_grad) {
        throw std::invalid_argument("CNNModel backward received null loss_grad.");
    }

    auto grad = loss_grad;
    for (auto it = dense_blocks.rbegin(); it != dense_blocks.rend(); ++it) {
        grad = (*it)->backward(grad)[0];
    }

    if (concatenate_layer) {
        const auto split_grads = concatenate_layer->backward(grad);
        if (split_grads.empty()) {
            throw std::runtime_error("CNNModel concatenate backward returned empty gradients.");
        }
        grad = split_grads[0];
    }
    for (auto it = conv_blocks.rbegin(); it != conv_blocks.rend(); ++it) {
        grad = (*it)->backward(grad)[0];
    }
}

void CNNModel::update() {
    auto clip_layer = [](const std::shared_ptr<Layer>& layer) {
        auto clip_tensor = [](const std::shared_ptr<Tensor>& t) {
            if (t) {
                float* grad = t->get_grad();
                size_t size = t->size();
                for (size_t i = 0; i < size; ++i) {
                    if (grad[i] > 1.0f) grad[i] = 1.0f;
                    else if (grad[i] < -1.0f) grad[i] = -1.0f;
                }
            }
        };

        if (auto conv = std::dynamic_pointer_cast<Conv2DLayer>(layer)) {
            clip_tensor(conv->get_weights_tensor());
            clip_tensor(conv->get_biases_tensor());
        } else if (auto dense = std::dynamic_pointer_cast<DenseLayer>(layer)) {
            clip_tensor(dense->get_weights_tensor());
            clip_tensor(dense->get_biases_tensor());
        }
    };

    for (auto& layer : conv_blocks) {
        clip_layer(layer);
        layer->update_weights(optimizer);
    }

    if (concatenate_layer) {
        clip_layer(concatenate_layer);
        concatenate_layer->update_weights(optimizer);
    }

    for (auto& layer : dense_blocks) {
        clip_layer(layer);
        layer->update_weights(optimizer);
    }
}

void CNNModel::synchronize_gradients() {
    if (!mpi_ready()) {
        return;
    }

    const int world_size = mpi_world_size();
    if (world_size <= 1) {
        return;
    }

    auto sync_layer = [&](const std::shared_ptr<Layer>& layer) {
        if (auto conv = std::dynamic_pointer_cast<Conv2DLayer>(layer)) {
            auto weights = conv->get_weights_tensor();
            auto biases = conv->get_biases_tensor();
            if (weights) {
                allreduce_average(weights->get_grad(), weights->size(), world_size);
            }
            if (biases) {
                allreduce_average(biases->get_grad(), biases->size(), world_size);
            }
            return;
        }

        if (auto dense = std::dynamic_pointer_cast<DenseLayer>(layer)) {
            auto weights = dense->get_weights_tensor();
            auto biases = dense->get_biases_tensor();
            if (weights) {
                allreduce_average(weights->get_grad(), weights->size(), world_size);
            }
            if (biases) {
                allreduce_average(biases->get_grad(), biases->size(), world_size);
            }
        }
    };

    // for each conv block layer
    for (const auto& layer : conv_blocks) {
        sync_layer(layer);
    }
    // for the dense block layer
    for (const auto& layer : dense_blocks) {
        sync_layer(layer);
    }
}

void CNNModel::broadcast_initial_weights(int root_rank) {
    if (!mpi_ready()) {
        return;
    }

    const int world_size = mpi_world_size();
    if (world_size <= 1) {
        return;
    }
    if (root_rank < 0 || root_rank >= world_size) {
        throw std::invalid_argument("broadcast_initial_weights root_rank is out of range.");
    }

    auto broadcast_layer = [&](const std::shared_ptr<Layer>& layer) {

        if (auto conv = std::dynamic_pointer_cast<Conv2DLayer>(layer)) {
            auto weights = conv->get_weights_tensor();
            auto biases = conv->get_biases_tensor();
            if (weights) {
                broadcast_buffer(weights->get_data(), weights->size(), root_rank);
            }
            if (biases) {
                broadcast_buffer(biases->get_data(), biases->size(), root_rank);
            }
            return;
        }

        if (auto dense = std::dynamic_pointer_cast<DenseLayer>(layer)) {
            auto weights = dense->get_weights_tensor();
            auto biases = dense->get_biases_tensor();
            if (weights) {
                broadcast_buffer(weights->get_data(), weights->size(), root_rank);
            }
            if (biases) {
                broadcast_buffer(biases->get_data(), biases->size(), root_rank);
            }
        }
    };

    for (const auto& layer : conv_blocks) {
        broadcast_layer(layer);
    }
    for (const auto& layer : dense_blocks) {
        broadcast_layer(layer);
    }
}

float CNNModel::train_step(std::shared_ptr<Tensor> sdf_batch,
                           std::shared_ptr<Tensor> scalar_batch,
                           std::shared_ptr<Tensor> target_batch) {
    if (!sdf_batch || !scalar_batch || !target_batch) {
        throw std::invalid_argument("CNNModel train_step received null batch tensor.");
    }

    auto preds = forward(sdf_batch, scalar_batch);

    const std::vector<size_t> scalar_shape = scalar_batch->get_shape();
    if (scalar_shape.size() != 2 || scalar_shape[1] < 1) {
        throw std::invalid_argument("scalar_batch must be 2D with at least one feature (AoA in column 0).");
    }

    const size_t batch_size = scalar_shape[0];
    auto alphas = std::make_shared<Tensor>(std::vector<size_t>{batch_size, 1});

    float* scalar_ptr = scalar_batch->get_data();
    float* alpha_ptr = alphas->get_data();
    const size_t scalar_features = scalar_shape[1];

    for (size_t n = 0; n < batch_size; ++n) {
        alpha_ptr[n] = scalar_ptr[n * scalar_features + 0];
    }

    const float loss = Loss::simm_forward(preds, target_batch, alphas, _lambda_val);
    auto loss_grad = Loss::simm_backward(preds, target_batch, alphas, _lambda_val);

    backward(loss_grad);
    synchronize_gradients();
    update();
    return loss;
}

std::shared_ptr<Tensor> CNNModel::predict(std::shared_ptr<Tensor> sdf_input,
                                          std::shared_ptr<Tensor> scalar_input) {
    return forward(sdf_input, scalar_input);
}

void CNNModel::export_weights(const std::string& filepath) const {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open export file: " + filepath);
    }

    const size_t total_layers = conv_blocks.size() + (concatenate_layer ? 1 : 0) + dense_blocks.size();
    out.write(reinterpret_cast<const char*>(&total_layers), sizeof(total_layers));

    for (const auto& layer : conv_blocks) {
        write_layer_params(out, layer);
    }

    if (concatenate_layer) {
        write_layer_params(out, concatenate_layer);
    }

    for (const auto& layer : dense_blocks) {
        write_layer_params(out, layer);
    }
}

void CNNModel::import_weights(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open weights file: " + filepath);
    }

    // read the total number of layers (conv + concatenate + dense)
    size_t total_layers = 0;
    read_exact(in, &total_layers, sizeof(total_layers));

    std::vector<std::shared_ptr<Layer>> ordered_layers;
    ordered_layers.reserve(conv_blocks.size() + (concatenate_layer ? 1 : 0) + dense_blocks.size());
    for (const auto& layer : conv_blocks) {
        ordered_layers.push_back(layer);
    }
    if (concatenate_layer) {
        ordered_layers.push_back(concatenate_layer);
    }
    for (const auto& layer : dense_blocks) {
        ordered_layers.push_back(layer);
    }

    if (total_layers != ordered_layers.size()) {
        throw std::runtime_error("Layer count mismatch while importing weights.");
    }

    for (const auto& layer : ordered_layers) {
        // read the layer name length and name
        size_t name_len = 0;
        read_exact(in, &name_len, sizeof(name_len));

        std::string layer_name(name_len, '\0');
        if (name_len > 0) {
            // read the layer name string
            read_exact(in, &layer_name[0], name_len);
        }

        const std::string expected_name = layer->get_layer_name();
        if (layer_name != expected_name) {
            throw std::runtime_error("Layer name mismatch: expected " + expected_name + ", got " + layer_name);
        }

        TensorPayload weights_payload = read_tensor_payload(in);
        TensorPayload biases_payload = read_tensor_payload(in);

        if (auto conv = std::dynamic_pointer_cast<Conv2DLayer>(layer)) {
            assign_tensor_data(weights_payload, conv->get_weights_tensor());
            assign_tensor_data(biases_payload, conv->get_biases_tensor());
        } else if (auto dense = std::dynamic_pointer_cast<DenseLayer>(layer)) {
            assign_tensor_data(weights_payload, dense->get_weights_tensor());
            assign_tensor_data(biases_payload, dense->get_biases_tensor());
        }
    }
}