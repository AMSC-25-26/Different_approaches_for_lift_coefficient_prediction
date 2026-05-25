#include "src/layers/DenseLayer.hpp"
#include "src/layers/LeakyReLULayer.hpp"
#include "src/layers/Conv2DLayer.hpp"
#include "src/layers/FlattenLayer.hpp"
#include "src/layers/ConcatenateLayer.hpp"
#include "src/model/CNNModel.hpp"
#include "src/optimizers/AdamOptimizer.hpp"
#include "src/core/Loss.hpp"
#include "src/data/NPZDataLoader.hpp"
#include "src/core/Tensor.hpp"
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <mpi.h>

namespace {
size_t conv_out_dim(size_t in_dim, int kernel, int stride, int padding) {
    if (kernel <= 0 || stride <= 0 || padding < 0) {
        throw std::invalid_argument("Invalid convolution spec.");
    }
    const size_t k = static_cast<size_t>(kernel);
    const size_t s = static_cast<size_t>(stride);
    const size_t p = static_cast<size_t>(padding);
    if (in_dim + 2 * p < k) {
        throw std::invalid_argument("Convolution kernel larger than padded input.");
    }
    return (in_dim + 2 * p - k) / s + 1;
}

std::shared_ptr<Tensor> slice_batch_tensor(const std::shared_ptr<Tensor>& batch,
                                           size_t start,
                                           size_t count) {
    if (!batch) {
        throw std::invalid_argument("slice_batch_tensor received null tensor.");
    }
    const std::vector<size_t> shape = batch->get_shape();
    if (shape.empty()) {
        throw std::invalid_argument("slice_batch_tensor received empty shape.");
    }

    const size_t batch_size = shape[0];
    if (start + count > batch_size) {
        throw std::invalid_argument("slice_batch_tensor range exceeds batch size.");
    }

    std::vector<size_t> out_shape = shape;
    out_shape[0] = count;
    auto output = std::make_shared<Tensor>(out_shape);

    if (count == 0) {
        return output;
    }

    const size_t stride = batch->size() / batch_size;
    const float* src = batch->get_data() + start * stride;
    float* dst = output->get_data();
    std::copy(src, src + count * stride, dst);
    return output;
}
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    try {
        NPZDataLoader train_loader("dataset/cnn_dataset_train.npz");
        NPZDataLoader val_loader("dataset/cnn_dataset_test.npz");

        auto optimizer = std::make_shared<AdamOptimizer>(1e-5f);
        CNNModel model(optimizer); 

        const float leaky_alpha = 0.05f;
        
        // 1. Convolutional layer: 1 input channel, 8 output channels, kernel 5, stride 5, padding 0
        model.add_conv_layer(std::make_shared<Conv2DLayer>(1, 8, 5, 5, 0));
        model.add_conv_layer(std::make_shared<LeakyReLULayer>(leaky_alpha));
        model.add_conv_layer(std::make_shared<FlattenLayer>());

        // 2. Concatenate layer (merges with Re and Angle of Attack)
        model.set_concatenate_layer(std::make_shared<ConcatenateLayer>());

        size_t current_h = conv_out_dim(150, 5, 5, 0); 
        size_t current_w = conv_out_dim(150, 5, 5, 0); 
        const size_t flat_features = 8 * current_h * current_w; // 7200
        
        // 3. Feed forward network: 2 hidden layers of size 128, 64, and output 1
        model.add_dense_layer(std::make_shared<DenseLayer>(static_cast<int>(flat_features + 2), 128));
        model.add_dense_layer(std::make_shared<LeakyReLULayer>(leaky_alpha));
        model.add_dense_layer(std::make_shared<DenseLayer>(128, 64));
        model.add_dense_layer(std::make_shared<LeakyReLULayer>(leaky_alpha));
        model.add_dense_layer(std::make_shared<DenseLayer>(64, 1));

        model.broadcast_initial_weights(0);

        const size_t local_batch = 64;
        const size_t global_batch = local_batch * static_cast<size_t>(world_size);
        const size_t train_steps_per_epoch = train_loader.num_samples() / global_batch;
        const size_t val_steps_per_epoch = val_loader.num_samples() / global_batch;

        if (train_steps_per_epoch == 0) {
            throw std::runtime_error("Batch size larger than dataset.");
        }

        const int epochs = 100;
        for (int epoch = 0; epoch < epochs; ++epoch) {
            train_loader.reset();
            val_loader.reset();
            
            double local_train_loss = 0.0;
            unsigned long long local_train_seen = 0;

            for (size_t step = 0; step < train_steps_per_epoch; ++step) {
                auto batch = train_loader.get_batch(global_batch);
                const size_t start = static_cast<size_t>(rank) * local_batch;

                auto sdf_batch = slice_batch_tensor(batch[0], start, local_batch);
                auto scalar_batch = slice_batch_tensor(batch[1], start, local_batch);
                auto target_batch = slice_batch_tensor(batch[2], start, local_batch);

                const float loss = model.train_step(sdf_batch, scalar_batch, target_batch);

                local_train_loss += static_cast<double>(loss) * static_cast<double>(local_batch);
                local_train_seen += static_cast<unsigned long long>(local_batch);
            }

            double local_val_loss = 0.0;
            unsigned long long local_val_seen = 0;
            
            for (size_t step = 0; step < val_steps_per_epoch; ++step) {
                auto batch = val_loader.get_batch(global_batch);
                const size_t start = static_cast<size_t>(rank) * local_batch;

                auto sdf_batch = slice_batch_tensor(batch[0], start, local_batch);
                auto scalar_batch = slice_batch_tensor(batch[1], start, local_batch);
                auto target_batch = slice_batch_tensor(batch[2], start, local_batch);

                auto preds = model.forward(sdf_batch, scalar_batch);
                
                auto alphas = std::make_shared<Tensor>(std::vector<size_t>{local_batch, 1});
                float* scalar_ptr = scalar_batch->get_data();
                float* alpha_ptr = alphas->get_data();
                for (size_t n = 0; n < local_batch; ++n) {
                    alpha_ptr[n] = scalar_ptr[n * 2 + 0]; // scalar_batch features are [Re, AoA] or [AoA, Re], assuming AoA is used in simm_forward
                }

                // Default lambda is 0 so simm_forward acts as MSE over the prediction.
                const float loss = Loss::simm_forward(preds, target_batch, alphas, 0.0f);

                local_val_loss += static_cast<double>(loss) * static_cast<double>(local_batch);
                local_val_seen += static_cast<unsigned long long>(local_batch);
            }

            double global_train_loss = 0.0;
            unsigned long long global_train_seen = 0;
            double global_val_loss = 0.0;
            unsigned long long global_val_seen = 0;

            MPI_Reduce(&local_train_loss, &global_train_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_train_seen, &global_train_seen, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_val_loss, &global_val_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_val_seen, &global_val_seen, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

            if (rank == 0 && global_train_seen > 0) {
                const double avg_train_loss = global_train_loss / static_cast<double>(global_train_seen);
                std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                          << " | Train Loss: " << avg_train_loss;
                
                if (global_val_seen > 0) {
                    const double avg_val_loss = global_val_loss / static_cast<double>(global_val_seen);
                    std::cout << " | Val Loss: " << avg_val_loss;
                } else {
                    std::cout << " | Val Loss: n/a";
                }
                std::cout << std::endl;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Training failed with exception on rank " << rank
                  << ": " << e.what() << std::endl;
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
