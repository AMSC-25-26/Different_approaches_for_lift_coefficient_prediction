#include "DenseLayer.hpp"
#include "LeakyReLULayer.hpp"
#include "Conv2DLayer.hpp"
#include "FlattenLayer.hpp"
#include "CNNModel.hpp"
#include "AdamOptimizer.hpp"
#include "Loss.hpp"
#include "MNISTDataLoader.hpp"
#include "Tensor.hpp"
#include <algorithm>
#include <cstdint>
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

size_t argmax_row(const float* row, size_t classes) {
    size_t best = 0;
    float best_val = row[0];
    for (size_t c = 1; c < classes; ++c) {
        if (row[c] > best_val) {
            best_val = row[c];
            best = c;
        }
    }
    return best;
}

size_t count_correct(const std::shared_ptr<Tensor>& logits,
                     const std::shared_ptr<Tensor>& targets) {
    if (!logits || !targets) {
        throw std::invalid_argument("count_correct received null tensors.");
    }
    const std::vector<size_t> log_shape = logits->get_shape();
    const std::vector<size_t> tgt_shape = targets->get_shape();
    if (log_shape.size() != 2 || tgt_shape.size() != 2 || log_shape != tgt_shape) {
        throw std::invalid_argument("count_correct expects matching 2D logits and targets.");
    }

    const size_t batch = log_shape[0];
    const size_t classes = log_shape[1];
    const float* log_ptr = logits->get_data();
    const float* tgt_ptr = targets->get_data();

    size_t correct = 0;
    for (size_t n = 0; n < batch; ++n) {
        const size_t row_offset = n * classes;
        const size_t pred = argmax_row(log_ptr + row_offset, classes);
        size_t label = 0;
        float label_val = tgt_ptr[row_offset];
        for (size_t c = 1; c < classes; ++c) {
            if (tgt_ptr[row_offset + c] > label_val) {
                label_val = tgt_ptr[row_offset + c];
                label = c;
            }
        }
        if (pred == label) {
            ++correct;
        }
    }

    return correct;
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
        const std::string images_path = (argc > 1)
                                            ? argv[1]
                                            : std::string("data/train-images-idx3-ubyte");
        const std::string labels_path = (argc > 2)
                                            ? argv[2]
                                            : std::string("data/train-labels-idx1-ubyte");

        MNISTDataLoader loader(images_path, labels_path, 1);
        const float val_split = 0.1f;
        loader.set_validation_split(val_split, true);

        auto optimizer = std::make_shared<AdamOptimizer>(1e-3f);
        CNNModel model(optimizer);
        model.clear_concatenate_layer();

        const float leaky_alpha = 0.05f;
        model.add_conv_layer(std::make_shared<Conv2DLayer>(1, 8, 3, 1, 0));
        model.add_conv_layer(std::make_shared<LeakyReLULayer>(leaky_alpha));
        model.add_conv_layer(std::make_shared<FlattenLayer>());

        size_t current_h = conv_out_dim(28, 3, 1, 0);
        size_t current_w = conv_out_dim(28, 3, 1, 0);
        const size_t flat_features = 8 * current_h * current_w;

        model.add_dense_layer(std::make_shared<DenseLayer>(static_cast<int>(flat_features), 128));
        model.add_dense_layer(std::make_shared<LeakyReLULayer>(leaky_alpha));
        model.add_dense_layer(std::make_shared<DenseLayer>(128, 10));

        model.broadcast_initial_weights(0);

        const size_t local_batch = 64;
        const size_t global_batch = local_batch * static_cast<size_t>(world_size);
        const size_t train_steps_per_epoch = loader.train_samples() / global_batch;
        const size_t val_steps_per_epoch = loader.val_samples() / global_batch;
        if (train_steps_per_epoch == 0) {
            throw std::runtime_error("Batch size larger than dataset.");
        }

        const int epochs = 100;
        for (int epoch = 0; epoch < epochs; ++epoch) {
            loader.reset_train(true);
            loader.reset_val(false);
            double local_loss_sum = 0.0;
            unsigned long long local_correct = 0;
            unsigned long long local_seen = 0;

            for (size_t step = 0; step < train_steps_per_epoch; ++step) {
                auto batch = loader.get_train_batch(global_batch);
                const size_t start = static_cast<size_t>(rank) * local_batch;

                auto images = slice_batch_tensor(batch[0], start, local_batch);
                auto labels = slice_batch_tensor(batch[1], start, local_batch);

                auto logits = model.forward(images, nullptr);
                const float loss = Loss::cross_entropy_forward(logits, labels);
                auto grad = Loss::cross_entropy_backward(logits, labels);

                model.backward(grad);
                model.synchronize_gradients();
                model.update();

                local_loss_sum += static_cast<double>(loss) * static_cast<double>(local_batch);
                local_correct += static_cast<unsigned long long>(count_correct(logits, labels));
                local_seen += static_cast<unsigned long long>(local_batch);
            }

            unsigned long long local_val_correct = 0;
            unsigned long long local_val_seen = 0;
            for (size_t step = 0; step < val_steps_per_epoch; ++step) {
                auto batch = loader.get_val_batch(global_batch);
                const size_t start = static_cast<size_t>(rank) * local_batch;

                auto images = slice_batch_tensor(batch[0], start, local_batch);
                auto labels = slice_batch_tensor(batch[1], start, local_batch);

                auto logits = model.forward(images, nullptr);
                local_val_correct +=
                    static_cast<unsigned long long>(count_correct(logits, labels));
                local_val_seen += static_cast<unsigned long long>(local_batch);
            }

            double global_loss_sum = 0.0;
            unsigned long long global_correct = 0;
            unsigned long long global_seen = 0;
            unsigned long long global_val_correct = 0;
            unsigned long long global_val_seen = 0;

            MPI_Reduce(&local_loss_sum, &global_loss_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_correct, &global_correct, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_seen, &global_seen, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_val_correct, &global_val_correct, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_val_seen, &global_val_seen, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

            if (rank == 0 && global_seen > 0) {
                const double avg_loss = global_loss_sum / static_cast<double>(global_seen);
                const double accuracy = static_cast<double>(global_correct) /
                                        static_cast<double>(global_seen);
                std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                          << " | Loss: " << avg_loss
                          << " | Accuracy: " << accuracy;
                if (global_val_seen > 0) {
                    const double val_accuracy =
                        static_cast<double>(global_val_correct) /
                        static_cast<double>(global_val_seen);
                    std::cout << " | Val Accuracy: " << val_accuracy;
                } else {
                    std::cout << " | Val Accuracy: n/a";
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
