#include "DenseLayer.hpp"
#include "LeakyReLULayer.hpp"
#include "Conv2DLayer.hpp"
#include "FlattenLayer.hpp"
#include "ConcatenateLayer.hpp"
#include "CNNModel.hpp"
#include "AdamOptimizer.hpp"
#include "Loss.hpp"
#include "Tensor.hpp"
#include <iostream>
#include <memory>
#include <vector>
#include <cassert>
#include <cmath>
#include <fstream>
#include <mpi.h>

void test_flatten_layer_forward_backward() {
    std::cout << "\n--- Testing FlattenLayer (Forward & Backward) ---" << std::endl;

    auto flatten = std::make_shared<FlattenLayer>();

    auto input = std::make_shared<Tensor>(std::vector<size_t>{2, 2, 2, 2});
    for (size_t i = 0; i < input->size(); ++i) {
        (*input)[i] = static_cast<float>(i + 1);
    }

    auto output = flatten->forward({input});
    const auto out_shape = output->get_shape();
    assert(out_shape.size() == 2);
    assert(out_shape[0] == 2 && out_shape[1] == 8);

    for (size_t i = 0; i < output->size(); ++i) {
        assert(std::abs((*output)[i] - static_cast<float>(i + 1)) < 1e-5f);
    }

    auto grad_output = std::make_shared<Tensor>(std::vector<size_t>{2, 8});
    for (size_t i = 0; i < grad_output->size(); ++i) {
        (*grad_output)[i] = static_cast<float>(100 + i);
    }

    auto grads = flatten->backward(grad_output);
    auto grad_input = grads[0];
    const auto grad_in_shape = grad_input->get_shape();
    assert(grad_in_shape.size() == 4);
    assert(grad_in_shape[0] == 2 && grad_in_shape[1] == 2 &&
           grad_in_shape[2] == 2 && grad_in_shape[3] == 2);

    for (size_t i = 0; i < grad_input->size(); ++i) {
        assert(std::abs((*grad_input)[i] - static_cast<float>(100 + i)) < 1e-5f);
    }

    std::cout << "Flatten forward/backward reshape correct!" << std::endl;
}

void test_concatenate_layer_forward_backward() {
    std::cout << "\n--- Testing ConcatenateLayer (Forward & Backward) ---" << std::endl;

    auto concat = std::make_shared<ConcatenateLayer>();

    auto flattened_sdf = std::make_shared<Tensor>(std::vector<size_t>{2, 3});
    (*flattened_sdf)[0] = 1.0f; (*flattened_sdf)[1] = 2.0f; (*flattened_sdf)[2] = 3.0f;
    (*flattened_sdf)[3] = 4.0f; (*flattened_sdf)[4] = 5.0f; (*flattened_sdf)[5] = 6.0f;

    auto metadata = std::make_shared<Tensor>(std::vector<size_t>{2, 2});
    (*metadata)[0] = 10.0f; (*metadata)[1] = 20.0f;
    (*metadata)[2] = 30.0f; (*metadata)[3] = 40.0f;

    auto output = concat->forward({flattened_sdf, metadata});
    const auto out_shape = output->get_shape();
    assert(out_shape.size() == 2);
    assert(out_shape[0] == 2 && out_shape[1] == 5);

    assert(std::abs((*output)[0] - 1.0f) < 1e-5f);
    assert(std::abs((*output)[1] - 2.0f) < 1e-5f);
    assert(std::abs((*output)[2] - 3.0f) < 1e-5f);
    assert(std::abs((*output)[3] - 10.0f) < 1e-5f);
    assert(std::abs((*output)[4] - 20.0f) < 1e-5f);
    assert(std::abs((*output)[5] - 4.0f) < 1e-5f);
    assert(std::abs((*output)[6] - 5.0f) < 1e-5f);
    assert(std::abs((*output)[7] - 6.0f) < 1e-5f);
    assert(std::abs((*output)[8] - 30.0f) < 1e-5f);
    assert(std::abs((*output)[9] - 40.0f) < 1e-5f);

    auto grad_output = std::make_shared<Tensor>(std::vector<size_t>{2, 5});
    for (size_t i = 0; i < grad_output->size(); ++i) {
        (*grad_output)[i] = static_cast<float>(i + 1);
    }

    auto grads = concat->backward(grad_output);
    auto grad_sdf = grads[0];
    auto grad_meta = grads[1];

    assert(grad_sdf->get_shape()[0] == 2 && grad_sdf->get_shape()[1] == 3);
    assert(grad_meta->get_shape()[0] == 2 && grad_meta->get_shape()[1] == 2);

    assert(std::abs((*grad_sdf)[0] - 1.0f) < 1e-5f);
    assert(std::abs((*grad_sdf)[1] - 2.0f) < 1e-5f);
    assert(std::abs((*grad_sdf)[2] - 3.0f) < 1e-5f);
    assert(std::abs((*grad_sdf)[3] - 6.0f) < 1e-5f);
    assert(std::abs((*grad_sdf)[4] - 7.0f) < 1e-5f);
    assert(std::abs((*grad_sdf)[5] - 8.0f) < 1e-5f);

    assert(std::abs((*grad_meta)[0] - 4.0f) < 1e-5f);
    assert(std::abs((*grad_meta)[1] - 5.0f) < 1e-5f);
    assert(std::abs((*grad_meta)[2] - 9.0f) < 1e-5f);
    assert(std::abs((*grad_meta)[3] - 10.0f) < 1e-5f);

    std::cout << "Concatenate forward/backward split correct!" << std::endl;
}

void test_conv2d_layer_math() {
    std::cout << "\n--- Testing Conv2DLayer Math (Forward & Backward) ---" << std::endl;

    auto conv = std::make_shared<Conv2DLayer>(1, 1, 2, 1, 0);

    float* w_ptr = conv->get_weights_and_grads().first;
    w_ptr[0] = 1.0f; w_ptr[1] = 2.0f;
    w_ptr[2] = 3.0f; w_ptr[3] = 4.0f;

    float* b_ptr = conv->get_biases_and_grads().first;
    b_ptr[0] = 0.0f;

    auto input = std::make_shared<Tensor>(std::vector<size_t>{1, 1, 3, 3});
    for (size_t i = 0; i < 9; ++i) {
        (*input)[i] = static_cast<float>(i + 1);
    }

    auto output = conv->forward({input});
    assert(output->get_shape().size() == 4);
    assert(output->get_shape()[0] == 1 && output->get_shape()[1] == 1 &&
           output->get_shape()[2] == 2 && output->get_shape()[3] == 2);

    assert(std::abs((*output)[0] - 37.0f) < 1e-5f);
    assert(std::abs((*output)[1] - 47.0f) < 1e-5f);
    assert(std::abs((*output)[2] - 67.0f) < 1e-5f);
    assert(std::abs((*output)[3] - 77.0f) < 1e-5f);

    auto grad_output = std::make_shared<Tensor>(std::vector<size_t>{1, 1, 2, 2});
    for (size_t i = 0; i < grad_output->size(); ++i) {
        (*grad_output)[i] = 1.0f;
    }

    auto grads_input = conv->backward(grad_output);
    auto dX = grads_input[0];

    float* dw_ptr = conv->get_weights_and_grads().second;
    float* db_grad_ptr = conv->get_biases_and_grads().second;

    assert(std::abs(dw_ptr[0] - 12.0f) < 1e-5f);
    assert(std::abs(dw_ptr[1] - 16.0f) < 1e-5f);
    assert(std::abs(dw_ptr[2] - 24.0f) < 1e-5f);
    assert(std::abs(dw_ptr[3] - 28.0f) < 1e-5f);
    assert(std::abs(db_grad_ptr[0] - 4.0f) < 1e-5f);

    assert(std::abs((*dX)[0] - 1.0f) < 1e-5f);
    assert(std::abs((*dX)[1] - 3.0f) < 1e-5f);
    assert(std::abs((*dX)[2] - 2.0f) < 1e-5f);
    assert(std::abs((*dX)[3] - 4.0f) < 1e-5f);
    assert(std::abs((*dX)[4] - 10.0f) < 1e-5f);
    assert(std::abs((*dX)[5] - 6.0f) < 1e-5f);
    assert(std::abs((*dX)[6] - 3.0f) < 1e-5f);
    assert(std::abs((*dX)[7] - 7.0f) < 1e-5f);
    assert(std::abs((*dX)[8] - 4.0f) < 1e-5f);

    std::cout << "Conv2D forward/backward math correct!" << std::endl;
}

void test_dense_layer_math() {
    std::cout << "\n--- Testing DenseLayer Math (Forward & Backward) ---" << std::endl;

    // 1. Setup Layer: 2 inputs -> 2 outputs
    auto dense = std::make_shared<DenseLayer>(2, 2);
    
    // Manually set weights for verification
    // W = [[0.5, 0.1], [0.2, 0.8]]
    float* w_ptr = dense->get_weights_and_grads().first;
    w_ptr[0] = 0.5f; w_ptr[1] = 0.1f;
    w_ptr[2] = 0.2f; w_ptr[3] = 0.8f;

    // b = [0.3, -0.2]
    float* b_ptr = dense->get_biases_and_grads().first;
    b_ptr[0] = 0.3f;
    b_ptr[1] = -0.2f;

    // 2. Setup Input: [1.0, 2.0]
    std::vector<size_t> in_shape = {1, 2};
    auto input = std::make_shared<Tensor>(in_shape);
    (*input)[0] = 1.0f;
    (*input)[1] = 2.0f;

    // 3. Forward Pass
    auto output = dense->forward({input});
    
    // Expected: [1.0, 1.6]
    std::cout << "Forward Output: [" << (*output)[0] << ", " << (*output)[1] << "]" << std::endl;
    assert(std::abs((*output)[0] - 1.0f) < 1e-5);
    assert(std::abs((*output)[1] - 1.6f) < 1e-5);
    std::cout << "Forward Pass Metadata Correct!" << std::endl;

    // 4. Backward Pass
    // Assume dY = [1.0, 1.0]
    auto grad_output = std::make_shared<Tensor>(output->get_shape());
    (*grad_output)[0] = 1.0f;
    (*grad_output)[1] = 1.0f;

    auto grads_input = dense->backward(grad_output);
    auto dX = grads_input[0];

    // Expected dX: [0.7, 0.9]
    std::cout << "Backward dX: [" << (*dX)[0] << ", " << (*dX)[1] << "]" << std::endl;
    assert(std::abs((*dX)[0] - 0.7f) < 1e-5);
    assert(std::abs((*dX)[1] - 0.9f) < 1e-5);

    // Expected dW: [[1.0, 2.0], [1.0, 2.0]]
    float* dw_ptr = dense->get_weights_and_grads().second;
    std::cout << "Backward dW: [[" << dw_ptr[0] << ", " << dw_ptr[1] << "], [" << dw_ptr[2] << ", " << dw_ptr[3] << "]]" << std::endl;
    assert(std::abs(dw_ptr[0] - 1.0f) < 1e-5);
    assert(std::abs(dw_ptr[1] - 2.0f) < 1e-5);
    assert(std::abs(dw_ptr[2] - 1.0f) < 1e-5);
    assert(std::abs(dw_ptr[3] - 2.0f) < 1e-5);

    // Expected dB: [1.0, 1.0]
    float* db_ptr = dense->get_biases_and_grads().second;
    std::cout << "Backward dB: [" << db_ptr[0] << ", " << db_ptr[1] << "]" << std::endl;
    assert(std::abs(db_ptr[0] - 1.0f) < 1e-5);
    assert(std::abs(db_ptr[1] - 1.0f) < 1e-5);

    std::cout << "Backward Pass Math Correct!" << std::endl;
}

void test_leaky_relu_layer() {
    std::cout << "\n--- Testing LeakyReLULayer (Phase 2b) ---" << std::endl;

    // 1. Setup Layer
    auto leaky_relu = std::make_shared<LeakyReLULayer>(0.05f);

    // 2. Setup Input
    // Creating a dummy tensor simulating X@W^T + b.
    // It purposefully includes positive, negative, and zero values to test activation branches.
    std::vector<size_t> in_shape = {2, 2};
    auto input = std::make_shared<Tensor>(in_shape);
    (*input)[0] = 1.0f;  // expects 1.0
    (*input)[1] = -2.0f; // expects -2.0 * 0.05 = -0.1
    (*input)[2] = 0.0f;  // expects 0.0 * 0.05 = 0.0
    (*input)[3] = 3.0f;  // expects 3.0

    // 3. Forward Pass
    auto output = leaky_relu->forward({input});

    // Expected: [1.0, -0.1, 0.0, 3.0]
    std::cout << "Forward Output: [" << (*output)[0] << ", " << (*output)[1] << ", " 
              << (*output)[2] << ", " << (*output)[3] << "]" << std::endl;

    assert(std::abs((*output)[0] - 1.0f) < 1e-5);
    assert(std::abs((*output)[1] - (-0.1f)) < 1e-5);
    assert(std::abs((*output)[2] - 0.0f) < 1e-5);
    assert(std::abs((*output)[3] - 3.0f) < 1e-5);
    std::cout << "Forward Pass Math Correct!" << std::endl;

    // 4. Backward Pass
    // Assume dY = [1.0, 1.0, 1.0, 1.0]
    auto grad_output = std::make_shared<Tensor>(output->get_shape());
    (*grad_output)[0] = 1.0f;
    (*grad_output)[1] = 1.0f;
    (*grad_output)[2] = 1.0f;
    (*grad_output)[3] = 1.0f;

    auto grads_input = leaky_relu->backward(grad_output);
    auto dX = grads_input[0];

    // Expected dX: [1.0, 0.05, 0.05, 1.0]
    std::cout << "Backward dX: [" << (*dX)[0] << ", " << (*dX)[1] << ", "
              << (*dX)[2] << ", " << (*dX)[3] << "]" << std::endl;

    assert(std::abs((*dX)[0] - 1.0f) < 1e-5);
    assert(std::abs((*dX)[1] - 0.05f) < 1e-5);
    assert(std::abs((*dX)[2] - 0.05f) < 1e-5);
    assert(std::abs((*dX)[3] - 1.0f) < 1e-5);

    std::cout << "Backward Pass Math Correct!" << std::endl;
}

void test_simm_loss_forward_backward() {
    std::cout << "\n--- Testing SIMM Loss (Forward & Backward) ---" << std::endl;

    auto preds = std::make_shared<Tensor>(std::vector<size_t>{3, 1});
    auto targets = std::make_shared<Tensor>(std::vector<size_t>{3, 1});
    auto alphas = std::make_shared<Tensor>(std::vector<size_t>{3, 1});

    (*preds)[0] = 0.5f;
    (*preds)[1] = 1.0f;
    (*preds)[2] = 1.5f;

    (*targets)[0] = 0.4f;
    (*targets)[1] = 0.8f;
    (*targets)[2] = 1.4f;

    (*alphas)[0] = 0.1f;
    (*alphas)[1] = 0.3f;
    (*alphas)[2] = -0.05f;

    const float lambda_val = 0.2f;
    const float loss = Loss::simm_forward(preds, targets, alphas, lambda_val);
    const auto grad = Loss::simm_backward(preds, targets, alphas, lambda_val);

    assert(std::abs(loss - 0.240508f) < 1e-4f);
    assert(std::abs((*grad)[0] - 0.049558f) < 1e-4f);
    assert(std::abs((*grad)[1] - 0.133333f) < 1e-4f);
    assert(std::abs((*grad)[2] - 0.308555f) < 1e-4f);

    std::cout << "Loss and gradient math correct!" << std::endl;
}

void test_training_phase_with_adam() {
    std::cout << "\n--- Testing Training Phase (Loss Backward + Adam) ---" << std::endl;

    auto dense1 = std::make_shared<DenseLayer>(1, 8);
    auto act1 = std::make_shared<LeakyReLULayer>(0.05f);
    auto dense2 = std::make_shared<DenseLayer>(8, 1);

    std::vector<std::shared_ptr<Layer>> model = {dense1, act1, dense2};
    auto optimizer = std::make_shared<AdamOptimizer>(1e-2f); // Using a higher learning rate for testing convergence in fewer epochs

    auto inputs = std::make_shared<Tensor>(std::vector<size_t>{5, 1});
    auto targets = std::make_shared<Tensor>(std::vector<size_t>{5, 1});
    auto alphas = std::make_shared<Tensor>(std::vector<size_t>{5, 1});

    (*alphas)[0] = -0.2f;
    (*alphas)[1] = -0.1f;
    (*alphas)[2] = 0.0f;
    (*alphas)[3] = 0.1f;
    (*alphas)[4] = 0.2f;

    for (size_t i = 0; i < 5; ++i) {
        (*inputs)[i] = (*alphas)[i];
        (*targets)[i] = 6.283185307f * (*alphas)[i];
    }

    const float lambda_val = 0.1f;

    auto h1 = dense1->forward({inputs});
    auto a1 = act1->forward({h1});
    auto preds0 = dense2->forward({a1});
    const float initial_loss = Loss::simm_forward(preds0, targets, alphas, lambda_val);

    for (size_t epoch = 0; epoch < 300; ++epoch) {
        h1 = dense1->forward({inputs});
        a1 = act1->forward({h1});
        auto preds = dense2->forward({a1});

        auto grad = Loss::simm_backward(preds, targets, alphas, lambda_val);

        for (auto it = model.rbegin(); it != model.rend(); ++it) {
            grad = (*it)->backward(grad)[0];
        }

        for (auto& layer : model) {
            layer->update_weights(optimizer);
        }
    }

    h1 = dense1->forward({inputs});
    a1 = act1->forward({h1});
    auto preds_final = dense2->forward({a1});
    const float final_loss = Loss::simm_forward(preds_final, targets, alphas, lambda_val);

    std::cout << "Initial loss: " << initial_loss << " | Final loss: " << final_loss << std::endl;
    assert(final_loss < initial_loss);
    std::cout << "Optimization phase integration works!" << std::endl;
}

void test_cnn_model_orchestrator() {
    std::cout << "\n--- Testing CNNModel Orchestrator ---" << std::endl;

    auto optimizer = std::make_shared<AdamOptimizer>(1e-3f);
    CNNModel model(optimizer, 0.1f);

    model.add_conv_layer(std::make_shared<Conv2DLayer>(1, 1, 2, 1, 0));
    model.add_conv_layer(std::make_shared<FlattenLayer>());
    model.add_dense_layer(std::make_shared<DenseLayer>(6, 4));
    model.add_dense_layer(std::make_shared<LeakyReLULayer>(0.05f));
    model.add_dense_layer(std::make_shared<DenseLayer>(4, 1));
    
    model.broadcast_initial_weights(0);

    auto sdf_batch = std::make_shared<Tensor>(std::vector<size_t>{2, 1, 3, 3});
    auto scalar_batch = std::make_shared<Tensor>(std::vector<size_t>{2, 2});
    auto target_batch = std::make_shared<Tensor>(std::vector<size_t>{2, 1});

    for (size_t i = 0; i < sdf_batch->size(); ++i) {
        (*sdf_batch)[i] = 0.01f * static_cast<float>(i + 1);
    }

    (*scalar_batch)[0] = 0.05f; (*scalar_batch)[1] = 1.2f;
    (*scalar_batch)[2] = -0.04f; (*scalar_batch)[3] = 0.9f;

    (*target_batch)[0] = 0.25f;
    (*target_batch)[1] = -0.1f;

    const float loss = model.train_step(sdf_batch, scalar_batch, target_batch);
    assert(std::isfinite(loss));

    auto preds = model.predict(sdf_batch, scalar_batch);
    const auto pred_shape = preds->get_shape();
    assert(pred_shape.size() == 2);
    assert(pred_shape[0] == 2 && pred_shape[1] == 1);

    const std::string export_path = "weights/cnn_model_export_test.bin";
    model.export_weights(export_path);
    std::ifstream in(export_path, std::ios::binary);
    assert(in.good());

    std::cout << "CNNModel forward/backward/update/predict/export all working!" << std::endl;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    try {
        test_flatten_layer_forward_backward();
        test_concatenate_layer_forward_backward();
        test_conv2d_layer_math();
        test_dense_layer_math();
        test_leaky_relu_layer();
        test_simm_loss_forward_backward();
        test_training_phase_with_adam();
        test_cnn_model_orchestrator();
        std::cout << "\nAll phase tests passed on rank " << rank
                  << " (world size " << world_size << ")!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception on rank " << rank
                  << ": " << e.what() << std::endl;
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
