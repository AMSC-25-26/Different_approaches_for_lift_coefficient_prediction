#include "DenseLayer.hpp"
#include "LeakyReLULayer.hpp"
#include "AdamOptimizer.hpp"
#include "Loss.hpp"
#include "Tensor.hpp"
#include <iostream>
#include <memory>
#include <vector>
#include <cassert>
#include <cmath>

void test_dense_layer_math() {
    std::cout << "\n--- Testing DenseLayer Math (Forward & Backward) ---" << std::endl;

    // 1. Setup Layer: 2 inputs -> 2 outputs
    auto dense = std::make_shared<DenseLayer>(2, 2);
    
    // Manually set weights for verification
    // W = [[0.5, 0.1], [0.2, 0.8]]
    float* w_ptr = dense->get_weights_and_grads().first;
    w_ptr[0] = 0.5f; w_ptr[1] = 0.1f;
    w_ptr[2] = 0.2f; w_ptr[3] = 0.8f;

    // 2. Setup Input: [1.0, 2.0]
    std::vector<size_t> in_shape = {1, 2};
    auto input = std::make_shared<Tensor>(in_shape);
    (*input)[0] = 1.0f;
    (*input)[1] = 2.0f;

    // 3. Forward Pass
    auto output = dense->forward({input});
    
    // Expected: [0.7, 1.8]
    std::cout << "Forward Output: [" << (*output)[0] << ", " << (*output)[1] << "]" << std::endl;
    assert(std::abs((*output)[0] - 0.7f) < 1e-5);
    assert(std::abs((*output)[1] - 1.8f) < 1e-5);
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

int main() {
    try {
        test_dense_layer_math();
        test_leaky_relu_layer();
        test_simm_loss_forward_backward();
        test_training_phase_with_adam();
        std::cout << "\nAll phase tests passed!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
