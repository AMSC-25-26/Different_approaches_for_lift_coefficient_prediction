#include "DenseLayer.hpp"
#include "LeakyReLULayer.hpp"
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

int main() {
    try {
        test_dense_layer_math();
        test_leaky_relu_layer();
        std::cout << "\nAll Layer tests passed!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
