#include "DenseLayer.hpp"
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

int main() {
    try {
        test_dense_layer_math();
        std::cout << "\nAll DenseLayer tests passed!" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Test failed with exception: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
