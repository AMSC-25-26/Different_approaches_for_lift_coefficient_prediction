#include "Tensor.hpp"
#include <algorithm>
#include <iostream>

Tensor::Tensor(std::vector<size_t> shape) : _shape(shape), _total_size(calculate_size(_shape)) {
    _data.resize(_total_size, 0.0f);
    _grad.resize(_total_size, 0.0f);
}

void Tensor::zero_grad() { 
    std::fill(_grad.begin(), _grad.end(), 0.0f);   
}

size_t Tensor::calculate_size(const std::vector<size_t> &shape) { 
    if (shape.empty())
        return 0;
    
    size_t res = 1;
    for (auto dim : shape) {
        res *= dim;
    }
    return res;
}

void Tensor::print_metadata() const {
    std::cout << "Shape: ";
    for (auto dim : _shape) {
        std::cout << dim << " ";
    }
    std::cout << std::endl;
    std::cout << "Total size: " << _total_size << std::endl;
}