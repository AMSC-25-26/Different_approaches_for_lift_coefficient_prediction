#include "DenseLayer.hpp"
#include <cmath>
#include <random>
#include <stdexcept>

DenseLayer::DenseLayer(int _input_features, int _output_features)
    : _input_features(input_features), _output_features(output_features) {
    _layer_name = "DenseLayer( " + std::to_string(input_features) + "," + std::to_string(output_features) + " )";

    // Definition of weight for Y = X * W^T
    std::vector<size_t> weight_shape = {(size_t)output_features, (size_t)input_features}; // since W^T we have (output,input)
    // pointer to a tensor of weights of dimension (output_features, input_features)
    // we will not call the object directly but we will use the pointer to call the methods of the Tensor class
    _weights = std::make_shared<Tensor>(weight_shape);

    //TODO continue with weight initialization
}
