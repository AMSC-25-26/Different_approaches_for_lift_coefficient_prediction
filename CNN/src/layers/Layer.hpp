#ifndef LAYER_HPP
#define LAYER_HPP

#include "core/Tensor.hpp"
#include <memory>
#include <string>

class Optimizer; // forward declaration to avoid circular dependency

class Layer {
protected:
  std::string _layer_name; // name of the layer for identification

public:
  virtual ~Layer() = default;

  virtual std::shared_ptr<Tensor>
  forward(const std::vector<std::shared_ptr<Tensor>>
              &inputs) = 0; // pure virtual method for forward pass

  virtual std::vector<std::shared_ptr<Tensor>>
  backward(std::shared_ptr<Tensor>
               grad_output) = 0; // pure virtual method for backward pass

  virtual void
  update_weights(std::shared_ptr<Optimizer>
                     optimizer) = 0; // pure virtual method for updating weights

  // we don't use const since we want to allow modification of the weights and
  // gradients through the returned pointers
  virtual std::pair<float *, float *>
  get_weights_and_grads() = 0; // pure virtual method to access weights and
                               // gradients for optimization
  virtual std::pair<float *, float *>
  get_biases_and_grads() = 0; // pure virtual method to access biases and
                              // gradients for optimization

  std::string get_layer_name() const {
    return _layer_name;
  } // getter for the layer name
};

#endif // LAYER_HPP