#ifndef LOSS_HPP
#define LOSS_HPP

#include "Tensor.hpp"
#include <memory>

namespace Loss {

float simm_forward(const std::shared_ptr<Tensor>& preds,
                   const std::shared_ptr<Tensor>& targets,
                   const std::shared_ptr<Tensor>& alphas,
                   float lambda_val);

std::shared_ptr<Tensor> simm_backward(const std::shared_ptr<Tensor>& preds,
                                      const std::shared_ptr<Tensor>& targets,
                                      const std::shared_ptr<Tensor>& alphas,
                                      float lambda_val);

} // namespace Loss

#endif // LOSS_HPP