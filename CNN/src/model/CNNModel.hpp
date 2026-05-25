#ifndef CNNMODEL_HPP
#define CNNMODEL_HPP

#include "layers/Layer.hpp"
#include "optimizers/Optimizer.hpp"
#include "core/Tensor.hpp"
#include <memory>
#include <string>
#include <vector>

class CNNModel {
    private:
    std::vector<std::shared_ptr<Layer>> conv_blocks;
    std::vector<std::shared_ptr<Layer>> dense_blocks;
    std::shared_ptr<Layer> concatenate_layer;
    std::shared_ptr<Optimizer> optimizer;
    float _lambda_val;

    public:
    CNNModel(std::shared_ptr<Optimizer> optimizer, float lambda_val = 0.0f);

    void add_conv_layer(std::shared_ptr<Layer> layer);
    void add_dense_layer(std::shared_ptr<Layer> layer);
    void set_concatenate_layer(std::shared_ptr<Layer> layer);
    void clear_concatenate_layer();

    std::shared_ptr<Tensor> forward(std::shared_ptr<Tensor> sdf_input,
                                    std::shared_ptr<Tensor> scalar_input);
    void backward(std::shared_ptr<Tensor> loss_grad);
    void update();
    void synchronize_gradients();
    void broadcast_initial_weights(int root_rank);

    float train_step(std::shared_ptr<Tensor> sdf_batch,
                     std::shared_ptr<Tensor> scalar_batch,
                     std::shared_ptr<Tensor> target_batch);

    std::shared_ptr<Tensor> predict(std::shared_ptr<Tensor> sdf_input,
                                    std::shared_ptr<Tensor> scalar_input);

    void export_weights(const std::string& filepath) const;
    void import_weights(const std::string& filepath);
};

#endif // CNNMODEL_HPP