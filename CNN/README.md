Use these commands from your terminal:
1.
```cd CNN/```
2. 
```clang++ -std=c++20 *.cpp -o cnn_executable```
or in alternative:
```g++ -std=c++20 *.cpp -o cnn_executable```
If you have MPI installed and want to run in parallel, you can use:
```mpic++ -std=c++20 *.cpp -o cnn_executable```
3. 
```./cnn_executable```


UML diagram:

UML diagram:
classDiagram
    %% Core Data Structure
    class Tensor {
        -std::vector~size_t~ shape
        -std::vector~float~ data
        -std::vector~float~ grad
        +Tensor(shape: std::vector~size_t~)
        +get_shape() std::vector~size_t~
        +get_data() float*
        +get_grad() float*
        +zero_grad() void
    }

    %% Layer Hierarchy
    class ILayer {
        <<abstract>>
        #std::string layer_name
        +forward(inputs: std::vector~shared_ptr<Tensor>~) shared_ptr~Tensor~
        +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr<Tensor>~
        +update_weights(optimizer: shared_ptr~IOptimizer~) void
        +get_weights_and_grads() std::pair~float*, float*~
    }

    class Conv2DLayer {
        -int filters
        -int kernel_size
        -shared_ptr~Tensor~ weights
        -shared_ptr~Tensor~ biases
        +Conv2DLayer(in_channels: int, out_channels: int, kernel_size: int, stride: int)
        +forward(...) shared_ptr~Tensor~
        +backward(...) std::vector~shared_ptr<Tensor>~
        +update_weights(...) void
    }

    class DenseLayer {
        -int in_features
        -int out_features
        -shared_ptr~Tensor~ weights
        +DenseLayer(in_features: int, out_features: int)
        +forward(...) shared_ptr~Tensor~
        +backward(...) std::vector~shared_ptr<Tensor>~
        +update_weights(...) void
    }

    class ConcatenateLayer {
        +ConcatenateLayer(axis: int)
        +forward(inputs: std::vector~shared_ptr<Tensor>~) shared_ptr~Tensor~
    }

    class LeakyReLULayer {
        -float alpha
    }

    %% Relationships for Layers
    ILayer <|-- Conv2DLayer : implements
    ILayer <|-- DenseLayer : implements
    ILayer <|-- ConcatenateLayer : implements
    ILayer <|-- LeakyReLULayer : implements

    %% Optimization Engine
    class IOptimizer {
        <<abstract>>
        +apply_gradients(weights: float*, grads: float*, size: size_t) void
    }

    class AdamOptimizer {
        -float learning_rate
        -float beta1
        -float beta2
        -float epsilon
        -float lambda_l1
        -std::vector~float~ m
        -std::vector~float~ v
        +AdamOptimizer(lr: float, l1_penalty: float)
        +apply_gradients(weights: float*, grads: float*, size: size_t) void
    }

    IOptimizer <|-- AdamOptimizer : implements

    %% The Orchestrator
    class CNNModel {
        -std::vector~shared_ptr<ILayer>~ conv_blocks
        -shared_ptr~ILayer~ concat_layer
        -std::vector~shared_ptr<ILayer>~ dense_blocks
        -shared_ptr~IOptimizer~ optimizer
        +CNNModel(optimizer: shared_ptr~IOptimizer~)
        +add_conv_layer(layer: shared_ptr~ILayer~) void
        +add_dense_layer(layer: shared_ptr~ILayer~) void
        +forward(sdf_input: shared_ptr~Tensor~, scalar_input: shared_ptr~Tensor~) shared_ptr~Tensor~
        +backward(loss_gradient: shared_ptr~Tensor~) void
        +synchronize_mpi_gradients() void
        +train_step(sdf_batch, scalar_batch, target_cl_batch) float
    }

    %% Composition and Dependencies
    CNNModel o-- ILayer : contains
    CNNModel o-- IOptimizer : uses
    ILayer ..> Tensor : processes
    CNNModel ..> Tensor : manages