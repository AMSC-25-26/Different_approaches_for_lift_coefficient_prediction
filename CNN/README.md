# CNN Model (C++/MPI)

Minimal C++ CNN framework with manual forward/backward passes, optional MPI gradient averaging, and a runnable MNIST training example.

## Quick start (Unix)

1. Enter the folder:

     ```bash
     cd CNN
     ```

2. Build the executable (choose one). Sources are now under `src/`; add `-I src` so headers resolve:

    ```bash
    clang++ -std=c++20 src/core/*.cpp src/layers/*.cpp src/model/*.cpp src/data/*.cpp src/optimizers/*.cpp main.cpp -I src -o cnn_executable
    ```

    ```bash
    g++ -std=c++20 src/core/*.cpp src/layers/*.cpp src/model/*.cpp src/data/*.cpp src/optimizers/*.cpp main.cpp -I src -o cnn_executable
    ```

    If you have MPI installed and want parallel execution:

    ```bash
    mpic++ -std=c++20 src/core/*.cpp src/layers/*.cpp src/model/*.cpp src/data/*.cpp src/optimizers/*.cpp main.cpp -I src -o cnn_executable
    ```

3. Run (single process):

     ```bash
     ./cnn_executable
     ```

4. Run (MPI, multiple processes):

     ```bash
     mpirun -n 4 ./cnn_executable
     ```

### Command-line arguments

The MNIST loader in `main.cpp` accepts optional dataset paths:

```bash
./cnn_executable [images_path] [labels_path]
```

Defaults are:

- `data/train-images-idx3-ubyte`
- `data/train-labels-idx1-ubyte`

## Configuration knobs

Edit these in `main.cpp` to change training behavior:

- `const int epochs = 100;` number of epochs
- `const size_t local_batch = 64;` per-rank batch size (global batch is `local_batch * world_size`)
- `const float val_split = 0.1f;` fraction of MNIST used for validation
- `AdamOptimizer(1e-3f)` learning rate
- Layer stack in the model construction block

## File guide

Each file below lists the main contents and key methods.

### Core data and interfaces

- `Tensor.hpp` / `Tensor.cpp`
    - `Tensor(shape)`, `get_shape()`, `get_data()`, `get_grad()`, `zero_grad()`, `size()`, `operator[]`, `calculate_size()`, `print_metadata()`
    - Stores data and gradients with a simple contiguous layout.

- `Layer.hpp`
    - Abstract interface for layers.
    - `forward()`, `backward()`, `update_weights()`, `get_weights_and_grads()`, `get_biases_and_grads()`, `get_layer_name()`.

- `Optimizer.hpp`
    - Abstract optimizer interface with `apply_gradients()`.

### Layers

- `Conv2DLayer.hpp` / `Conv2DLayer.cpp`
    - 2D convolution with stride and padding, Xavier initialization.
    - `forward()`, `backward()`, `update_weights()`, getters for weights and biases.

- `DenseLayer.hpp` / `DenseLayer.cpp`
    - Fully connected layer with Xavier initialization.
    - `forward()`, `backward()`, `update_weights()`, getters for weights and biases.

- `LeakyReLULayer.hpp` / `LeakyReLULayer.cpp`
    - Leaky ReLU activation.
    - `forward()`, `backward()`. No trainable parameters.

- `FlattenLayer.hpp` / `FlattenLayer.cpp`
    - Flattens `[batch, channels, height, width]` to `[batch, features]`.
    - `forward()`, `backward()`. No trainable parameters.

- `ConcatenateLayer.hpp` / `ConcatenateLayer.cpp`
    - Concatenates two 2D tensors along the feature dimension.
    - Expects the second input to have exactly 2 features (AoA, Re).
    - `forward()`, `backward()`. No trainable parameters.

### Optimization and losses

- `AdamOptimizer.hpp` / `AdamOptimizer.cpp`
    - Adam optimizer with optional weight decay.
    - `apply_gradients()` uses bias-corrected moments and zeroes grads after the update.

- `Loss.hpp` / `Loss.cpp`
    - `simm_forward()` / `simm_backward()` for physics-informed regression loss.
    - `cross_entropy_forward()` / `cross_entropy_backward()` for classification.

### Data loading

- `MNISTDataLoader.hpp` / `MNISTDataLoader.cpp`
    - Loads MNIST `idx` files into memory, supports shuffling and batching.
    - `set_validation_split(val_fraction, shuffle)` creates train/validation indices.
    - `reset(shuffle)`, `get_batch(batch_size)` over the full dataset.
    - `reset_train()`, `get_train_batch()`, `reset_val()`, `get_val_batch()` for the split datasets.
    - Returns images `[batch, 1, rows, cols]` and one-hot labels `[batch, 10]`.

- `DataLoader.hpp` / `DataLoader.cpp`
    - Generates synthetic SDF/scalar/target batches for regression experiments.
    - Not used by the MNIST example in `main.cpp`.

### Model orchestration

- `CNNModel.hpp` / `CNNModel.cpp`
    - Manages conv/dense blocks, optional concatenate layer, and optimizer.
    - `forward()`, `backward()`, `update()`, `synchronize_gradients()` (MPI all-reduce average),
        `broadcast_initial_weights()` (MPI broadcast), `train_step()`, `predict()`.
    - `export_weights()` / `import_weights()` for binary checkpointing.

### Entry point

- `main.cpp`
    - MNIST training loop (Conv2D -> LeakyReLU -> Flatten -> Dense -> LeakyReLU -> Dense).
    - Uses `Loss::cross_entropy_*`, MPI gradient synchronization, and validation accuracy per epoch.
    - Accepts optional dataset paths as command-line arguments.

## UML diagram (current structure)

```mermaid
classDiagram
        %% Core Data Structure
        class Tensor {
                -std::vector~size_t~ _shape
                -std::vector~float~ _data
                -std::vector~float~ _grad
                -size_t _total_size
                +Tensor(shape: std::vector~size_t~)
                +get_shape() std::vector~size_t~
                +get_data() float*
                +get_grad() float*
                +zero_grad() void
                +size() size_t
                +calculate_size(shape: std::vector~size_t~)$ size_t
                +print_metadata() void
        }

        %% Layer Hierarchy
        class Layer {
                <<abstract>>
                #std::string _layer_name
                +forward(inputs: std::vector~shared_ptr~Tensor~~)* shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~)* std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~)* void
                +get_weights_and_grads()* std::pair~float*, float*~
                +get_biases_and_grads()* std::pair~float*, float*~
                +get_layer_name() std::string
        }

        class Conv2DLayer {
                -int _in_channels
                -int _out_channels
                -int _kernel_size
                -int _stride
                -int _padding
                -shared_ptr~Tensor~ _weights
                -shared_ptr~Tensor~ _biases
                -shared_ptr~Tensor~ _input_cache
                +Conv2DLayer(in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int)
                +forward(inputs: std::vector~shared_ptr~Tensor~~) shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~) void
                +get_weights_and_grads() std::pair~float*, float*~
                +get_biases_and_grads() std::pair~float*, float*~
                +get_weights_tensor() shared_ptr~Tensor~
                +get_biases_tensor() shared_ptr~Tensor~
        }

        class DenseLayer {
                -int _input_features
                -int _output_features
                -shared_ptr~Tensor~ _weights
                -shared_ptr~Tensor~ _biases
                -shared_ptr~Tensor~ _input_cache
                +DenseLayer(input_features: int, output_features: int)
                +forward(inputs: std::vector~shared_ptr~Tensor~~) shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~) void
                +get_weights_and_grads() std::pair~float*, float*~
                +get_biases_and_grads() std::pair~float*, float*~
                +get_weights_tensor() shared_ptr~Tensor~
                +get_biases_tensor() shared_ptr~Tensor~
        }

        class ConcatenateLayer {
                -size_t _batch_size_cache
                -size_t _features_first_cache
                -size_t _features_second_cache
                +ConcatenateLayer()
                +forward(inputs: std::vector~shared_ptr~Tensor~~) shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~) void
                +get_weights_and_grads() std::pair~float*, float*~
                +get_biases_and_grads() std::pair~float*, float*~
        }

        class LeakyReLULayer {
                -float _alpha
                -shared_ptr~Tensor~ _input_cache
                +LeakyReLULayer(alpha: float)
                +forward(inputs: std::vector~shared_ptr~Tensor~~) shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~) void
                +get_weights_and_grads() std::pair~float*, float*~
                +get_biases_and_grads() std::pair~float*, float*~
        }

        class FlattenLayer {
                -std::vector~size_t~ _input_shape_cache
                +FlattenLayer()
                +forward(inputs: std::vector~shared_ptr~Tensor~~) shared_ptr~Tensor~
                +backward(grad_output: shared_ptr~Tensor~) std::vector~shared_ptr~Tensor~~
                +update_weights(optimizer: shared_ptr~Optimizer~) void
                +get_weights_and_grads() std::pair~float*, float*~
                +get_biases_and_grads() std::pair~float*, float*~
        }

        %% Relationships for Layers
        Layer <|-- Conv2DLayer : implements
        Layer <|-- DenseLayer : implements
        Layer <|-- ConcatenateLayer : implements
        Layer <|-- LeakyReLULayer : implements
        Layer <|-- FlattenLayer : implements

        %% Optimization Engine
        class Optimizer {
                <<abstract>>
                +apply_gradients(weights: float*, grads: float*, size: size_t)* void
        }

        class AdamOptimizer {
                -float _learning_rate
                -float _beta1
                -float _beta2
                -float _epsilon
                -float _weight_decay
                -std::unordered_map~float*, AdamState~ _state_by_param_ptr
                +AdamOptimizer(learning_rate: float, beta1: float, beta2: float, epsilon: float, weight_decay: float)
                +apply_gradients(weights: float*, grads: float*, size: size_t) void
        }

        Optimizer <|-- AdamOptimizer : implements

        %% The Orchestrator
        class CNNModel {
                -std::vector~shared_ptr~Layer~~ conv_blocks
                -std::vector~shared_ptr~Layer~~ dense_blocks
                -shared_ptr~Layer~ concatenate_layer
                -shared_ptr~Optimizer~ optimizer
                -float _lambda_val
                +CNNModel(optimizer: shared_ptr~Optimizer~, lambda_val: float)
                +add_conv_layer(layer: shared_ptr~Layer~) void
                +add_dense_layer(layer: shared_ptr~Layer~) void
                +set_concatenate_layer(layer: shared_ptr~Layer~) void
                +clear_concatenate_layer() void
                +forward(sdf_input: shared_ptr~Tensor~, scalar_input: shared_ptr~Tensor~) shared_ptr~Tensor~
                +backward(loss_grad: shared_ptr~Tensor~) void
                +update() void
                +synchronize_gradients() void
                +broadcast_initial_weights(root_rank: int) void
                +train_step(sdf_batch: shared_ptr~Tensor~, scalar_batch: shared_ptr~Tensor~, target_batch: shared_ptr~Tensor~) float
                +predict(sdf_input: shared_ptr~Tensor~, scalar_input: shared_ptr~Tensor~) shared_ptr~Tensor~
                +export_weights(filepath: std::string) void
                +import_weights(filepath: std::string) void
        }

        %% Composition and Dependencies
        CNNModel o-- Layer : contains
        CNNModel o-- Optimizer : uses
        Layer ..> Tensor : processes
        CNNModel ..> Tensor : manages
```