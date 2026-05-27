# CNN Model (C++/MPI)

This directory contains a custom C++ Convolutional Neural Network framework built from scratch. It features manual forward/backward passes, MPI for distributed gradient averaging across multiple processes, and a regression model designed to predict aerodynamic coefficients from Signed Distance Field (SDF) and scalar features (Reynolds number, Angle of Attack).

---

## 1. Prerequisites

To compile and run this model, you need:
- A **C++20** compatible compiler (e.g., `g++`, `clang++`)
- **MPI** installed on your system (e.g., OpenMPI or MPICH) to support distributed training via `mpic++` and `mpirun`.
- **Python 3** and **NumPy** (`pip install numpy`) installed on your system. The `NPZDataLoader` uses a Python subprocess to read and decode the `.npz` files into raw bytes.

---

## 2. Dataset Setup

The model requires the pre-processed `.npz` dataset containing the SDF matrices, scalar features, and target labels. 

You can download the dataset directly from Kaggle:
[SDF Symmetric Airfoil High Reynolds Number](https://www.kaggle.com/datasets/giulioenzodonninelli/sdf-symmetric-airfoil-high-reynolds-number)

**Option A: Manual Download**
1. Download the archive from the link above.
2. Extract the contents.
3. Ensure that `cnn_dataset_train.npz` and `cnn_dataset_test.npz` are placed in the `dataset/` directory at the **root** of the project repository (one level above this `CNN/` directory).

**Option B: Using Kaggle CLI**
If you have the Kaggle API installed and configured, you can download it directly into the project root:
```bash
# Run this from the root of the repository
mkdir -p dataset
kaggle datasets download -d giulioenzodonninelli/sdf-symmetric-airfoil-high-reynolds-number -p dataset --unzip
```

---

## 3. Compilation

1. Enter the `CNN` directory if you haven't already:
    ```bash
    cd CNN
    ```

2. Build the executable using `mpic++`. All source files are located under `src/` and we need to include the `src` directory for header resolution:
    ```bash
    mpic++ -std=c++20 src/core/*.cpp src/layers/*.cpp src/model/*.cpp src/data/*.cpp src/optimizers/*.cpp main.cpp -I src -o cnn_executable
    ```
    *Note: If you do not wish to use MPI, you can swap `mpic++` for `g++` or `clang++`, but ensure your code does not rely on active MPI calls without proper `#ifdef` guards or wrappers.*

---

## 4. Running the Model

Because `main.cpp` is hardcoded to look for the dataset in `dataset/cnn_dataset_train.npz` (relative to the current working directory), it is recommended to run the executable from the **root** of the project repository.

1. Navigate back to the repository root:
    ```bash
    cd ..
    ```

2. Run the model using `mpirun` (e.g., using 4 processes):
    ```bash
    mpirun -n 4 ./CNN/cnn_executable
    ```
    You should see the MPI ranks initializing, distributing weights, and the training epochs starting.

---

## 5. Configuration Knobs

If you want to tweak the training behavior, you can edit the following variables directly in `main.cpp` before recompiling:

- `const int epochs = 100;` - Total number of training epochs.
- `const size_t local_batch = 64;` - Per-rank batch size. The global batch size will be `local_batch * world_size`.
- `AdamOptimizer(1e-5f)` - Learning rate passed to the optimizer.
- `CNNModel(optimizer, 0.25f)` - The lambda weight for the SIMM loss.
- The **layer stack** can be adjusted in the model construction block (adding/removing `Conv2DLayer`, `DenseLayer`, etc.).

---

## 6. File Guide

Below is a guide to the core framework architecture.

### Core data and interfaces
- `Tensor.hpp` / `Tensor.cpp`: Stores data and gradients with a simple contiguous layout. (`forward()`, `backward()`, `zero_grad()`, etc.)
- `Layer.hpp`: Abstract interface for all layers (`forward()`, `backward()`, `update_weights()`).
- `Optimizer.hpp`: Abstract optimizer interface.

### Layers
- `Conv2DLayer.hpp` / `Conv2DLayer.cpp`: 2D convolution with stride, padding, and Xavier initialization.
- `DenseLayer.hpp` / `DenseLayer.cpp`: Fully connected layer.
- `LeakyReLULayer.hpp` / `LeakyReLULayer.cpp`: Activation function.
- `FlattenLayer.hpp` / `FlattenLayer.cpp`: Flattens spatial dimensions into a feature vector.
- `ConcatenateLayer.hpp` / `ConcatenateLayer.cpp`: Concatenates two 2D tensors along the feature dimension (used to inject scalar variables like Re and AoA).

### Optimization and Losses
- `AdamOptimizer.hpp` / `AdamOptimizer.cpp`: Adam optimizer implementing bias-corrected moments.
- `Loss.hpp` / `Loss.cpp`: Houses `simm_forward()`/`simm_backward()` for physics-informed regression loss, alongside standard cross-entropy functions.

### Data Loading
- `NPZDataLoader.hpp` / `NPZDataLoader.cpp`: Loads `.npz` files (SDF matrices, scalars, targets) into memory, handling batching.
- `MNISTDataLoader.hpp` / `MNISTDataLoader.cpp`: (Legacy/Test) Loads MNIST `idx` files.

### Model Orchestration
- `CNNModel.hpp` / `CNNModel.cpp`: Manages the computational graph blocks (conv, dense, concatenation). Handles MPI gradient synchronization (`synchronize_gradients()`) and weight broadcasting.

### Entry Point
- `main.cpp`: The primary training loop setup, data loader initialization, model instantiation, and MPI coordination.

---

## 7. UML Diagram (Current Structure)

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