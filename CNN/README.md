# CNN Model (C++/MPI)

This project is a custom C++ Convolutional Neural Network framework built from scratch. The program performs manual forward/backward passes, distributed gradient averaging using MPI, and trains a regression model to predict aerodynamic coefficients from Signed Distance Function (SDF) matrices and scalar features (Reynolds number, Angle of Attack).

*Note: For instructions on deploying, compiling, and running this model on the CINECA Leonardo Cluster, please refer to the `LEONARDO_CLUSTER_GUIDE.md` located in the root directory.*

## Repository Structure

```text
CNN/
├── main.cpp                      # Main entry point for the training loop and MPI setup
├── README.md                     # CNN model documentation
├── cnn_executable                # Compiled executable (generated)
└── src/                          # Framework source code
    ├── core/
    │   ├── Loss.cpp
    │   ├── Loss.hpp              # Loss functions including SIMM
    │   ├── Tensor.cpp
    │   └── Tensor.hpp            # Multi-dimensional arrays with gradients
    ├── data/
    │   ├── NPZDataLoader.cpp
    │   └── NPZDataLoader.hpp     # DataLoader for handling .npz dataset files
    ├── layers/
    │   ├── ConcatenateLayer.cpp
    │   ├── ConcatenateLayer.hpp
    │   ├── Conv2DLayer.cpp
    │   ├── Conv2DLayer.hpp
    │   ├── DenseLayer.cpp
    │   ├── DenseLayer.hpp
    │   ├── FlattenLayer.cpp
    │   ├── FlattenLayer.hpp
    │   ├── Layer.hpp             # Abstract Layer interface
    │   ├── LeakyReLULayer.cpp
    │   └── LeakyReLULayer.hpp
    ├── model/
    │   ├── CNNModel.cpp
    │   └── CNNModel.hpp          # Orchestrator for layers, handles MPI gradients
    └── optimizers/
        ├── AdamOptimizer.cpp
        ├── AdamOptimizer.hpp
        └── Optimizer.hpp         # Abstract Optimizer interface
```

## Prerequisites
- C++ compiler supporting C++20;
- MPI library for parallel processing;
- Python 3 and NumPy (`pip install numpy`) for decoding dataset files natively.

## Data Format
Input files should be in `.npz` format containing the SDF matrices, scalar features, and target labels. The dataset files (e.g., `cnn_dataset_train.npz` and `cnn_dataset_test.npz`) must be placed in a `dataset/` directory located at the root of the project repository.

You can download the dataset that we use directly from Kaggle:
[SDF Symmetric Airfoil High Reynolds Number](https://www.kaggle.com/datasets/giulioenzodonninelli/sdf-symmetric-airfoil-high-reynolds-number)
in two different ways:
- manually from the Kaggle website, then placing the files in the correct location;
- using the Kaggle CLI to download and unzip the files directly into the project structure. For the latter, run the following command from the root of the repository:
  ```bash
  mkdir -p dataset
  kaggle datasets download -d giulioenzodonninelli/sdf-symmetric-airfoil-high-reynolds-number -p dataset --unzip
  ```

## Compilation
To compile the code, navigate to the CNN directory and run:
```bash
mpic++ -I src main.cpp src/core/*.cpp src/data/*.cpp src/layers/*.cpp src/model/*.cpp src/optimizers/*.cpp -o cnn_executable -std=c++20 -O3
```

## How to run
1. Ensure your `.npz` dataset files are in the `dataset/` directory at the root of the project;
2. Because the dataset path is evaluated relative to the execution context, navigate back to the repository root to execute the program:
    ```bash
    cd ..
    ```
3. Run the model using `mpirun` (e.g., using 4 processes):
    ```bash
    mpirun -n 4 ./CNN/cnn_executable
    ```
    *Note: Training parameters like global epochs, local batch size, and learning rate can be configured by editing the variables directly inside `main.cpp` prior to compilation.*

## Output
When executed, the program initializes MPI ranks, distributes the neural network weights, and prints the progression of the training loop to the standard output. It will log the global epochs, current loss values (including SIMM physics-informed loss), and average step times.