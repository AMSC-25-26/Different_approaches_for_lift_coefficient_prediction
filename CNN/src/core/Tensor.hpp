#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>

class Tensor {
    private:
    std::vector<size_t> _shape; 
    // we do not use double since float requires less space and is sufficient for our use case
    std::vector<float> _data;
    std::vector<float> _grad;
    size_t _total_size; // product of dimensions in _shape

    public:
    Tensor(std::vector<size_t> shape);

    // UML Core Methods
    std::vector<size_t> get_shape() const { return _shape; }
    float *get_data() { return _data.data(); }
    float *get_grad() { return _grad.data(); }
    void zero_grad(); // sets all elements of the gradient to zero

    // Additional Utility Methods
    size_t size() const { return _total_size; }

    float &operator[](size_t index) { return _data[index]; }  // non-const version for writing
    const float &operator[](size_t index) const { return _data[index]; } // const version for reading

    // we multiply the dimensions in the shape vector to get the total size of the tensor
    // we use static since this method can be called without an instance of the Tensor class
    static size_t calculate_size(const std::vector<size_t> &shape); // I pass by reference to avoid unnecessary copying of the shape vector 

    void print_metadata() const;
};

#endif // TENSOR_HPP