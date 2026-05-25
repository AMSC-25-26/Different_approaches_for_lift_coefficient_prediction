#ifndef NPZDATALOADER_HPP
#define NPZDATALOADER_HPP

#include "core/Tensor.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class NPZDataLoader {
public:
    NPZDataLoader(const std::string& npz_path);

    size_t num_samples() const { return _num_samples; }

    void reset();

    std::vector<std::shared_ptr<Tensor>> get_batch(size_t batch_size);

private:
    size_t _num_samples = 0;
    size_t _cursor = 0;

    std::vector<float> _x_sdf;
    std::vector<float> _x_scalars;
    std::vector<float> _y_cl;

    void load_array(const std::string& npz_path, const std::string& key, std::vector<float>& out_data);
};

#endif // NPZDATALOADER_HPP
