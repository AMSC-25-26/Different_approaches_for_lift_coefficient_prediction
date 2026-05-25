#ifndef MNISTDATALOADER_HPP
#define MNISTDATALOADER_HPP

#include "core/Tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

class MNISTDataLoader {
    public:
    MNISTDataLoader(const std::string& images_path,
                    const std::string& labels_path,
                    unsigned int seed = 1);

    size_t num_samples() const { return _num_samples; }
    size_t rows() const { return _rows; }
    size_t cols() const { return _cols; }

    void reset(bool shuffle = true);

    void set_validation_split(float val_fraction, bool shuffle = true);
    size_t train_samples() const { return _split_ready ? _train_indices.size() : _num_samples; }
    size_t val_samples() const { return _split_ready ? _val_indices.size() : 0; }

    void reset_train(bool shuffle = true);
    void reset_val(bool shuffle = false);

    std::vector<std::shared_ptr<Tensor>> get_batch(size_t batch_size);
    std::vector<std::shared_ptr<Tensor>> get_train_batch(size_t batch_size);
    std::vector<std::shared_ptr<Tensor>> get_val_batch(size_t batch_size);

    private:
    size_t _num_samples = 0;
    size_t _rows = 0;
    size_t _cols = 0;

    std::vector<uint8_t> _images;
    std::vector<uint8_t> _labels;

    std::vector<size_t> _order;
    size_t _cursor = 0;
    std::default_random_engine _rng;

    bool _split_ready = false;
    std::vector<size_t> _train_indices;
    std::vector<size_t> _val_indices;
    size_t _train_cursor = 0;
    size_t _val_cursor = 0;

    std::vector<std::shared_ptr<Tensor>> get_batch_from_indices(const std::vector<size_t>& indices,
                                                                size_t& cursor,
                                                                size_t batch_size);
};

#endif // MNISTDATALOADER_HPP
