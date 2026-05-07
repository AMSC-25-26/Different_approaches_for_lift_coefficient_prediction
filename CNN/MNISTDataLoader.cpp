#include "MNISTDataLoader.hpp"
#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace {
uint32_t read_be_u32(std::ifstream& in, const std::string& label) {
    unsigned char bytes[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(bytes), 4);
    if (!in) {
        throw std::runtime_error("Failed to read " + label + " from MNIST file.");
    }
    return (static_cast<uint32_t>(bytes[0]) << 24) |
           (static_cast<uint32_t>(bytes[1]) << 16) |
           (static_cast<uint32_t>(bytes[2]) << 8) |
           static_cast<uint32_t>(bytes[3]);
}

void read_exact(std::ifstream& in, void* dst, size_t bytes, const std::string& label) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("Failed to read " + label + " from MNIST file.");
    }
}
} // namespace

MNISTDataLoader::MNISTDataLoader(const std::string& images_path,
                                 const std::string& labels_path,
                                 unsigned int seed)
    : _rng(seed) {
    std::ifstream img_in(images_path, std::ios::binary);
    if (!img_in.is_open()) {
        throw std::runtime_error("Failed to open MNIST images: " + images_path);
    }

    const uint32_t img_magic = read_be_u32(img_in, "image magic");
    if (img_magic != 2051) {
        throw std::runtime_error("Invalid MNIST image file magic number.");
    }

    _num_samples = read_be_u32(img_in, "image count");
    _rows = read_be_u32(img_in, "image rows");
    _cols = read_be_u32(img_in, "image cols");

    const size_t image_stride = _rows * _cols;
    _images.resize(_num_samples * image_stride);
    read_exact(img_in, _images.data(), _images.size(), "image pixels");

    std::ifstream lbl_in(labels_path, std::ios::binary);
    if (!lbl_in.is_open()) {
        throw std::runtime_error("Failed to open MNIST labels: " + labels_path);
    }

    const uint32_t lbl_magic = read_be_u32(lbl_in, "label magic");
    if (lbl_magic != 2049) {
        throw std::runtime_error("Invalid MNIST label file magic number.");
    }

    const size_t label_count = read_be_u32(lbl_in, "label count");
    if (label_count != _num_samples) {
        throw std::runtime_error("MNIST image/label count mismatch.");
    }

    _labels.resize(_num_samples);
    read_exact(lbl_in, _labels.data(), _labels.size(), "label data");

    _order.resize(_num_samples);
    std::iota(_order.begin(), _order.end(), 0);
    reset(true);
}

void MNISTDataLoader::set_validation_split(float val_fraction, bool shuffle) {
    if (val_fraction < 0.0f || val_fraction >= 1.0f) {
        throw std::invalid_argument("Validation fraction must be in [0, 1).");
    }
    if (_num_samples == 0) {
        throw std::runtime_error("MNIST dataset is empty.");
    }

    _order.resize(_num_samples);
    std::iota(_order.begin(), _order.end(), 0);
    if (shuffle) {
        std::shuffle(_order.begin(), _order.end(), _rng);
    }

    const size_t val_count = static_cast<size_t>(static_cast<double>(_num_samples) * val_fraction);
    const size_t train_count = _num_samples - val_count;
    if (train_count == 0) {
        throw std::invalid_argument("Validation split leaves no training samples.");
    }

    _train_indices.assign(_order.begin(), _order.begin() + train_count);
    _val_indices.assign(_order.begin() + train_count, _order.end());
    _train_cursor = 0;
    _val_cursor = 0;
    _split_ready = true;
}

void MNISTDataLoader::reset(bool shuffle) {
    _cursor = 0;
    if (shuffle) {
        std::shuffle(_order.begin(), _order.end(), _rng);
    }
}

void MNISTDataLoader::reset_train(bool shuffle) {
    if (!_split_ready) {
        throw std::runtime_error("Validation split not configured. Call set_validation_split().");
    }
    _train_cursor = 0;
    if (shuffle) {
        std::shuffle(_train_indices.begin(), _train_indices.end(), _rng);
    }
}

void MNISTDataLoader::reset_val(bool shuffle) {
    if (!_split_ready) {
        throw std::runtime_error("Validation split not configured. Call set_validation_split().");
    }
    _val_cursor = 0;
    if (shuffle) {
        std::shuffle(_val_indices.begin(), _val_indices.end(), _rng);
    }
}

std::vector<std::shared_ptr<Tensor>> MNISTDataLoader::get_batch(size_t batch_size) {
    return get_batch_from_indices(_order, _cursor, batch_size);
}

std::vector<std::shared_ptr<Tensor>> MNISTDataLoader::get_train_batch(size_t batch_size) {
    if (!_split_ready) {
        throw std::runtime_error("Validation split not configured. Call set_validation_split().");
    }
    return get_batch_from_indices(_train_indices, _train_cursor, batch_size);
}

std::vector<std::shared_ptr<Tensor>> MNISTDataLoader::get_val_batch(size_t batch_size) {
    if (!_split_ready) {
        throw std::runtime_error("Validation split not configured. Call set_validation_split().");
    }
    return get_batch_from_indices(_val_indices, _val_cursor, batch_size);
}

std::vector<std::shared_ptr<Tensor>> MNISTDataLoader::get_batch_from_indices(
    const std::vector<size_t>& indices,
    size_t& cursor,
    size_t batch_size) {
    if (batch_size == 0) {
        throw std::invalid_argument("MNIST batch_size must be > 0.");
    }
    if (indices.empty()) {
        throw std::runtime_error("MNIST dataset is empty.");
    }
    if (batch_size > indices.size()) {
        throw std::invalid_argument("MNIST batch_size exceeds dataset size.");
    }
    if (cursor + batch_size > indices.size()) {
        throw std::runtime_error("MNISTDataLoader batch exceeds available samples. Call reset().");
    }

    auto images = std::make_shared<Tensor>(std::vector<size_t>{batch_size, 1, _rows, _cols});
    auto labels = std::make_shared<Tensor>(std::vector<size_t>{batch_size, 10});

    float* img_ptr = images->get_data();
    float* label_ptr = labels->get_data();

    const size_t image_stride = _rows * _cols;
    const float inv_scale = 1.0f / 255.0f;

    for (size_t n = 0; n < batch_size; ++n) {
        const size_t idx = indices[cursor + n];
        const size_t img_offset = idx * image_stride;
        const size_t out_offset = n * image_stride;

        for (size_t i = 0; i < image_stride; ++i) {
            img_ptr[out_offset + i] = static_cast<float>(_images[img_offset + i]) * inv_scale;
        }

        const uint8_t label = _labels[idx];
        label_ptr[n * 10 + label] = 1.0f;
    }

    cursor += batch_size;
    return {images, labels};
}
