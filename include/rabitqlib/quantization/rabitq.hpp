#pragma once

#include <omp.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/quantization/rabitq_impl.hpp"

namespace rabitqlib::quant {

struct RabitqConfig {
    double t_const = -1;
    explicit RabitqConfig() = default;
    RabitqConfig(RabitqConfig const&) = default;
    RabitqConfig(RabitqConfig&&) = default;
    RabitqConfig& operator=(const RabitqConfig&) = default;
    RabitqConfig& operator=(RabitqConfig&&) = default;
};

// init config for faster quantization rabitq, for total_bits > 0, store const rescaling
// factor in RabitqConfig
inline RabitqConfig faster_config(size_t dim, size_t total_bits) {
    RabitqConfig config;
    if (total_bits > 1) {
        config.t_const =
            rabitq_impl::ex_bits::get_const_scaling_factors(dim, total_bits - 1);
    }
    return config;
}

template <typename T, bool Parallel = false>
inline void quantize_one_batch(
    const T* data,
    const T* centroid,
    size_t num,
    size_t padded_dim,
    char* batch_data,
    MetricType metric_type = METRIC_L2
) {
    // BatchDataMap<T> this_batch(batch_data, padded_dim);

    rabitq_impl::sherry::sherry_batch_code<T>(
        data,
        centroid,
        num,
        padded_dim,
        batch_data,
        metric_type
    );
}

template <typename T>
inline void quantize_compact_one_bit(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    char* bin_data,
    MetricType metric_type = METRIC_L2
) {
    BinDataMap<T> cur_bin_data(bin_data, padded_dim);

    rabitq_impl::one_bit::one_bit_compact_code(
        data,
        centroid,
        padded_dim,
        cur_bin_data.bin_code(),
        cur_bin_data.f_add(),
        cur_bin_data.f_rescale(),
        cur_bin_data.f_error(),
        metric_type
    );
}

template <typename T, typename TC>
inline void quantize_compact_one_bit(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    TC compact_code,
    T& f_add,
    T& f_rescale,
    T& ferror,
    MetricType metric_type = METRIC_L2
) {
    rabitq_impl::one_bit::one_bit_compact_code(
        data, centroid, padded_dim, compact_code, f_add, f_rescale, ferror, metric_type
    );
}

template <typename T, typename TC>
inline void quantize_compact_one_bit(
    const T* data,
    size_t padded_dim,
    TC compact_code,
    T& f_add,
    T& f_rescale,
    T& ferror,
    MetricType metric_type = METRIC_L2
) {
    std::vector<T> centroid(padded_dim, 0);
    rabitq_impl::one_bit::one_bit_compact_code(
        data,
        centroid.data(),
        padded_dim,
        compact_code,
        f_add,
        f_rescale,
        ferror,
        metric_type
    );
}

template <typename T>
inline void quantize_compact_ex_bits(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    size_t ex_bits,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    RabitqConfig config = RabitqConfig()
) {
    ExDataMap<T> cur_ex_data(ex_data, padded_dim, ex_bits);

    // we do not use this error factor here
    T ex_error;

    rabitq_impl::ex_bits::ex_bits_compact_code(
        data,
        centroid,
        padded_dim,
        ex_bits,
        cur_ex_data.ex_code(),
        cur_ex_data.f_add_ex(),
        cur_ex_data.f_rescale_ex(),
        ex_error,
        metric_type,
        config.t_const
    );
}

inline void quantize_split_batch(
    const float* data,
    const float* centroid,
    size_t num_points,
    size_t padded_dim,
    size_t ex_bits,
    char* batch_data,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    RabitqConfig config = RabitqConfig()
) {
    quantize_one_batch(data, centroid, num_points, padded_dim, batch_data, metric_type);

    if (ex_bits > 0) {
        for (size_t i = 0; i < num_points; ++i) {
            quantize_compact_ex_bits(
                data, centroid, padded_dim, ex_bits, ex_data, metric_type, config
            );

            ex_data += ExDataMap<float>::data_bytes(padded_dim, ex_bits);
            data += padded_dim;
        }
    }
}

}  // namespace rabitqlib::quant