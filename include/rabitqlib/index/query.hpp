#pragma once

#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/index/lut.hpp"
#include "rabitqlib/quantization/rabitq.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib {

template <typename T>
class SplitBatchQuery {
   private:
    const T* rotated_query_;
    Lut<T> lookup_table_;
    T G_add_ = 0;
    T G_error_ = 0;
    T G_k1xSumq_ = 0;
    T G_kbxSumq_ = 0;
    MetricType metric_type_ = METRIC_L2;

   public:
    explicit SplitBatchQuery(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits,
        MetricType metric_type = METRIC_L2,
        bool use_hacc = true
    )
        : rotated_query_(rotated_query) {
        lookup_table_ = std::move(Lut<T>(rotated_query, padded_dim, use_hacc));

        metric_type_ = (metric_type == METRIC_IP) ? METRIC_IP : METRIC_L2;

        float c_1 = -static_cast<float>((1 << 1) - 1) / 2.F;
        float c_b = -static_cast<float>((1 << (ex_bits + 1)) - 1) / 2.F;
        T sumq =
            std::accumulate(rotated_query, rotated_query + padded_dim, static_cast<T>(0));

        G_k1xSumq_ = sumq * c_1;
        G_kbxSumq_ = sumq * c_b;
    }
    [[nodiscard]] const T* rotated_query() const { return rotated_query_; }

    [[nodiscard]] T delta() const { return lookup_table_.delta(); }

    [[nodiscard]] T sum_vl_lut() const { return lookup_table_.sum_vl(); }

    [[nodiscard]] T k1xsumq() const { return G_k1xSumq_; }

    [[nodiscard]] T kbxsumq() const { return G_kbxSumq_; }

    [[nodiscard]] T g_add() const { return G_add_; }

    [[nodiscard]] T g_error() const { return G_error_; }

    void set_g_add(T norm, T ip = 0) {
        if (metric_type_ == METRIC_L2) {
            G_add_ = norm * norm;
            G_error_ = norm;
        } else if (metric_type_ == METRIC_IP) {
            G_add_ = -ip;
            G_error_ = norm;
        }
    }

    [[nodiscard]] const uint8_t* lut() const { return lookup_table_.lut(); }
};

template <typename T>
class SherryBatchQuery {
   private:
    const T* rotated_query_;
    SherryLut<T> lookup_table_; // 🔴 使用你刚才定义的 SherryLut
    T G_add_ = 0;
    T G_error_ = 0;
    MetricType metric_type_ = METRIC_L2;
    size_t num_blocks_ = 0;

   public:
    explicit SherryBatchQuery(
        const T* rotated_query,
        size_t padded_dim,
        size_t ex_bits, // 1.25-bit 下这个参数其实可以忽略，默认为 4-bit LUT
        MetricType metric_type = METRIC_L2,
        bool use_hacc = false // Sherry 建议先关闭 hacc 调试
    )
        : rotated_query_(rotated_query)
        , num_blocks_(padded_dim / 4) {
        
        // 🔴 核心修改：构造 Sherry 专用的 LUT
        lookup_table_ = std::move(SherryLut<T>(rotated_query, padded_dim, use_hacc));

        metric_type_ = (metric_type == METRIC_IP) ? METRIC_IP : METRIC_L2;
    }

    [[nodiscard]] const T* rotated_query() const { return rotated_query_; }

    [[nodiscard]] T delta() const { return lookup_table_.delta(); }

    // 🔴 返回单块偏移 vl，供底层 FastScan 使用
    [[nodiscard]] T vl_lut() const { return lookup_table_.vl(); }

    [[nodiscard]] T g_add() const { return G_add_; }

    [[nodiscard]] T g_error() const { return G_error_; }
    
    [[nodiscard]] size_t num_blocks() const { return num_blocks_; }

    /**
     * @brief 设置全局加项。
     * 对于 1.25-bit，这里需要结合 Query 向量的范数和 LUT 的全局偏置
     */
    void set_g_add(T norm, T ip = 0) {
        if (metric_type_ == METRIC_L2) {
            // L2 距离 = ||Q||^2 + ||Base||^2 - 2<Q, Base>
            // 此处保存 ||Q||^2
            G_add_ = norm * norm;
            G_error_ = norm;
        } else if (metric_type_ == METRIC_IP) {
            G_add_ = -ip; // IP 模式下通常处理偏置项
            G_error_ = norm;
        }
    }

    [[nodiscard]] const int8_t* lut() const { return lookup_table_.lut(); }
};

}  // namespace rabitqlib