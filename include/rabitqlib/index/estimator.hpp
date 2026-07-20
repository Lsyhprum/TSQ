#pragma once

#include <cstdint>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/fastscan/highacc_fastscan.hpp"
#include "rabitqlib/index/query.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/warmup_space.hpp"

namespace rabitqlib {
// /**
//  * @brief Use FastScan to estimate batch distance
//  *
//  * @param batch_data batch data, refer to BatchDataMap in data_layout.hpp
//  * @param q_obj query object
//  * @param padded_dim dim, must be multiple of 16
//  * @param est_distance estimated distance
//  * @param low_distance lower bound of distance
//  * @param ip_x0_qr  intermediate result for re-ranking
//  * @param use_hacc  if use high accuracy fastscan
//  */
// inline void split_batch_estdist(
//     const char* batch_data,
//     // const SplitBatchQuery<float>& q_obj,
//     const SherryBatchQuery<float>& q_obj,
//     size_t padded_dim,
//     float* est_distance,
//     float* low_distance,
//     float* ip_x0_qr,
//     bool use_hacc
// ) {
//     constexpr size_t kSafeChunkDim = 1024;
//     ConstBatchDataMap<float> cur_batch(batch_data, padded_dim);
//     RowMajorArray<int32_t> accu_arr(1, fastscan::kBatchSize);
//     const auto* codes_ptr = cur_batch.bin_code();
//     const auto* lut_ptr = q_obj.lut();
//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//         accu_arr.data()[i] = 0;
//     }

//     std::array<uint16_t, fastscan::kBatchSize> accu_res;
//     size_t remaining_dim = padded_dim;

//     while (remaining_dim > kSafeChunkDim) {
//         fastscan::accumulate(codes_ptr, lut_ptr, accu_res.data(), kSafeChunkDim);
//         codes_ptr += kSafeChunkDim << 2;
//         lut_ptr += kSafeChunkDim << 2;
//         for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//             accu_arr.data()[i] += accu_res[i];
//         }
//         remaining_dim -= kSafeChunkDim;
//     }

//     fastscan::accumulate(codes_ptr, lut_ptr, accu_res.data(), remaining_dim);
//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//         accu_arr.data()[i] += accu_res[i];
//     }

//     ConstRowMajorArrayMap<float> f_add_arr(cur_batch.f_add(), 1, fastscan::kBatchSize);
//     ConstRowMajorArrayMap<float> f_rescale_arr(
//         cur_batch.f_rescale(), 1, fastscan::kBatchSize
//     );
//     ConstRowMajorArrayMap<float> f_error_arr(cur_batch.f_error(), 1, fastscan::kBatchSize);

//     RowMajorArrayMap<float> est_dist_arr(est_distance, 1, fastscan::kBatchSize);
//     RowMajorArrayMap<float> ip_x0_qr_arr(ip_x0_qr, 1, fastscan::kBatchSize);
//     RowMajorArrayMap<float> low_dist_arr(low_distance, 1, fastscan::kBatchSize);

//     ip_x0_qr_arr = q_obj.delta() * (accu_arr.template cast<float>()) + q_obj.sum_vl_lut();

//     est_dist_arr =
//         f_add_arr + q_obj.g_add() + f_rescale_arr * (ip_x0_qr_arr + q_obj.k1xsumq());

//     low_dist_arr = est_dist_arr - f_error_arr * q_obj.g_error();
// }
// inline void split_batch_estdist(
//     const char* batch_data,
//     const SherryBatchQuery<float>& q_obj,
//     size_t padded_dim,
//     float* est_distance,
//     float* low_distance,
//     float* ip_x0_qr,
//     bool use_hacc
// ) {
//     ConstSherryBatchDataMap<float> cur_batch(batch_data, padded_dim);
//     RowMajorArray<int32_t> accu_arr(1, fastscan::kBatchSize);
//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) accu_arr.data()[i] = 0;

//     // 每条向量的负号计数器
//     std::array<int, fastscan::kBatchSize> neg_counts;
//     neg_counts.fill(0);

//     const fastscan::SherryMicroBlock* block_ptr = cur_batch.hot_blocks();
//     size_t num_micro_blocks = cur_batch.hot_block_count(padded_dim);
//     const int8_t* lut_ptr = q_obj.lut();

//     // 1. 核心循环：遍历所有 64 字节微块
//     for (size_t b = 0; b < num_micro_blocks; ++b) {
//         // 每个 SherryMicroBlock 物理上包含 3 个 4 维块
//         for (int sub_b = 0; sub_b < 3; ++sub_b) {
//             std::array<uint16_t, fastscan::kBatchSize> accu_res;
            
//             // 🔴 修正：accumulate 处理的是一个 4 维块对应的 16 字节 shapes
//             fastscan::accumulate(
//                 reinterpret_cast<const uint8_t*>(block_ptr[b].shapes[sub_b]), 
//                 reinterpret_cast<const uint8_t*>(lut_ptr), 
//                 accu_res.data(), 
//                 4 // 每次处理 4 维（一个完整的 4-bit 块）
//             );
            
//             for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//                 accu_arr.data()[i] += accu_res[i];
//             }
            
//             // 统计符号位
//             uint32_t s_mask = block_ptr[b].signs[sub_b];
//             if (s_mask != 0) { // 性能优化：只有存在负号时才遍历
//                 for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//                     neg_counts[i] += (s_mask >> i) & 1;
//                 }
//             }
            
//             // 步进 LUT 指针：一个 4 维块对应 16 字节 LUT
//             lut_ptr += 16; 
//         }
//     }

//     // 2. 还原与计算
//     float vl = q_obj.vl_lut();
//     float delta = q_obj.delta();
//     int B = static_cast<int>(q_obj.num_blocks()); // padded_dim / 4
    
//     RowMajorArrayMap<float> ip_x0_qr_arr(ip_x0_qr, 1, fastscan::kBatchSize);
//     RowMajorArrayMap<float> est_dist_arr(est_distance, 1, fastscan::kBatchSize);
//     ConstRowMajorArrayMap<float> f_add_arr(cur_batch.f_add(), 1, fastscan::kBatchSize);

//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//         // 内积还原公式：IP = (Acc * delta) + (B - 2C) * vl
//         float final_ip = delta * static_cast<float>(accu_arr.data()[i]) + 
//                          static_cast<float>(B - 2 * neg_counts[i]) * vl;
        
//         ip_x0_qr_arr.data()[i] = final_ip;
        
//         // L2 距离：Dist = ||Q||^2 + ||B||^2 - 2 * IP
//         // g_add() 应当存储旋转后 Query 的范数平方
//         est_dist_arr.data()[i] = q_obj.g_add() + f_add_arr.data()[i] - 2.0f * final_ip;
//     }
// }

inline void split_batch_estdist(
    const char* batch_data,
    const SherryBatchQuery<float>& q_obj,
    size_t padded_dim,
    float* est_distance,
    float* low_distance,
    float* ip_x0_qr,
    bool use_hacc
) {
    ConstSherryBatchDataMap<float> cur_batch(batch_data, padded_dim);

    const fastscan::SherryMicroBlock* block_ptr = cur_batch.hot_blocks();
    size_t num_micro_blocks = cur_batch.hot_block_count(padded_dim);
    const int8_t* lut_ptr = q_obj.lut();
    
    // 两个 16-bit 的累加器
    __m256i accu_0_15  = _mm256_setzero_si256(); 
    __m256i accu_16_31 = _mm256_setzero_si256(); 
    
    // 统计负号的个数，用于最终修正
    std::array<int, fastscan::kBatchSize> neg_counts = {0};

    // for (size_t b = 0; b < num_micro_blocks; ++b) {
    //     // 每个 64 字节块内有 3 个 4 维子块
    //     for (int sub_b = 0; sub_b < 3; ++sub_b) {
    //         uint32_t s_mask = block_ptr[b].signs[sub_b];
            
    //         // 统计负号
    //         for (size_t v = 0; v < fastscan::kBatchSize; ++v) {
    //             neg_counts[v] += (s_mask >> v) & 1;
    //         }

    //         // 🌟 核心：调用新封装的 sherry 累加器！
    //         fastscan::accumulate_sherry(
    //             block_ptr[b].shapes[sub_b], 
    //             s_mask, 
    //             lut_ptr, 
    //             accu_0_15, 
    //             accu_16_31
    //         );

    //         // LUT 指针步进 16 字节
    //         lut_ptr += 16; 
    //     }
    // }
    for (size_t b = 0; b < num_micro_blocks; ++b) {
        
        // 统计负号 (3 个子块一起统)
        for (size_t v = 0; v < fastscan::kBatchSize; ++v) {
            neg_counts[v] += ((block_ptr[b].signs[0] >> v) & 1) + 
                             ((block_ptr[b].signs[1] >> v) & 1) + 
                             ((block_ptr[b].signs[2] >> v) & 1);
        }

        // 一次性调用展开的 Block Kernel 处理 12 个维度
        fastscan::accumulate_sherry_block(
            block_ptr[b], 
            lut_ptr, 
            accu_0_15, 
            accu_16_31
        );

        // LUT 指针一次性步进 48 字节 (3 * 16)
        lut_ptr += 48; 
    }

    // --- 循环结束，还原真实距离 ---
    alignas(32) int16_t accu_res[32];
    _mm256_storeu_si256((__m256i*)&accu_res[0], accu_0_15);
    _mm256_storeu_si256((__m256i*)&accu_res[16], accu_16_31);

    float vl = q_obj.vl_lut();
    float delta = q_obj.delta();
    int B = static_cast<int>(q_obj.num_blocks());
    
    ConstRowMajorArrayMap<float> f_add_arr(cur_batch.f_add(), 1, fastscan::kBatchSize);
    ConstRowMajorArrayMap<float> f_rescale_arr(cur_batch.f_rescale(), 1, fastscan::kBatchSize);
    ConstRowMajorArrayMap<float> f_error_arr(cur_batch.f_error(), 1, fastscan::kBatchSize);

    for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
        // 内积还原：IP = (Acc * delta) + (B - 2C) * vl
        float final_ip = delta * static_cast<float>(accu_res[i]) + 
                         static_cast<float>(B - 2 * neg_counts[i]) * vl;
        
        ip_x0_qr[i] = final_ip;
        
        est_distance[i] = q_obj.g_add() + f_add_arr.data()[i] + f_rescale_arr.data()[i] * final_ip;
        low_distance[i] = est_distance[i] - f_error_arr.data()[i] * q_obj.g_error();
    }
}

// inline void split_batch_estdist(
//     const char* batch_data,
//     const SherryBatchQuery<float>& q_obj,
//     size_t padded_dim,
//     float* est_distance,
//     float* low_distance,
//     float* ip_x0_qr,
//     bool use_hacc
// ) {
//     ConstSherryBatchDataMap<float> cur_batch(batch_data, padded_dim);

//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) ip_x0_qr[i] = 0.0f;
//     std::array<int, fastscan::kBatchSize> neg_counts = {0};

//     const fastscan::SherryMicroBlock* block_ptr = cur_batch.hot_blocks();
//     size_t num_micro_blocks = cur_batch.hot_block_count(padded_dim);
//     const int8_t* lut_ptr = q_obj.lut();
//     float vl = q_obj.vl_lut();
//     float delta = q_obj.delta();

//     for (size_t b = 0; b < num_micro_blocks; ++b) {
//         for (int sub_b = 0; sub_b < 3; ++sub_b) {
//             uint32_t s_mask = block_ptr[b].signs[sub_b];
//             const int8_t* current_lut = lut_ptr + (b * 3 + sub_b) * 16;

//             for (size_t v = 0; v < fastscan::kBatchSize; ++v) {
//                 // 🌟 匹配你的新布局解包方式
//                 uint8_t shapes_byte = block_ptr[b].shapes[sub_b][v % 16];
//                 uint8_t shape = (v < 16) ? (shapes_byte & 0x0F) : (shapes_byte >> 4);

//                 float block_ip = static_cast<float>(current_lut[shape]) * delta + vl;
                
//                 if ((s_mask >> v) & 1) {
//                     block_ip = -block_ip;
//                     neg_counts[v]++;
//                 }
//                 ip_x0_qr[v] += block_ip;
//             }
//         }
//     }

//     // 后处理计算距离
//     ConstRowMajorArrayMap<float> f_add_arr(cur_batch.f_add(), 1, fastscan::kBatchSize);
//     ConstRowMajorArrayMap<float> f_rescale_arr(cur_batch.f_rescale(), 1, fastscan::kBatchSize);
//     ConstRowMajorArrayMap<float> f_error_arr(cur_batch.f_error(), 1, fastscan::kBatchSize);

//     for (size_t i = 0; i < fastscan::kBatchSize; ++i) {
//         est_distance[i] = q_obj.g_add() + f_add_arr.data()[i] + f_rescale_arr.data()[i] * ip_x0_qr[i];
//         low_distance[i] = est_distance[i] - f_error_arr.data()[i] * q_obj.g_error();
//     }
// }

// /**
//  * @brief Use ex-data bits to get more accurate distance
//  *
//  * @tparam Query
//  * @param ex_data ex data, refer to ExDataMap in data_layout.hpp
//  * @param ip_func_  inner product function for compactly stored ex codes
//  * @param q_obj
//  * @param padded_dim
//  * @param ex_bits
//  * @param ip_x0_qr  intermediate result generated by 1-bit distance estimation
//  * @return float
//  */
// template <class Query>
// inline float split_distance_boosting(
//     const char* ex_data,
//     float (*ip_func_)(const float*, const uint8_t*, size_t),
//     const Query& q_obj,
//     size_t padded_dim,
//     size_t ex_bits,
//     float ip_x0_qr
// ) {
//     ConstExDataMap<float> cur_ex(ex_data, padded_dim, ex_bits);

//     float ex_dist =
//         cur_ex.f_add_ex() + q_obj.g_add() +
//         (cur_ex.f_rescale_ex() *
//          (static_cast<float>(1 << ex_bits) * ip_x0_qr +
//           ip_func_(q_obj.rotated_query(), cur_ex.ex_code(), padded_dim) + q_obj.kbxsumq()));

//     return ex_dist;
// }

}  // namespace rabitqlib
