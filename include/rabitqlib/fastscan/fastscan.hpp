// The implementation is largely based on the implementation of Faiss.
// https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-(FastScan)

#pragma once

#include <immintrin.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "rabitqlib/defines.hpp"

namespace rabitqlib::fastscan {

constexpr static size_t kBatchSize = 32;  // number of vectors in each batch

// 专门为 1.25-bit 设计的 64 字节缓存行结构 (微型 SoA)
// 包含 32 个向量在连续 12 个维度上的量化数据
struct alignas(64) SherryMicroBlock {
    uint8_t shapes[3][16]; // 48 Bytes: 3 个 Block 的 Shape 索引
    uint32_t signs[3];     // 12 Bytes: 3 个 Block 的 Sign 掩码
    uint32_t padding;      // 4 Bytes:  对齐填充
};

constexpr static std::array<int, 16> kPos = {
    3 /*0000*/,
    3 /*0001*/,
    2 /*0010*/,
    3 /*0011*/,
    1 /*0100*/,
    3 /*0101*/,
    2 /*0110*/,
    3 /*0111*/,
    0 /*1000*/,
    3 /*1001*/,
    2 /*1010*/,
    3 /*1011*/,
    1 /*1100*/,
    3 /*1101*/,
    2 /*1110*/,
    3 /*1111*/,
};  // all possible combination for a 4 bit string

constexpr static std::array<int, 16> kPerm0 = {
    0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15
};  // data order of packed quantization code, please refer to code and the link offered
    // above for detailed information

template <typename T, class TA>
static inline void get_column(
    const T* src, size_t rows, size_t cols, size_t row, size_t col, TA& dest
) {
    size_t k = 0;
    size_t max_k = std::min(rows - row, dest.size());
    for (; k < max_k; ++k) {
        dest[k] = src[((k + row) * cols) + col];
    }
    if (k < dest.size()) {
        std::fill(dest.begin() + k, dest.end(), 0);
    }
}

/**
 * @brief Pack quantization codes, store in blocks, the data orgnization is illustrated in
 * the link and kPerm0. Since we pack codes as 32-sized groups, if the num is not a multiple
 * of 32, we have to use some space for these absent data
 *
 * @param padded_dim dimension of quantized data (i.e., quantization code)
 * @param quantization_code quantizaiton code, stored as uint8
 * @param num   number of quantization code
 * @param blocks packed quantization code
 */
inline void pack_codes(
    size_t padded_dim, const uint8_t* quantization_code, size_t num, uint8_t* blocks
) {
    size_t num_rd = (num + 31) & ~31;  // round up num of vecs to multiple of batch size(32)

    // consider codes is a matrix
    // rows = number of vectors
    // cols = number of uint8_t of one vector's code
    size_t cols = padded_dim / 8;

    std::array<uint8_t, 32> col;    // column of a batch of code, 8 bits
    std::array<uint8_t, 32> col_0;  // upper 4 bits
    std::array<uint8_t, 32> col_1;  // lower 4 bits

    // pack codes batch by batch
    // each batch contain codes for 32 vectors
    for (size_t row = 0; row < num_rd; row += kBatchSize) {
        // get quantization codes for each column for each batch
        // i.e., we get the codes for 8 dims of 32 vectors and re-orgnize the data layout
        // based on the shuffle SIMD instruction used during quering
        for (size_t i = 0; i < cols; ++i) {
            get_column(quantization_code, num, cols, row, i, col);
            for (size_t j = 0; j < 32; ++j) {
                col_0[j] = col[j] >> 4;
                col_1[j] = col[j] & 15;
            }
            for (size_t j = 0; j < 16; ++j) {
                // the lower 4 bits represent vector 0 to 15
                // the upper 4 bits represent vector 16 to 31
                uint8_t val0 = col_0[kPerm0[j]] | (col_0[kPerm0[j] + 16] << 4);
                uint8_t val1 = col_1[kPerm0[j]] | (col_1[kPerm0[j] + 16] << 4);
                blocks[j] = val0;
                blocks[j + 16] = val1;
            }
            blocks += 32;
        }
    }
}

/**
* @brief 1.25-bit 编码器核心逻辑
* @param v 指向长度为 4 的整数数组首地址 (内容为 -1, 0, 1)
* @param out_shape 输出 4-bit 的形状索引 (0~15)
* @param out_sign_bit 输出 1-bit 的全局符号 (0 或 1)
*/
inline void encode_1_25_block(const int* v, uint8_t& out_shape, uint8_t& out_sign_bit) {
    int zero_idx = 0;
    
    // 初始化为 1 是极其关键的防御性编程！
    // 如果遇到因为 Tail Padding 补齐的全 0 虚拟向量，
    // non_zeros 将保持全 1，防止后续逻辑读到脏数据。
    int non_zeros[3] = {1, 1, 1}; 
    int nz_count = 0;

    // --------------------------------------------------
    // 第一步：遍历这 4 个元素，找出 0 的位置，并按顺序提取非零值
    // --------------------------------------------------
    for (int i = 0; i < 4; ++i) {
        if (v[i] == 0) {
            zero_idx = i;  // 记录 0 的局部索引 (0, 1, 2, 3)
        } else {
            if (nz_count < 3) {
                non_zeros[nz_count++] = v[i];
            }
        }
    }

    // --------------------------------------------------
    // 第二步：提取全局符号 (Global Sign)
    // --------------------------------------------------
    // 我们强行把【第一个非零元素】的符号作为整个 4 维块的全局符号 G
    int G = non_zeros[0]; 
    
    // 如果 G 是负数，说明整个块需要反转，我们记 sign_bit = 1
    out_sign_bit = (G < 0) ? 1 : 0; 

    // --------------------------------------------------
    // 第三步：计算相对符号 (Relative Sign)
    // --------------------------------------------------
    // 我们不再记录绝对的 +1 或 -1，而是记录它们与 G 是否【同号】
    // 同号记为 1，异号记为 0
    int y1 = (non_zeros[1] == G) ? 1 : 0;
    int y2 = (non_zeros[2] == G) ? 1 : 0;

    // --------------------------------------------------
    // 第四步：位运算拼接，生成最终的 4-bit Shape
    // --------------------------------------------------
    // 结构：[ y2 (1 bit) | y1 (1 bit) | zero_idx (2 bits) ]
    out_shape = static_cast<uint8_t>((y2 << 3) | (y1 << 2) | zero_idx);
}

// use fast scan to accumulate one block, dim % 16 == 0
inline void accumulate(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ lp_table,
    uint16_t* __restrict__ result,
    size_t dim
) {
    size_t code_length = dim << 2;
#if defined(__AVX512BW__)
    __m512i c;
    __m512i lo;
    __m512i hi;
    __m512i lut;
    __m512i res_lo;
    __m512i res_hi;

    const __m512i lo_mask = _mm512_set1_epi8(0x0f);
    __m512i accu0 = _mm512_setzero_si512();
    __m512i accu1 = _mm512_setzero_si512();
    __m512i accu2 = _mm512_setzero_si512();
    __m512i accu3 = _mm512_setzero_si512();

    // ! here, we assume the code_length is a multiple of 64, thus the dim must be a
    // ! multiple of 16
    for (size_t i = 0; i < code_length; i += 64) {
        c = _mm512_loadu_si512(&codes[i]);
        lut = _mm512_loadu_si512(&lp_table[i]);
        lo = _mm512_and_si512(c, lo_mask);                        // code of vector 0 to 15
        hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), lo_mask);  // code of vector 16 to 31

        res_lo = _mm512_shuffle_epi8(lut, lo);  // get the target value in lookup table
        res_hi = _mm512_shuffle_epi8(lut, hi);

        // since values in lookup table are represented as i8, we add them as i16 to avoid
        // overflow. Since the data order is 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14,
        // 7, 15, accu0 accumulates for vec 8 to 15 (the upper 8 bits need to be updated
        // since they stored useless info of vec 0 to 7) accu1 accumulates for vec 0 to 7
        // similar for accu2 and accu3
        accu0 = _mm512_add_epi16(accu0, res_lo);
        accu1 = _mm512_add_epi16(accu1, _mm512_srli_epi16(res_lo, 8));
        accu2 = _mm512_add_epi16(accu2, res_hi);
        accu3 = _mm512_add_epi16(accu3, _mm512_srli_epi16(res_hi, 8));
    }
    // remove the influence of upper 8 bits for accu0 and accu2
    accu0 = _mm512_sub_epi16(accu0, _mm512_slli_epi16(accu1, 8));
    accu2 = _mm512_sub_epi16(accu2, _mm512_slli_epi16(accu3, 8));

    // At this point, we already have the correct accumulating result (accu0: 8-15, accu1:
    // 0-7, accu2: 16-23, accu3: 24-31), but we still need to write them back to RAM. Also,
    // each accu contains 4 lines of __m128i and we need to sum them together to get the
    // final results. 512/16=32, so we can use one __m512i to contain all results. The
    // following codes are designed for this purpose. For detailed information, please check
    // the SIMD documentation.
    __m512i ret1 = _mm512_add_epi16(
        _mm512_mask_blend_epi64(0b11110000, accu0, accu1),
        _mm512_shuffle_i64x2(accu0, accu1, 0b01001110)
    );
    __m512i ret2 = _mm512_add_epi16(
        _mm512_mask_blend_epi64(0b11110000, accu2, accu3),
        _mm512_shuffle_i64x2(accu2, accu3, 0b01001110)
    );
    __m512i ret = _mm512_setzero_si512();

    ret = _mm512_add_epi16(ret, _mm512_shuffle_i64x2(ret1, ret2, 0b10001000));
    ret = _mm512_add_epi16(ret, _mm512_shuffle_i64x2(ret1, ret2, 0b11011101));

    _mm512_storeu_si512(result, ret);

#elif defined(__AVX2__)
    __m256i c, lo, hi, lut, res_lo, res_hi;

    __m256i low_mask = _mm256_set1_epi8(0xf);
    __m256i accu0 = _mm256_setzero_si256();
    __m256i accu1 = _mm256_setzero_si256();
    __m256i accu2 = _mm256_setzero_si256();
    __m256i accu3 = _mm256_setzero_si256();

    for (size_t i = 0; i < code_length; i += 64) {
        c = _mm256_loadu_si256((__m256i*)&codes[i]);
        lut = _mm256_loadu_si256((__m256i*)&lp_table[i]);
        lo = _mm256_and_si256(c, low_mask);
        hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask);

        res_lo = _mm256_shuffle_epi8(lut, lo);
        res_hi = _mm256_shuffle_epi8(lut, hi);

        accu0 = _mm256_add_epi16(accu0, res_lo);
        accu1 = _mm256_add_epi16(accu1, _mm256_srli_epi16(res_lo, 8));
        accu2 = _mm256_add_epi16(accu2, res_hi);
        accu3 = _mm256_add_epi16(accu3, _mm256_srli_epi16(res_hi, 8));

        c = _mm256_loadu_si256((__m256i*)&codes[i + 32]);
        lut = _mm256_loadu_si256((__m256i*)&lp_table[i + 32]);
        lo = _mm256_and_si256(c, low_mask);
        hi = _mm256_and_si256(_mm256_srli_epi16(c, 4), low_mask);

        res_lo = _mm256_shuffle_epi8(lut, lo);
        res_hi = _mm256_shuffle_epi8(lut, hi);

        accu0 = _mm256_add_epi16(accu0, res_lo);
        accu1 = _mm256_add_epi16(accu1, _mm256_srli_epi16(res_lo, 8));
        accu2 = _mm256_add_epi16(accu2, res_hi);
        accu3 = _mm256_add_epi16(accu3, _mm256_srli_epi16(res_hi, 8));
    }

    accu0 = _mm256_sub_epi16(accu0, _mm256_slli_epi16(accu1, 8));
    __m256i dis0 = _mm256_add_epi16(
        _mm256_permute2f128_si256(accu0, accu1, 0x21),
        _mm256_blend_epi32(accu0, accu1, 0xF0)
    );
    _mm256_storeu_si256((__m256i*)result, dis0);

    accu2 = _mm256_sub_epi16(accu2, _mm256_slli_epi16(accu3, 8));
    __m256i dis1 = _mm256_add_epi16(
        _mm256_permute2f128_si256(accu2, accu3, 0x21),
        _mm256_blend_epi32(accu2, accu3, 0xF0)
    );
    _mm256_storeu_si256((__m256i*)&result[16], dis1);
#else
    std::cerr << "no avx simd supported!\n";
    exit(1);
#endif
}

// #if defined(__AVX2__)
// /**
//  * @brief 针对 1.25-bit Sherry 算法定制的累加器
//  * 
//  * @param shapes    16字节的形索引 (低4位=Vec0-15, 高4位=Vec16-31)
//  * @param sign_mask 32位的符号掩码 (第i位为1表示Vec_i需要翻转符号)
//  * @param lut       16字节的查找表
//  * @param accu_0_15 用于累加 Vector 0~15 的 16-bit 寄存器
//  * @param accu_16_31 用于累加 Vector 16~31 的 16-bit 寄存器
//  */
// inline void accumulate_sherry(
//     const uint8_t* __restrict__ shapes,
//     uint32_t sign_mask,
//     const int8_t* __restrict__ lut,
//     __m256i& accu_0_15,
//     __m256i& accu_16_31
// ) {
//     // 1. 广播 16 字节的查表 LUT 到 256 位
//     __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lut));

//     // 2. 加载 Shapes 并进行高低位分离 (适配标准 FastScan 布局)
//     __m128i shapes_128 = _mm_loadu_si128((const __m128i*)shapes);
//     __m256i shapes_256 = _mm256_broadcastsi128_si256(shapes_128); 
//     __m256i shifted = _mm256_srli_epi16(shapes_256, 4);
//     __m256i blended = _mm256_blend_epi32(shapes_256, shifted, 0xF0);
//     __m256i idx = _mm256_and_si256(blended, _mm256_set1_epi8(0x0F));

//     // 3. SIMD 并行查表 (得到绝对点积 A)
//     __m256i val = _mm256_shuffle_epi8(lut256, idx);

//     // 4. 处理符号翻转 (将 32-bit 展开为 32 个 bytes: 1 表示保持，-1 表示翻转)
//     alignas(32) int8_t signs[32];
//     for (int v = 0; v < 32; ++v) {
//         signs[v] = ((sign_mask >> v) & 1) ? -1 : 1; 
//     }
//     __m256i sign_vec = _mm256_load_si256((const __m256i*)signs);
    
//     // 神级指令：如果 sign_vec 对应位置为负数，就将 val 翻转
//     __m256i signed_val = _mm256_sign_epi8(val, sign_vec);

//     // 5. 拓宽到 16-bit 并累加，防止 8-bit 溢出
//     __m128i val_0_15 = _mm256_castsi256_si128(signed_val);
//     __m128i val_16_31 = _mm256_extracti128_si256(signed_val, 1);

//     accu_0_15 = _mm256_add_epi16(accu_0_15, _mm256_cvtepi8_epi16(val_0_15));
//     accu_16_31 = _mm256_add_epi16(accu_16_31, _mm256_cvtepi8_epi16(val_16_31));
// }
// #endif
#if defined(__AVX2__)
/**
 * @brief 终极版 1.25-bit 累加器 (循环展开)
 * 
 * 直接处理一个完整的 SherryMicroBlock (包含 3 个 4-bit shape 块，即 12 个维度)
 */
inline void accumulate_sherry_block(
    const fastscan::SherryMicroBlock& block,
    const int8_t* __restrict__ lut_ptr, // 指向对应 3x16 = 48 字节的 LUT 起点
    __m256i& accu_0_15,
    __m256i& accu_16_31
) {
    // === 提前准备常量掩码 ===
    __m256i low_mask = _mm256_set1_epi8(0x0F);

    // === Block 0 (维度 0~3) ===
    __m256i lut_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_ptr)));
    __m256i shape_0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)block.shapes[0]));
    __m256i idx_0 = _mm256_and_si256(_mm256_blend_epi32(shape_0, _mm256_srli_epi16(shape_0, 4), 0xF0), low_mask);
    __m256i val_0 = _mm256_shuffle_epi8(lut_0, idx_0);
    
    // 生成 Block 0 的符号掩码并翻转
    alignas(32) int8_t s_arr0[32];
    for (int v = 0; v < 32; ++v) s_arr0[v] = ((block.signs[0] >> v) & 1) ? -1 : 1;
    val_0 = _mm256_sign_epi8(val_0, _mm256_load_si256((const __m256i*)s_arr0));

    // 拓宽并累加 Block 0
    accu_0_15 = _mm256_add_epi16(accu_0_15, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val_0)));
    accu_16_31 = _mm256_add_epi16(accu_16_31, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val_0, 1)));

    // === Block 1 (维度 4~7) ===
    __m256i lut_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_ptr + 16)));
    __m256i shape_1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)block.shapes[1]));
    __m256i idx_1 = _mm256_and_si256(_mm256_blend_epi32(shape_1, _mm256_srli_epi16(shape_1, 4), 0xF0), low_mask);
    __m256i val_1 = _mm256_shuffle_epi8(lut_1, idx_1);
    
    alignas(32) int8_t s_arr1[32];
    for (int v = 0; v < 32; ++v) s_arr1[v] = ((block.signs[1] >> v) & 1) ? -1 : 1;
    val_1 = _mm256_sign_epi8(val_1, _mm256_load_si256((const __m256i*)s_arr1));

    accu_0_15 = _mm256_add_epi16(accu_0_15, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val_1)));
    accu_16_31 = _mm256_add_epi16(accu_16_31, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val_1, 1)));

    // === Block 2 (维度 8~11) ===
    __m256i lut_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_ptr + 32)));
    __m256i shape_2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)block.shapes[2]));
    __m256i idx_2 = _mm256_and_si256(_mm256_blend_epi32(shape_2, _mm256_srli_epi16(shape_2, 4), 0xF0), low_mask);
    __m256i val_2 = _mm256_shuffle_epi8(lut_2, idx_2);
    
    alignas(32) int8_t s_arr2[32];
    for (int v = 0; v < 32; ++v) s_arr2[v] = ((block.signs[2] >> v) & 1) ? -1 : 1;
    val_2 = _mm256_sign_epi8(val_2, _mm256_load_si256((const __m256i*)s_arr2));

    accu_0_15 = _mm256_add_epi16(accu_0_15, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(val_2)));
    accu_16_31 = _mm256_add_epi16(accu_16_31, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(val_2, 1)));
}
#endif

// pack lookup table for fastscan, for each 4 dim, we have 16 (2^4) different results
// ! dim % 4 == 0
template <typename T>
inline void pack_lut(size_t dim, const T* __restrict__ query, T* __restrict__ lut) {
    size_t num_codebook = dim >> 2;
    for (size_t i = 0; i < num_codebook; ++i) {
        lut[0] = 0;
        for (size_t j = 1; j < 16; ++j) {
            lut[j] = lut[j - LOWBIT(j)] + query[kPos[j]];
        }
        lut += 16;
        query += 4;
    }
}

template <typename T>
inline void pack_lut_125bit(size_t padded_dim, const T* query, float* out_lut) {
    size_t num_blocks = padded_dim / 4;
    for (size_t b = 0; b < num_blocks; ++b) {
        const T* q = query + (b * 4);
        float* out = out_lut + (b * 16);
        for (int shape = 0; shape < 16; ++shape) {
            int zero_idx = shape & 3;            
            int y1 = (shape >> 2) & 1;           
            int y2 = (shape >> 3) & 1;           
            float dot = 0.0f;
            int nz_count = 0;
            for (int i = 0; i < 4; ++i) {
                if (i == zero_idx) continue;
                int sign = 1; 
                if (nz_count == 1) sign = y1 ? 1 : -1;
                if (nz_count == 2) sign = y2 ? 1 : -1;
                dot += sign * q[i];
                nz_count++;
            }
            out[shape] = dot;
        }
    }
}

}  // namespace rabitqlib::fastscan