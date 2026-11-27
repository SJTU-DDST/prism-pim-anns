#ifndef DPU_UTILS_H
#define DPU_UTILS_H

#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <defs.h>
#include "../share/global.h"
#include "dpu_global.h"


static inline int16_t bitwise_abs(DATA_TYPE a, DATA_TYPE b) {
    int16_t diff = (int16_t)a - (int16_t)b;
    return (diff ^ (diff >> 15)) - (diff >> 15);
}

static inline uint8_t absolute_diff(DATA_TYPE a, DATA_TYPE b) {
    return (a ^ b) - (((a ^ b) & (a - b)) >> 7);
}

// SIFT 和 SpaceV 的差值范围为 [-255, 255]，镜像表的零差值位于索引 255。
#if USE_SIGNED_LUT
    #define LUT_SIZE 512
    #define GET_DIST_LUT(diff) (SQUARE_LUT[(int)(diff) + 255])
#else
    #define LUT_SIZE 256
    #define GET_DIST_LUT(diff) (SQUARE_LUT[abs((int)(diff))])
#endif

extern const uint16_t SQUARE_LUT[LUT_SIZE];



// // F: 定点数的小数位数。8位精度足够。
// static const int F = 8;

// // 高性能定点近似log2函数 (无乘除)
// // 返回 log2(n) * 2^F
// static inline uint32_t approx_log2_fixed_point(uint32_t n) {
//     if (n == 0) return 0;

//     // p = floor(log2(n))
//     uint32_t p = 31 - __builtin_clz(n);

//     // 提取小数部分，执行 (x - 2^p) << F >> p
//     uint32_t x_minus_2p = n - (1U << p);
//     uint32_t fraction = (x_minus_2p << F) >> p;

//     return (p << F) + fraction;
// }

// // 统一的、可扩展的阈值计算函数
// // b: 当前段编号 (0 to N-1)
// // N: NUM_CHECKPOINTS
// // max_allowed: 堆顶最大距离
// static inline uint32_t calculate_unified_threshold(int b, int N, uint32_t max_allowed) {
//     // 参数A，用于调整曲线形状
//     const int A = 2;

//     // 计算分子和分母
//     // 增加一个小的线性项 b/16 来抬高曲线，满足更严格的约束
//     uint32_t numerator_log = approx_log2_fixed_point(b + A);
//     uint32_t numerator = numerator_log + (b << (F - 4)); // b/16 * 2^F

//     uint32_t denominator_log = approx_log2_fixed_point((N - 1) + A);
//     uint32_t denominator = denominator_log + ((N - 1) << (F - 4));

//     if (denominator == 0) return max_allowed;

//     // 使用64位中间变量防止溢出
//     uint64_t temp = (uint64_t)max_allowed * numerator;
//     uint32_t result = temp / denominator;
    
//     // 最终阈值不能超过max_allowed
//     return (result > max_allowed) ? max_allowed : result;
// }


// 对应每个 segment 的缩放因子（整数乘法 + 右移）
#if NUM_CHECKPOINTS == 8
    // 8 个阈值分别是 24/64, 34/64, 42/64, 48/64, 54/64, 60/64, 63/64, 1 
    static const uint8_t THRESH_NUM[NUM_CHECKPOINTS]   = {24, 34, 42, 48, 54, 60, 63, 64};

#elif NUM_CHECKPOINTS == 10
    // 10 个阈值分别是 16/64, 24/64, 30/64, 36/64, 42/64, 48/64, 52/64, 58/64, 63/64, 1 
    static const uint8_t THRESH_NUM[NUM_CHECKPOINTS]   = {16, 24, 30, 36, 42, 48, 52, 58, 63, 64};
#endif


// 使用查找表计算欧几里得距离的平方
static inline uint32_t l2_distance_lut(DATA_TYPE *vec1, DATA_TYPE *vec2) 
{
    uint32_t sum = 0;
    for (int i = 0; i < VECTOR_DIM; ++i) {
        sum += GET_DIST_LUT((int)vec1[i] - (int)vec2[i]);
    }
    return sum; 
}

static inline uint32_t l2_distance_lut_early_exit(DATA_TYPE *vec1, DATA_TYPE *vec2)
{
    uint32_t sum = 0;
    const uint32_t max_allowed = thread_max_dist[me()];
    for (int i = 0; i < VECTOR_DIM; ++i) {
        sum += GET_DIST_LUT((int)vec1[i] - (int)vec2[i]);
        if (sum >= max_allowed)  // 大于堆顶的最大距离，提前退出，减少计算量
            return UINT32_MAX;
    }
    return sum;
}

static inline uint32_t l2_distance_max_check(DATA_TYPE *vec1, DATA_TYPE *vec2, uint8_t priority_dim)
{
    uint32_t sum = 0;
    const uint32_t max_allowed = thread_max_dist[me()];
    // === 先从最大的维度开始往后算起 ===
    for (int i = priority_dim; i < VECTOR_DIM; ++i) {
        sum += GET_DIST_LUT((int)vec1[i] - (int)vec2[i]);
        if (sum >= max_allowed)
            return UINT32_MAX;
    }
    // === 再从头算到最大的维度 ===
    for (int i = 0; i < priority_dim; ++i) {
        sum += GET_DIST_LUT((int)vec1[i] - (int)vec2[i]);
        if (sum >= max_allowed)
            return UINT32_MAX;
    }
    return sum;
}

static inline uint32_t l2_distance_segment_check(DATA_TYPE *vec1, DATA_TYPE *vec2, uint8_t *dims_segment)
{
    uint32_t sum = 0;
    const uint32_t max_allowed = thread_max_dist[me()];
    // 先从方差大的段开始计算
    for (int b = 0; b < NUM_CHECKPOINTS; ++b) {
        int start = dims_segment[b];  // 计算每一个段内的距离
        int end = start + BUCKET_SIZE;
        for (int d = start; d < end; ++d) {
            sum += GET_DIST_LUT((int)vec1[d] - (int)vec2[d]);
        }
        if (sum >= max_allowed)  // 超过阈值，就提前退出
            return UINT32_MAX;
    }
    return sum;
}

// static inline uint32_t l2_distance_segment_compact(DATA_TYPE *vec1, DATA_TYPE *vec2, uint8_t *dims_segment)
// {
//     uint32_t sum = 0;
//     const uint32_t max_allowed = thread_max_dist[me()];

//     // 先从方差大的段开始计算
//     for (int b = 0; b < NUM_CHECKPOINTS; ++b) {
//         // 硬编码约束，根据 sift 维持 Recall = 0.95 时的统计结果得到
//         int start = dims_segment[b];  // 计算每一个段内的距离
//         int end = start + BUCKET_SIZE;
//         for (int d = start; d < end; d += 2) {
//             uint8_t d1 = abs(vec1[d] - vec2[d]);
//             uint8_t d2 = abs(vec1[d+1] - vec2[d+1]);
//             sum += COMBINED_LUT[(d1 << 6) + d2];

//             // 与当前 segment 的阈值进行比较，超过则退出
//             if (sum > max_allowed) {
//                 return UINT32_MAX;
//             }
//         }
//     }
//     return sum;
// }


// 线性阈值过滤，先算小方差的部分，配合线性阈值去筛选。理论上效果应该还可以，实际效果比较差
// 因为我们这里计算的方差大小是一个数据集中的、统计意义上的，不能保证所有数据都适用
// 因此会损害大约20%的数据的查询准确率，只有大约74%
static inline uint32_t l2_distance_segment_linear_check(DATA_TYPE *vec1, DATA_TYPE *vec2, uint8_t *dims_segment) 
{
    uint32_t sum = 0; 
    const uint32_t base_max_allowed = thread_max_dist[me()] >> 3;
    for (int b = NUM_CHECKPOINTS - 1; b > 0; --b) {
        uint32_t curr_threshold = base_max_allowed * (NUM_CHECKPOINTS - b);
        int start = dims_segment[b];
        int end = start + BUCKET_SIZE;
        for (int d = start; d < end; ++d) {
            sum += GET_DIST_LUT((int)vec1[d] - (int)vec2[d]);
            if (sum > curr_threshold) {  
                return UINT32_MAX;
            }
        }
    }
    return sum;
}


#endif // DPU_UTILS_H
