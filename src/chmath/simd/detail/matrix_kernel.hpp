#pragma once
#include <cstddef>
#include <type_traits>

#ifndef CHMATH_ENABLE_SIMD
#define CHMATH_ENABLE_SIMD 1
#endif
#if CHMATH_ENABLE_SIMD &&                                                                          \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define CHMATH_DETAIL_MATRIX_SSE2 1
#include <emmintrin.h>
#elif CHMATH_ENABLE_SIMD && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#define CHMATH_DETAIL_MATRIX_NEON 1
#include <arm_neon.h>
#endif

namespace chm::detail {
#if defined(CHMATH_DETAIL_MATRIX_SSE2) || defined(CHMATH_DETAIL_MATRIX_NEON)
inline constexpr bool native_mat4_kernel = true;
#else
inline constexpr bool native_mat4_kernel = false;
#endif

// Internal kernel: column-major, naturally aligned float storage. Output must
// not overlap either input. The public value-returning operator ensures this.
inline void multiply_mat4_float(const float *a, const float *b, float *out) noexcept {
#if defined(CHMATH_DETAIL_MATRIX_SSE2)
    const auto a0 = _mm_loadu_ps(a), a1 = _mm_loadu_ps(a + 4), a2 = _mm_loadu_ps(a + 8),
               a3 = _mm_loadu_ps(a + 12);
    for (std::size_t j = 0; j < 4; ++j) {
        const auto column = _mm_loadu_ps(b + 4 * j);
        auto sum =
            _mm_add_ps(_mm_setzero_ps(),
                       _mm_mul_ps(a0, _mm_shuffle_ps(column, column, _MM_SHUFFLE(0, 0, 0, 0))));
        sum = _mm_add_ps(sum,
                         _mm_mul_ps(a1, _mm_shuffle_ps(column, column, _MM_SHUFFLE(1, 1, 1, 1))));
        sum = _mm_add_ps(sum,
                         _mm_mul_ps(a2, _mm_shuffle_ps(column, column, _MM_SHUFFLE(2, 2, 2, 2))));
        sum = _mm_add_ps(sum,
                         _mm_mul_ps(a3, _mm_shuffle_ps(column, column, _MM_SHUFFLE(3, 3, 3, 3))));
        _mm_storeu_ps(out + 4 * j, sum);
    }
#elif defined(CHMATH_DETAIL_MATRIX_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    const auto a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4), a2 = vld1q_f32(a + 8),
               a3 = vld1q_f32(a + 12);
    for (std::size_t j = 0; j < 4; ++j) {
        const auto column = vld1q_f32(b + 4 * j);
        auto sum = vaddq_f32(vdupq_n_f32(0), vmulq_laneq_f32(a0, column, 0));
        sum = vaddq_f32(sum, vmulq_laneq_f32(a1, column, 1));
        sum = vaddq_f32(sum, vmulq_laneq_f32(a2, column, 2));
        sum = vaddq_f32(sum, vmulq_laneq_f32(a3, column, 3));
        vst1q_f32(out + 4 * j, sum);
    }
#elif defined(CHMATH_DETAIL_MATRIX_NEON)
    const auto a0 = vld1q_f32(a), a1 = vld1q_f32(a + 4), a2 = vld1q_f32(a + 8),
               a3 = vld1q_f32(a + 12);
    for (std::size_t j = 0; j < 4; ++j) {
        auto sum = vaddq_f32(vdupq_n_f32(0), vmulq_f32(a0, vdupq_n_f32(b[4 * j])));
        sum = vaddq_f32(sum, vmulq_f32(a1, vdupq_n_f32(b[4 * j + 1])));
        sum = vaddq_f32(sum, vmulq_f32(a2, vdupq_n_f32(b[4 * j + 2])));
        sum = vaddq_f32(sum, vmulq_f32(a3, vdupq_n_f32(b[4 * j + 3])));
        vst1q_f32(out + 4 * j, sum);
    }
#else
    for (std::size_t j = 0; j < 4; ++j)
        for (std::size_t i = 0; i < 4; ++i) {
            float sum{};
            for (std::size_t k = 0; k < 4; ++k)
                sum += a[4 * k + i] * b[4 * j + k];
            out[4 * j + i] = sum;
        }
#endif
}

// Internal kernel: column-major float 4x4 matrix times a 4-component vector.
// `out` receives all four lanes and must not alias `a` or `b`. Multiply and add
// order matches the generic operator*(mat, vec) so results are identical.
inline void multiply_mat4_vec4_float(const float *a, const float *b, float *out) noexcept {
#if defined(CHMATH_DETAIL_MATRIX_SSE2)
    auto sum = _mm_mul_ps(_mm_loadu_ps(a), _mm_set1_ps(b[0]));
    sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(a + 4), _mm_set1_ps(b[1])));
    sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(a + 8), _mm_set1_ps(b[2])));
    sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(a + 12), _mm_set1_ps(b[3])));
    _mm_storeu_ps(out, sum);
#elif defined(CHMATH_DETAIL_MATRIX_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    const auto column = vld1q_f32(b);
    auto sum = vmulq_laneq_f32(vld1q_f32(a), column, 0);
    sum = vaddq_f32(sum, vmulq_laneq_f32(vld1q_f32(a + 4), column, 1));
    sum = vaddq_f32(sum, vmulq_laneq_f32(vld1q_f32(a + 8), column, 2));
    sum = vaddq_f32(sum, vmulq_laneq_f32(vld1q_f32(a + 12), column, 3));
    vst1q_f32(out, sum);
#elif defined(CHMATH_DETAIL_MATRIX_NEON)
    auto sum = vmulq_f32(vld1q_f32(a), vdupq_n_f32(b[0]));
    sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(a + 4), vdupq_n_f32(b[1])));
    sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(a + 8), vdupq_n_f32(b[2])));
    sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(a + 12), vdupq_n_f32(b[3])));
    vst1q_f32(out, sum);
#else
    for (std::size_t i = 0; i < 4; ++i)
        out[i] = ((a[i] * b[0] + a[4 + i] * b[1]) + a[8 + i] * b[2]) + a[12 + i] * b[3];
#endif
}
// Transpose small contiguous blocks in registers. The row accessor allows
// each source row to be a distinct vec without indexing across its storage.
template <class T, std::size_t Rows, std::size_t Cols>
inline constexpr bool blocked_transpose =
#if defined(CHMATH_DETAIL_MATRIX_SSE2)
    (std::is_same_v<T, float> && Rows >= 16 && Cols >= 16) ||
    (std::is_same_v<T, double> && Rows >= 32 && Cols >= 32 &&
     (Cols % 2 == 0 || Cols >= 64));
#elif defined(CHMATH_DETAIL_MATRIX_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    (std::is_same_v<T, float> || std::is_same_v<T, double>) && Rows >= 16 && Cols >= 16;
#else
    (std::is_same_v<T, float> || std::is_same_v<T, double>) && Rows >= 64 && Cols >= 64;
#endif

template <std::size_t Rows, std::size_t Cols, class T, class Row>
inline void transpose_to(T *dst, Row row) noexcept {
#if defined(CHMATH_DETAIL_MATRIX_SSE2) || \
    (defined(CHMATH_DETAIL_MATRIX_NEON) && (defined(__aarch64__) || defined(_M_ARM64)))
    constexpr std::size_t width = 16 / sizeof(T);
    // Group adjacent stores on long rows to limit cache conflicts.
    constexpr std::size_t block = Rows >= 128 && Cols >= 128 ? 4 * width :
                                  Rows % (2 * width) == 0 ? 2 * width : width;
    constexpr std::size_t last = Cols - Cols % width;
#else
    constexpr std::size_t block = 8;
    constexpr std::size_t last = 0;
#endif
    constexpr std::size_t end = Rows - Rows % block;
    // Let Clang unroll the register tile, but keep the traversal loops
    // compact when both dimensions are compile-time constants.
#if defined(__clang__) && (defined(CHMATH_DETAIL_MATRIX_SSE2) || defined(CHMATH_DETAIL_MATRIX_NEON))
#pragma clang loop unroll(disable)
#endif
    for (std::size_t i = 0; i < end; i += block) {
#if defined(CHMATH_DETAIL_MATRIX_SSE2) || \
    (defined(CHMATH_DETAIL_MATRIX_NEON) && (defined(__aarch64__) || defined(_M_ARM64)))
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (std::size_t j = 0; j < last; j += width) {
            for (std::size_t k = i; k < i + block; k += width) {
                auto *out = dst + j * Rows + k;
#if defined(CHMATH_DETAIL_MATRIX_SSE2)
                if constexpr (std::is_same_v<T, float>) {
                    auto a = _mm_loadu_ps(row(k) + j);
                    auto b = _mm_loadu_ps(row(k + 1) + j);
                    auto c = _mm_loadu_ps(row(k + 2) + j);
                    auto d = _mm_loadu_ps(row(k + 3) + j);
                    _MM_TRANSPOSE4_PS(a, b, c, d);
                    _mm_storeu_ps(out, a);
                    _mm_storeu_ps(out + Rows, b);
                    _mm_storeu_ps(out + 2 * Rows, c);
                    _mm_storeu_ps(out + 3 * Rows, d);
                } else {
                    const auto a = _mm_loadu_pd(row(k) + j);
                    const auto b = _mm_loadu_pd(row(k + 1) + j);
                    _mm_storeu_pd(out, _mm_unpacklo_pd(a, b));
                    _mm_storeu_pd(out + Rows, _mm_unpackhi_pd(a, b));
                }
#else
                if constexpr (std::is_same_v<T, float>) {
                    const auto a = vld1q_f32(row(k) + j);
                    const auto b = vld1q_f32(row(k + 1) + j);
                    const auto c = vld1q_f32(row(k + 2) + j);
                    const auto d = vld1q_f32(row(k + 3) + j);
                    const auto ab = vtrnq_f32(a, b);
                    const auto cd = vtrnq_f32(c, d);
                    vst1q_f32(out, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
                    vst1q_f32(out + Rows, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
                    vst1q_f32(out + 2 * Rows, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
                    vst1q_f32(out + 3 * Rows, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
                } else {
                    const auto a = vld1q_f64(row(k) + j);
                    const auto b = vld1q_f64(row(k + 1) + j);
                    vst1q_f64(out, vzip1q_f64(a, b));
                    vst1q_f64(out + Rows, vzip2q_f64(a, b));
                }
#endif
            }
        }
#endif
        for (std::size_t j = last; j < Cols; ++j)
            for (std::size_t k = i; k < i + block; ++k)
                dst[j * Rows + k] = row(k)[j];
    }
    for (std::size_t i = end; i < Rows; ++i)
        for (std::size_t j = 0; j < Cols; ++j)
            dst[j * Rows + i] = row(i)[j];
}

} // namespace chm::detail
#undef CHMATH_DETAIL_MATRIX_SSE2
#undef CHMATH_DETAIL_MATRIX_NEON
