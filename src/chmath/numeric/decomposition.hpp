#pragma once

#include <chmath/matrix/matrix.hpp>
#include <utility>

namespace chm {

namespace detail {
// Callers have already checked finiteness. Independent partial maxima allow
// a column-major scan to use vector lanes without reassociating any sums.
template <floating T, std::size_t R, std::size_t C>
[[nodiscard]] T matrix_abs_max(const mat<T, R, C> &a) noexcept {
    T scale{};
    std::size_t i = 0;
    if constexpr (R * C >= 256 && (std::same_as<T, float> || std::same_as<T, double>)) {
        constexpr std::size_t lanes = 16;
        std::array<T, lanes> maxima{};
        for (; R * C - i >= lanes; i += lanes)
            for (std::size_t j = 0; j < lanes; ++j)
                maxima[j] = std::max(maxima[j], std::abs(a.elements[i + j]));
        scale = *std::max_element(maxima.begin(), maxima.end());
    }
    for (; i < R * C; ++i)
        scale = std::max(scale, std::abs(a.elements[i]));
    return scale;
}
// Keep the x86 dense column loop in the same function as its diagonal
// check. Other targets can skip the scale scan on diagonal inputs.
#if defined(__x86_64__) || defined(_M_X64)
inline constexpr bool early_diagonal_cholesky = false;
#else
inline constexpr bool early_diagonal_cholesky = true;
#endif

template <floating T, std::size_t N>
inline void fill_diagonal_cholesky(std::optional<mat<T, N, N>> &storage, const mat<T, N, N> &a,
                                   T scale, T tolerance) noexcept {
    auto &l = *storage;
    const T factor = std::sqrt(scale);
    for (std::size_t j = 0; j < N; ++j) {
        const T x = a(j, j) / scale;
        if (x <= tolerance) {
            storage.reset();
            return;
        }
        l(j, j) = std::sqrt(x) * factor;
    }
}

// Only the lower triangle is needed for the factorization. Leave the
// value-initialized upper triangle zero and read its input during validation.
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<mat<T, N, N>>
cholesky_factor(const mat<T, N, N> &a, T scale, T tolerance) noexcept {
    std::optional<mat<T, N, N>> storage;
    // Subtracting earlier columns' squares cannot fix a nonpositive leading diagonal.
    if constexpr (N > 1)
        if (!(a(0, 0) > T(0) && a(1, 1) > T(0)))
            return storage;
    auto &l = storage.emplace();
    if constexpr (check_diagonal<T, N> && !early_diagonal_cholesky) {
        if (positive_diagonal(a)) {
            fill_diagonal_cholesky(storage, a, scale, tolerance);
            return storage;
        }
    }
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t i = j; i < N; ++i)
            l(i, j) = a(i, j) / scale;
    // Exact rows can skip all upper-triangle divisions. On x86 the
    // direct tolerance check is faster than a second, strided row scan.
    for (std::size_t i = 0; i < N; ++i) {
#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__i386__) && !defined(_M_IX86)
        bool equal = true;
        for (std::size_t j = 0; j < i; ++j)
            equal &= a(i, j) == a(j, i);
        if (equal)
            continue;
#endif
        for (std::size_t j = 0; j < i; ++j) {
            const T mirrored = a(j, i) / scale;
            if constexpr (std::numeric_limits<T>::digits > std::numeric_limits<double>::digits) {
                if (l(i, j) == mirrored)
                    continue;
            }
            if (std::abs(l(i, j) - mirrored) > tolerance) {
                storage.reset();
                return storage;
            }
        }
    }
    const auto factor_column = [&](auto column) noexcept {
        const std::size_t j = column;
        for (std::size_t k = 0; k < j; ++k) {
            const T coefficient = l(j, k);
            for (std::size_t i = j; i < N; ++i)
                l(i, j) -= l(i, k) * coefficient;
        }
        const T sum = l(j, j);
        if (sum <= tolerance)
            return false;
        const T diagonal = std::sqrt(sum);
        l(j, j) = diagonal;
        for (std::size_t i = j + 1; i < N; ++i)
            l(i, j) /= diagonal;
        return true;
    };
    if constexpr ((N == 16 || N == 32) && (std::same_as<T, float> || std::same_as<T, double>)) {
        // Fixed column bounds let the compiler specialize the contiguous updates
        // and SIMD tails. The fold stops as soon as a pivot fails.
        const bool factored = [&]<std::size_t... J>(std::index_sequence<J...>) {
            return (factor_column(std::integral_constant<std::size_t, J>{}) && ...);
        }(std::make_index_sequence<N>{});
        if (!factored) {
            storage.reset();
            return storage;
        }
    } else {
        for (std::size_t j = 0; j < N; ++j)
            if (!factor_column(j)) {
                storage.reset();
                return storage;
            }
    }
    const T factor = std::sqrt(scale);
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t i = j; i < N; ++i)
            l(i, j) *= factor;
    if (!is_finite(l))
        storage.reset();
    return storage;
}

template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<mat<T, N, N>>
diagonal_cholesky(const mat<T, N, N> &a, T tolerance) noexcept {
    std::optional<mat<T, N, N>> storage;
    if (!is_finite(tolerance) || tolerance < T(0))
        return storage;
    T scale{};
    for (std::size_t i = 0; i < N; ++i)
        scale = std::max(scale, a(i, i));
    storage.emplace();
    fill_diagonal_cholesky(storage, a, scale, tolerance);
    return storage;
}
} // namespace detail

// Symmetric positive-definite factorization A=L*transpose(L).
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<mat<T, N, N>> cholesky(const mat<T, N, N> &a,
                                                          T tolerance = epsilon<T>) noexcept {
    if constexpr (detail::check_diagonal<T, N> && detail::early_diagonal_cholesky) {
        if (detail::positive_diagonal(a))
            return detail::diagonal_cholesky(a, tolerance);
    }
    if (!is_finite(a) || !is_finite(tolerance) || tolerance < T(0))
        return std::nullopt;
    if constexpr (N < 16) {
        // Preserve the unrolled scale scan and row reductions for small matrices.
        T scale{};
        for (T v : a.elements)
            scale = std::max(scale, std::abs(v));
        if (scale == T(0))
            return std::nullopt;
        const auto scaled = a / scale;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < i; ++j)
                if (!detail::almost_equal_value(scaled(i, j), scaled(j, i), tolerance, tolerance))
                    return std::nullopt;
        mat<T, N, N> l;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                T sum = scaled(i, j);
                for (std::size_t k = 0; k < j; ++k)
                    sum -= l(i, k) * l(j, k);
                if (i == j) {
                    if (sum <= tolerance)
                        return std::nullopt;
                    l(i, j) = std::sqrt(sum);
                } else
                    l(i, j) = sum / l(j, j);
            }
        l *= std::sqrt(scale);
        if (!is_finite(l))
            return std::nullopt;
        return l;
    } else {
        const T scale = detail::matrix_abs_max(a);
        if (scale == T(0))
            return std::nullopt;
        return detail::cholesky_factor(a, scale, tolerance);
    }
}
template <floating T, std::size_t R, std::size_t C>
    requires(R >= C)
struct qr_factorization {
    mat<T, R, R> q = mat<T, R, R>::identity();
    mat<T, R, C> r{};
};
namespace detail {
// Apply each reflector to R and let the caller accumulate Q or transform a RHS.
// The latter avoids the R-by-R workspace and O(R*R*C) work of forming full Q.
template <floating T, std::size_t R, std::size_t C, class Apply>
inline void householder_reduce(mat<T, R, C> &r, Apply apply) noexcept {
    for (std::size_t k = 0; k < C; ++k) {
        vec<T, R> v;
        T scale{};
        for (std::size_t i = k; i < R; ++i)
            scale = std::max(scale, std::abs(r(i, k)));
        if (scale == T(0))
            continue;
        for (std::size_t i = k; i < R; ++i)
            v[i] = r(i, k) / scale;
        if constexpr (R <= 4) {
            const T norm = length(v);
            v[k] += std::copysign(norm, v[k]);
            v = normalize(v);
        } else {
            // A nonzero finite scale bounds |v[i]| by one. Its norm cannot
            // overflow or underflow, and the reflector norm follows directly
            // from ||v +/- ||v|| e_k||^2 = 2 ||v|| (||v|| + |v[k]|).
            // Avoid scanning the zero prefix and normalizing the full vector.
            if (!is_finite(scale))
                return; // R already contains a nonfinite value; the caller rejects it.
            T squared{};
            for (std::size_t i = k; i < R; ++i)
                squared += v[i] * v[i];
            const T norm = std::sqrt(squared);
            const T reciprocal = T(1) / std::sqrt(T(2) * norm * (norm + std::abs(v[k])));
            r(k, k) = -std::copysign(norm, v[k]) * scale;
            v[k] += std::copysign(norm, v[k]);
            for (std::size_t i = k; i < R; ++i)
                v[i] *= reciprocal;
        }
        // The pivot column maps directly to +/- its norm; its entries below
        // the diagonal are explicitly zeroed below, so only update later columns.
        std::size_t j = R > 4 ? k + 1 : k;
        // Share the reflector across independent columns. On targets
        // with fused multiply-add, keep the original contiguous dot loop:
        // interleaving its terms can change which operations are fused.
        if constexpr (R >= 32 && C >= 16) {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(_M_ARM64)
            constexpr bool interleave = false;
#else
            constexpr bool interleave = true;
#endif
            constexpr std::size_t width = interleave ? 8 : 4;
            for (; j + width <= C; j += width) {
                std::array<T, width> d{};
                if constexpr (!interleave) {
                    for (std::size_t c = 0; c < width; ++c)
                        for (std::size_t i = k; i < R; ++i)
                            d[c] += v[i] * r(i, j + c);
                } else {
                    for (std::size_t i = k; i < R; ++i)
                        for (std::size_t c = 0; c < width; ++c)
                            d[c] += v[i] * r(i, j + c);
                }
                for (std::size_t i = k; i < R; ++i)
                    for (std::size_t c = 0; c < width; ++c)
                        r(i, j + c) -= T(2) * v[i] * d[c];
            }
        }
        for (; j < C; ++j) {
            T d{};
            for (std::size_t i = k; i < R; ++i)
                d += v[i] * r(i, j);
            for (std::size_t i = k; i < R; ++i)
                r(i, j) -= T(2) * v[i] * d;
        }
        apply(k, v);
        for (std::size_t i = k + 1; i < R; ++i)
            r(i, k) = T(0);
    }
}
} // namespace detail

// Householder QR. Full Q is appropriate for small fixed matrices; no heap workspace.
template <floating T, std::size_t R, std::size_t C>
    requires(R >= C)
[[nodiscard]] inline std::optional<qr_factorization<T, R, C>>
factor_qr(const mat<T, R, C> &a) noexcept {
    // For tall matrices the full Q dominates both stack space and copy cost.
    // Short columns still benefit from the compiler's local-matrix optimizations.
    constexpr bool long_columns = (std::same_as<T, float> || std::same_as<T, double>) &&
                                  R >= 1024 / sizeof(T);
    const auto reduce = [&](qr_factorization<T, R, C> &result) noexcept {
        result.r = a;
        detail::householder_reduce(result.r, [&](std::size_t k, const vec<T, R> &v) {
            if (k == 0) {
                // The first reflector acts on identity: Q = I - 2 v v^T.
                // Avoid a matrix-vector product whose nonzero terms are known.
                for (std::size_t j = 0; j < R; ++j)
                    for (std::size_t i = 0; i < R; ++i)
                        result.q(i, j) -= T(2) * v[i] * v[j];
                return;
            }
            if constexpr (R <= 4) {
                for (std::size_t i = 0; i < R; ++i) {
                    T d{};
                    for (std::size_t j = k; j < R; ++j)
                        d += result.q(i, j) * v[j];
                    for (std::size_t j = k; j < R; ++j)
                        result.q(i, j) -= T(2) * d * v[j];
                }
            } else {
                // Traverse column-major Q contiguously. Each row retains the same
                // accumulation order, while independent rows can be vectorized.
                vec<T, R> d;
                std::size_t column = k;
                if constexpr (long_columns) {
                    // Load and store each accumulator once per column group.
                    // Keep the reflector products in their original order.
#if defined(__x86_64__) || defined(_M_X64)
                    constexpr std::size_t width = 2;
#else
                    constexpr std::size_t width = 4;
#endif
                    for (; R - column >= width; column += width)
                        for (std::size_t i = 0; i < R; ++i) {
                            T sum = d[i];
                            for (std::size_t j = 0; j < width; ++j)
                                sum += result.q(i, column + j) * v[column + j];
                            d[i] = sum;
                        }
                }
                for (std::size_t j = column; j < R; ++j)
                    for (std::size_t i = 0; i < R; ++i)
                        d[i] += result.q(i, j) * v[j];
                for (std::size_t j = k; j < R; ++j)
                    for (std::size_t i = 0; i < R; ++i)
                        result.q(i, j) -= T(2) * d[i] * v[j];
            }
        });
        return is_finite(result.q) && is_finite(result.r);
    };
    // Construct large results in the return slot, including tall, narrow inputs.
    if constexpr (long_columns || (R >= 32 && C * 2 >= R)) {
        std::optional<qr_factorization<T, R, C>> storage;
        if (is_finite(a) && !reduce(storage.emplace()))
            storage.reset();
        return storage;
    } else {
        if (!is_finite(a))
            return std::nullopt;
        qr_factorization<T, R, C> result;
        if (!reduce(result))
            return std::nullopt;
        return result;
    }
}
template <floating T, std::size_t R, std::size_t C>
    requires(R >= C)
[[nodiscard]] inline std::optional<vec<T, C>>
least_squares(const mat<T, R, C> &a, const vec<T, R> &b, T tolerance = epsilon<T>) noexcept {
    if (!is_finite(a) || !is_finite(b) || !is_finite(tolerance) || tolerance < T(0))
        return std::nullopt;
    auto r = a;
    auto rhs = b;
    detail::householder_reduce(r, [&](std::size_t k, const vec<T, R> &v) {
        T d{};
        for (std::size_t i = k; i < R; ++i)
            d += v[i] * rhs[i];
        if (!is_finite(d)) {
            // A projection can overflow even when the reflected RHS is finite.
            T rhs_scale{};
            for (std::size_t i = k; i < R; ++i)
                rhs_scale = std::max(rhs_scale, std::abs(rhs[i]));
            d = T(0);
            for (std::size_t i = k; i < R; ++i)
                d += v[i] * (rhs[i] / rhs_scale);
            for (std::size_t i = k; i < R; ++i)
                rhs[i] = (rhs[i] / rhs_scale - T(2) * v[i] * d) * rhs_scale;
        } else {
            for (std::size_t i = k; i < R; ++i) {
                const T value = rhs[i] - T(2) * v[i] * d;
                rhs[i] = is_finite(value) ? value : (rhs[i] / T(2) - v[i] * d) * T(2);
            }
        }
    });
    if (!is_finite(r))
        return std::nullopt;
    vec<T, C> x;
    const T scale = detail::matrix_abs_max(a);
    if (scale == T(0))
        return std::nullopt;
    for (std::size_t i = C; i-- > 0;) {
        if (std::abs(r(i, i)) / scale <= tolerance)
            return std::nullopt;
        x[i] = rhs[i];
        for (std::size_t j = i + 1; j < C; ++j)
            x[i] -= r(i, j) * x[j];
        x[i] /= r(i, i);
    }
    if (!is_finite(x))
        return std::nullopt;
    return x;
}
template <floating T, std::size_t N> struct symmetric_eigen_result {
    vec<T, N> values{}; // Ascending eigenvalues; corresponding eigenvectors in columns.
    mat<T, N, N> vectors = mat<T, N, N>::identity();
    std::size_t sweeps{};
    bool converged = false;
};
namespace detail {
template <floating T, std::size_t N>
[[nodiscard]] inline std::array<std::size_t, N>
eigenpair_order(symmetric_eigen_result<T, N> &result) noexcept {
    std::array<std::size_t, N> rows;
    for (std::size_t i = 0; i < N; ++i)
        rows[i] = i;
    for (std::size_t i = 0; i < N; ++i) {
        auto value = result.values[i];
        auto row = rows[i];
        for (std::size_t j = i + 1; j < N; ++j) {
            if (result.values[j] < value) {
                std::swap(value, result.values[j]);
                std::swap(row, rows[j]);
            }
        }
        result.values[i] = value;
        rows[i] = row;
    }
    return rows;
}
// Without rotations, column j contains one unit entry. Carry its row through
// exactly the original exchanges, including the ordering of repeated values.
template <floating T, std::size_t N>
inline void sort_unrotated_eigenpairs(symmetric_eigen_result<T, N> &result) noexcept {
    // A strictly descending spectrum has a unique permutation. Mirror the
    // identity columns directly without exchanging the intervening pairs.
    bool descending = true;
    for (std::size_t i = 1; i < N; ++i) {
        if (!(result.values[i] < result.values[i - 1])) {
            descending = false;
            break;
        }
    }
    if (descending) {
        for (std::size_t i = 0; i < N / 2; ++i) {
            const auto j = N - 1 - i;
            std::swap(result.values[i], result.values[j]);
            result.vectors(i, i) = result.vectors(j, j) = T(0);
            result.vectors(i, j) = result.vectors(j, i) = T(1);
        }
        return;
    }
    const auto rows = eigenpair_order(result);
    for (std::size_t i = 0; i < N; ++i) {
        result.vectors(i, i) = T(0);
        result.vectors(rows[i], i) = T(1);
    }
}
// In column-major storage exactly N off-diagonal entries separate consecutive
// diagonal entries. Count complete zero gaps so normalization can reuse the scan.
template <floating T, std::size_t N>
[[nodiscard]] inline std::size_t zero_diagonal_gaps(const mat<T, N, N> &input) noexcept {
    if (input(0, 1) != T(0) || input(1, 0) != T(0))
        return 0;
    for (std::size_t j = 0; j + 1 < N; ++j) {
        const T *gap = input.data() + j * (N + 1) + 1;
        unsigned nonzero = 0;
        for (std::size_t k = 0; k < N; ++k)
            nonzero |= static_cast<unsigned>(gap[k] != T(0));
        if (nonzero != 0)
            return j;
    }
    return N - 1;
}

template <floating T, std::size_t N>
[[nodiscard]] inline bool finish_unrotated_eigenpairs(symmetric_eigen_result<T, N> &result) noexcept {
    if (!is_finite(result.values))
        return false;
    if (!std::is_sorted(result.values.elements.begin(), result.values.elements.end()))
        sort_unrotated_eigenpairs(result);
    return true;
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<symmetric_eigen_result<T, N>>
symmetric_eigen(const mat<T, N, N> &input, T tolerance = epsilon<T>,
                std::size_t max_sweeps = 32) noexcept {
    std::optional<symmetric_eigen_result<T, N>> storage;
    if (!is_finite(input) || !is_finite(tolerance) || tolerance < T(0))
        return storage;
    // For tiny fixed matrices the direct loops unroll more efficiently.
    constexpr bool use_permutation = N > 4;
    std::size_t gaps = 0;
    if constexpr (use_permutation)
        gaps = detail::zero_diagonal_gaps(input);
    T scale{};
    if (use_permutation && gaps == N - 1) {
        for (std::size_t i = 0; i < N; ++i)
            scale = std::max(scale, std::abs(input(i, i)));
    } else {
        scale = detail::matrix_abs_max(input);
    }
    if (scale == T(0)) {
        storage.emplace().converged = true;
        return storage;
    }
    if constexpr (use_permutation) {
        if (gaps == N - 1) {
            auto &result = storage.emplace();
            result.converged = true;
            // Retain the rounding of the scaled Jacobi solver.
            for (std::size_t i = 0; i < N; ++i)
                result.values[i] = (input(i, i) / scale) * scale;
            if (!detail::finish_unrotated_eigenpairs(result))
                storage.reset();
            return storage;
        }
    }
    auto a = !use_permutation ? input / scale : input;
    if constexpr (use_permutation) {
        if (gaps == 0) {
            a /= scale;
        } else {
            // Division by a finite positive scale preserves both signs of zero.
            for (std::size_t i = 0; i < gaps; ++i)
                a(i, i) /= scale;
            for (std::size_t k = gaps * (N + 1); k < a.elements.size(); ++k)
                a.elements[k] /= scale;
        }
    }
    // Symmetry validation and symmetrization in one pass: element (i,j) of
    // (a + transpose(a))/2 is (a(i,j) + a(j,i))/2, and checking the upper
    // triangle against its mirror is exactly the almost_equal(a, transpose(a))
    // test the general form would perform. This removes two full-matrix
    // temporaries and passes.
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1; j < N; ++j) {
            if (!detail::almost_equal_value(a(i, j), a(j, i), tolerance, tolerance))
                return storage;
            a(i, j) = (a(i, j) + a(j, i)) / T(2);
        }
    auto &result = storage.emplace();
    for (std::size_t sweep = 0; sweep <= max_sweeps; ++sweep) {
        bool needs_rotation = false;
        for (std::size_t j = 1; j < N && !needs_rotation; ++j)
            for (std::size_t i = 0; i < j; ++i)
                if (std::abs(a(i, j)) > tolerance) {
                    needs_rotation = true;
                    break;
                }
        if (!needs_rotation) {
            result.converged = true;
            break;
        }
        if (sweep == max_sweeps)
            break;
        for (std::size_t p = 0; p < N; ++p)
            for (std::size_t q = p + 1; q < N; ++q) {
                const T apq = a(p, q);
                if (std::abs(apq) <= tolerance)
                    continue;
                // Rotation angle from the Jacobi tangent formula: one hypot and
                // one square root replace atan2 + cos + sin. hypot keeps the
                // tangent finite for very large off-diagonal ratios.
                const T theta = (a(q, q) - a(p, p)) / (T(2) * apq);
                const T squared = theta * theta;
                const T hypotenuse = is_finite(squared)
                                         ? std::sqrt(T(1) + squared)
                                         : std::hypot(theta, T(1));
                const T t = std::copysign(T(1), theta) / (std::abs(theta) + hypotenuse);
                const T c = T(1) / std::sqrt(T(1) + t * t), s = t * c;
                const T app = a(p, p), aqq = a(q, q);
                // Only the upper triangle is read by subsequent Jacobi rotations.
                // The pair of entries has a different orientation in each range.
                const auto rotate_pair = [c, s](T &left, T &right) {
                    const T x = left, y = right;
                    left = c * x - s * y;
                    right = s * x + c * y;
                };
                for (std::size_t k = 0; k < p; ++k)
                    rotate_pair(a(k, p), a(k, q));
                for (std::size_t k = p + 1; k < q; ++k)
                    rotate_pair(a(p, k), a(k, q));
                for (std::size_t k = q + 1; k < N; ++k)
                    rotate_pair(a(p, k), a(q, k));
                a(p, p) = c * c * app - T(2) * s * c * apq + s * s * aqq;
                a(q, q) = s * s * app + T(2) * s * c * apq + c * c * aqq;
                a(p, q) = T(0);
                for (std::size_t k = 0; k < N; ++k)
                    rotate_pair(result.vectors(k, p), result.vectors(k, q));
            }
        ++result.sweeps;
    }
    for (std::size_t i = 0; i < N; ++i)
        result.values[i] = a(i, i) * scale;
    if constexpr (use_permutation) {
        if (result.sweeps == 0) {
            if (!detail::finish_unrotated_eigenpairs(result))
                storage.reset();
            return storage;
        }
        // Sort indices with the same exchanges as the small solver, then
        // follow each cycle once. This bounds column traffic by O(N^2)
        // without changing the tie order for repeated eigenvalues.
        auto order = detail::eigenpair_order(result);
        for (std::size_t i = 0; i < N; ++i) {
            std::size_t j = i;
            while (order[j] != i) {
                const auto next = order[j];
                for (std::size_t k = 0; k < N; ++k)
                    std::swap(result.vectors(k, j), result.vectors(k, next));
                order[j] = j;
                j = next;
            }
            order[j] = j;
        }
    } else {
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = i + 1; j < N; ++j)
                if (result.values[j] < result.values[i]) {
                    std::swap(result.values[i], result.values[j]);
                    for (std::size_t k = 0; k < N; ++k)
                        std::swap(result.vectors(k, i), result.vectors(k, j));
                }
    }
    if (!is_finite(result.values))
        storage.reset();
    return storage;
}

} // namespace chm
