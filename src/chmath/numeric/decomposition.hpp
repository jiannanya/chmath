#pragma once

#include <chmath/matrix/matrix.hpp>
#include <cstdint>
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
template <floating T>
[[nodiscard]] inline T reflector_scale(const T *column, std::size_t count) noexcept {
    constexpr std::size_t width = 8;
    std::array<T, width> maxima{};
    std::size_t i = 0;
    for (; count - i >= width; i += width)
        for (std::size_t j = 0; j < width; ++j)
            maxima[j] = std::max(maxima[j], std::abs(column[i + j]));
    T scale = *std::max_element(maxima.begin(), maxima.end());
    for (; i < count; ++i)
        scale = std::max(scale, std::abs(column[i]));
    return scale;
}

template <floating T, std::size_t R>
[[nodiscard]] inline std::optional<vec<T, 1>>
least_squares_column(const mat<T, R, 1> &a, const vec<T, R> &b, T tolerance) noexcept {
    const T scale = reflector_scale(a.data(), R);
    if (scale == T(0))
        return std::nullopt;
    const T first = a(0, 0) / scale;
    T squared{};
    for (std::size_t i = 0; i < R; ++i) {
        const T x = a(i, 0) / scale;
        squared += x * x;
    }
    const T norm = std::sqrt(squared);
    const T diagonal = -std::copysign(norm, first) * scale;
    if (!is_finite(diagonal) || std::abs(diagonal) / scale <= tolerance)
        return std::nullopt;
    const T reciprocal = T(1) / std::sqrt(T(2) * norm * (norm + std::abs(first)));
    const T top = (first + std::copysign(norm, first)) * reciprocal;
    // The last reflection only needs the leading transformed RHS value.
    // Recreate the normalized column in complete blocks to keep the original
    // dot-product order without a scratch vector the height of the matrix.
    const auto project = [&](auto value) {
        constexpr std::size_t group = 64;
        static_assert(R % group == 0);
        T d{};
        for (std::size_t i = 0; i < R; i += group) {
            std::array<T, group> part;
            for (std::size_t j = 0; j < group; ++j)
                part[j] = a(i + j, 0) / scale;
            if (i == 0)
                part[0] += std::copysign(norm, first);
            for (std::size_t j = 0; j < group; ++j) {
                const T v = part[j] * reciprocal;
                d += v * value(i + j);
            }
        }
        return d;
    };
    T d = project([&](std::size_t i) { return b[i]; });
    T rhs;
    if (!is_finite(d)) {
        const T rhs_scale = reflector_scale(b.data(), R);
        d = project([&](std::size_t i) { return b[i] / rhs_scale; });
        rhs = (b[0] / rhs_scale - T(2) * top * d) * rhs_scale;
    } else {
        const T value = b[0] - T(2) * top * d;
        rhs = is_finite(value) ? value : (b[0] / T(2) - top * d) * T(2);
    }
    const T x = rhs / diagonal;
    if (!is_finite(x))
        return std::nullopt;
    return vec<T, 1>{x};
}

// Apply each reflector to R and let the caller accumulate Q or transform a RHS.
// The latter avoids the R-by-R workspace and O(R*R*C) work of forming full Q.
template <bool Pack = false, floating T, std::size_t R, std::size_t C, class Apply>
inline void householder_reduce(mat<T, R, C> &r, Apply apply) noexcept {
    for (std::size_t k = 0; k < C; ++k) {
        // A least-squares solve needs only the upper triangle after each
        // reflection. Store the reflector in its own column until apply().
        std::conditional_t<Pack, T *, vec<T, R>> v;
        if constexpr (Pack)
            v = r.data() + k * R;
        T diagonal{};
        T scale{};
        if constexpr (Pack) {
            scale = reflector_scale(v + k, R - k);
            if (scale == T(0) || !is_finite(scale)) {
                // Record rank loss for the backward solve.
                r(k, k) = T(0);
                return;
            }
        } else {
            for (std::size_t i = k; i < R; ++i)
                scale = std::max(scale, std::abs(r(i, k)));
            if (scale == T(0))
                continue;
        }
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
            diagonal = -std::copysign(norm, v[k]) * scale;
            if constexpr (!Pack)
                r(k, k) = diagonal;
            v[k] += std::copysign(norm, v[k]);
            for (std::size_t i = k; i < R; ++i)
                v[i] *= reciprocal;
        }
        // The pivot column maps directly to +/- its norm. Only full QR
        // needs the entries below that diagonal explicitly zeroed.
        std::size_t j = R > 4 ? k + 1 : k;
        // Share the reflector across independent columns. On targets
        // with fused multiply-add, keep the original contiguous dot loop:
        // interleaving its terms can change which operations are fused.
        if constexpr (R >= 32 && (C >= 16 || (Pack && C > 8))) {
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
        if constexpr (Pack)
            r(k, k) = diagonal;
        else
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
    // Reuse the working matrix for tall, narrow systems. Wider systems
    // benefit from keeping a separate reflector for the grouped updates.
    constexpr bool packed = R >= 128 && C < 16 &&
                            (std::same_as<T, float> || std::same_as<T, double>);
    if constexpr (packed && C == 1 && R % 64 == 0)
        return detail::least_squares_column(a, b, tolerance);
    auto r = a;
    // Once the first reflector has been applied to all columns, overwrite
    // it with the RHS. Save the first entry separately for the restored pivot.
    T first{};
    std::conditional_t<packed, T *, vec<T, R>> rhs;
    if constexpr (packed)
        rhs = r.data();
    else
        rhs = b;
    detail::householder_reduce<packed>(r, [&](std::size_t k, const auto &v) {
        const auto &source = [&]() -> decltype(auto) {
            if constexpr (packed)
                return k == 0 ? b.data() : rhs;
            else
                return (rhs);
        }();
        const std::size_t end = packed && k + 1 == C ? k + 1 : R;
        T d{};
        for (std::size_t i = k; i < R; ++i)
            d += v[i] * source[i];
        if (!is_finite(d)) {
            // A projection can overflow even when the reflected RHS is finite.
            T rhs_scale{};
            for (std::size_t i = k; i < R; ++i)
                rhs_scale = std::max(rhs_scale, std::abs(source[i]));
            d = T(0);
            for (std::size_t i = k; i < R; ++i)
                d += v[i] * (source[i] / rhs_scale);
            for (std::size_t i = k; i < end; ++i)
                rhs[i] = (source[i] / rhs_scale - T(2) * v[i] * d) * rhs_scale;
        } else {
            for (std::size_t i = k; i < end; ++i) {
                const T value = source[i] - T(2) * v[i] * d;
                rhs[i] = is_finite(value) ? value : (source[i] / T(2) - v[i] * d) * T(2);
            }
        }
        if constexpr (packed)
            if (k == 0)
                first = rhs[0];
    });
    if constexpr (!packed) {
        if (!is_finite(r))
            return std::nullopt;
    }
    vec<T, C> x;
    const T scale = detail::matrix_abs_max(a);
    if (scale == T(0))
        return std::nullopt;
    for (std::size_t i = C; i-- > 0;) {
        if (std::abs(r(i, i)) / scale <= tolerance)
            return std::nullopt;
        // A nonfinite off-diagonal entry propagates to x. An infinite
        // diagonal could instead produce zero, so reject it explicitly.
        if constexpr (packed) {
            if (!is_finite(r(i, i)))
                return std::nullopt;
        }
        x[i] = packed && i == 0 ? first : rhs[i];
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
// Keep the permutation small when separating the large Jacobi workspace.
template <std::size_t N>
using eigen_index = std::conditional_t<(N >= 64 && N <= std::numeric_limits<std::uint16_t>::max()),
                                       std::uint16_t, std::size_t>;

template <floating T, std::size_t N>
[[nodiscard]] inline std::array<eigen_index<N>, N>
eigenpair_order(symmetric_eigen_result<T, N> &result) noexcept {
    std::array<eigen_index<N>, N> rows;
    for (std::size_t i = 0; i < N; ++i)
        rows[i] = static_cast<eigen_index<N>>(i);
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

// Keep the upper triangle in contiguous columns. Only one pivot row is
// needed at a time, so the other half of the square can be omitted.
template <floating T, std::size_t N> struct jacobi_triangle {
    std::array<T, N * (N + 1) / 2> data;

    [[nodiscard]] T &operator()(std::size_t i, std::size_t j) noexcept {
        return data[j * (j + 1) / 2 + i];
    }

    [[nodiscard]] bool initialize(const mat<T, N, N> &input, T scale, T tolerance,
                                  std::size_t gaps) noexcept {
        if (gaps) {
            // The leading block has already been checked for exact zeros.
            std::fill_n(data.data(), gaps * (gaps + 1) / 2, T(0));
            for (std::size_t j = 0; j < gaps; ++j)
                (*this)(j, j) = input(j, j) / scale;
        }
        for (std::size_t j = gaps; j < N; ++j) {
            for (std::size_t i = 0; i <= j; ++i)
                (*this)(i, j) = input(i, j) / scale;
            for (std::size_t i = 0; i < j; ++i) {
                // Identical entries already have the scaled average. A
                // zero of either sign is inactive in a Jacobi sweep.
                if (input(i, j) == input(j, i))
                    continue;
                T &x = (*this)(i, j);
                const T y = input(j, i) / scale;
                if (!almost_equal_value(x, y, tolerance, tolerance))
                    return false;
                x = (x + y) / T(2);
            }
        }
        return true;
    }

    // Start at the far corner so a dense matrix usually needs one probe.
    // Entries below the rotation tolerance can still contribute later.
    [[nodiscard]] std::size_t bandwidth() noexcept {
        std::size_t band = 1;
        for (std::size_t j = N; j-- > band;)
            for (std::size_t i = 0; i + band <= j; ++i)
                if ((*this)(i, j) != T(0)) {
                    band = j + 1 - i;
                    break;
                }
        return band;
    }
};

template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<symmetric_eigen_result<T, N>>
eigen_general(const mat<T, N, N> &input, T tolerance, std::size_t max_sweeps,
              std::size_t gaps) noexcept {
    std::optional<symmetric_eigen_result<T, N>> storage;
    if constexpr (N < 64) {
        if (!is_finite(input) || !is_finite(tolerance) || tolerance < T(0))
            return storage;
    }
    // For tiny fixed matrices the direct loops unroll more efficiently.
    constexpr bool use_permutation = N > 4;
    if constexpr (use_permutation && N < 64)
        gaps = detail::zero_diagonal_gaps(input);
    T scale{};
    if (N < 64 && use_permutation && gaps == N - 1) {
        for (std::size_t i = 0; i < N; ++i)
            scale = std::max(scale, std::abs(input(i, i)));
    } else if (N >= 64 && gaps != 0) {
        // The complete gaps were already checked for zero. Validate the
        // intervening diagonal entries and the unexamined suffix only.
        for (std::size_t i = 0; i < gaps; ++i) {
            if (!is_finite(input(i, i)))
                return storage;
            scale = std::max(scale, std::abs(input(i, i)));
        }
        for (std::size_t i = gaps * (N + 1); i < N * N; ++i) {
            if (!is_finite(input.elements[i]))
                return storage;
            scale = std::max(scale, std::abs(input.elements[i]));
        }
    } else {
        if (N >= 64 && !is_finite(input))
            return storage;
        scale = detail::matrix_abs_max(input);
    }
    if (scale == T(0)) {
        storage.emplace().converged = true;
        return storage;
    }
    if constexpr (use_permutation && N < 64) {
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
    constexpr bool packed = N >= 64 && (std::same_as<T, float> || std::same_as<T, double>);
    using workspace = std::conditional_t<packed, jacobi_triangle<T, N>, mat<T, N, N>>;
    alignas(N >= 64 ? 64 : alignof(workspace)) workspace a;
    alignas(packed ? 64 : alignof(T)) std::array<T, packed ? N : 0> row;
    if constexpr (packed) {
        if (!a.initialize(input, scale, tolerance, gaps))
            return storage;
    } else {
        a = !use_permutation ? input / scale : input;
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
    }
    auto &result = storage.emplace();
    for (std::size_t sweep = 0; sweep <= max_sweeps; ++sweep) {
        bool needs_rotation = false;
        std::size_t first_column = 1;
        if constexpr (packed) {
            for (; first_column < N; ++first_column) {
                unsigned active = 0;
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
                for (std::size_t i = 0; i < first_column; ++i)
                    active |= static_cast<unsigned>(std::abs(a(i, first_column)) > tolerance);
                if (active)
                    break;
            }
            needs_rotation = first_column < N;
        } else {
            for (std::size_t j = 1; j < N && !needs_rotation; ++j)
                for (std::size_t i = 0; i < j; ++i)
                    if (std::abs(a(i, j)) > tolerance) {
                        needs_rotation = true;
                        break;
                    }
        }
        if (!needs_rotation) {
            result.converged = true;
            break;
        }
        if (sweep == max_sweeps)
            break;
        std::size_t band = N, end = N;
        if constexpr (packed) {
            band = a.bandwidth();
            end = 0;
        }
        for (std::size_t p = 0; p < N; ++p) {
            // The band bounds the original support of untouched rows.
            // Keep the largest end visited so far to include all fill-in.
            if constexpr (packed)
                end = std::max(end, std::min(N, p + band));
            std::size_t loaded = 0;
            // An earlier rotation touches only its already processed row and
            // a column >= first_column. Unvisited pairs in the prefix stay small.
            for (std::size_t q = std::max(p + 1, first_column); q < end; ++q) {
                const T apq = packed && loaded ? row[q] : a(p, q);
                if (std::abs(apq) <= tolerance)
                    continue;
                if constexpr (packed) {
                    end = std::max(end, std::min(N, q + band));
                    if (!loaded) {
                        std::copy_n(&a(0, p), p + 1, row.data());
                        loaded = p + 1;
                    }
                    for (; loaded < end; ++loaded)
                        row[loaded] = a(p, loaded);
                }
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
                const auto rotate_pair = [c, s](T &left, T &right) {
                    const T x = left, y = right;
                    left = c * x - s * y;
                    right = s * x + c * y;
                };
                if constexpr (packed) {
                    // Rotate the contiguous prefix together. The entry at p
                    // is temporary. The diagonal is computed separately below.
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
                    for (std::size_t k = 0; k < q; ++k)
                        rotate_pair(row[k], a(k, q));
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
                    for (std::size_t k = q + 1; k < end; ++k)
                        rotate_pair(row[k], a(q, k));
                } else {
                    for (std::size_t k = 0; k < p; ++k)
                        rotate_pair(a(k, p), a(k, q));
                    for (std::size_t k = p + 1; k < q; ++k)
                        rotate_pair(a(p, k), a(k, q));
                    for (std::size_t k = q + 1; k < N; ++k)
                        rotate_pair(a(p, k), a(q, k));
                }
                a(p, p) = c * c * app - T(2) * s * c * apq + s * s * aqq;
                a(q, q) = s * s * app + T(2) * s * c * apq + c * c * aqq;
                if constexpr (packed) {
                    row[q] = T(0);
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
                    for (std::size_t k = 0; k < N; ++k)
                        rotate_pair(result.vectors(k, p), result.vectors(k, q));
                } else {
                    a(p, q) = T(0);
                    for (std::size_t k = 0; k < N; ++k)
                        rotate_pair(result.vectors(k, p), result.vectors(k, q));
                }
            }
            if constexpr (packed) {
                if (loaded) {
                    std::copy_n(row.data(), p, &a(0, p));
                    for (std::size_t k = p + 1; k < end; ++k)
                        a(p, k) = row[k];
                }
            }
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
                order[j] = static_cast<eigen_index<N>>(j);
                j = next;
            }
            order[j] = static_cast<eigen_index<N>>(j);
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

template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<symmetric_eigen_result<T, N>>
diagonal_eigen(const mat<T, N, N> &input) noexcept {
    std::optional<symmetric_eigen_result<T, N>> storage;
    T scale{};
    for (std::size_t i = 0; i < N; ++i) {
        if (!is_finite(input(i, i)))
            return storage;
        scale = std::max(scale, std::abs(input(i, i)));
    }
    auto &result = storage.emplace();
    result.converged = true;
    if (scale != T(0)) {
        // Retain the rounding of the scaled Jacobi solver.
        for (std::size_t i = 0; i < N; ++i)
            result.values[i] = (input(i, i) / scale) * scale;
        if (!finish_unrotated_eigenpairs(result))
            storage.reset();
    }
    return storage;
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<symmetric_eigen_result<T, N>>
symmetric_eigen(const mat<T, N, N> &input, T tolerance = epsilon<T>,
                std::size_t max_sweeps = 32) noexcept {
    if constexpr (N >= 64) {
        if (!is_finite(tolerance) || tolerance < T(0))
            return std::nullopt;
        const auto gaps = detail::zero_diagonal_gaps(input);
        if (gaps == N - 1)
            return detail::diagonal_eigen(input);
        // Keep the N-by-N Jacobi workspace out of the diagonal path.
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
        [[clang::noinline]]
#endif
        return detail::eigen_general(input, tolerance, max_sweeps, gaps);
    } else {
        // Retain the original single call frame for small matrices.
#if defined(__clang__) && __has_cpp_attribute(clang::always_inline)
        [[clang::always_inline]]
#endif
        return detail::eigen_general(input, tolerance, max_sweeps, 0);
    }
}
} // namespace chm
