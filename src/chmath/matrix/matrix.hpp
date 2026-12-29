#pragma once

#include <bit>
#include <cfenv>
#include <chmath/simd/detail/matrix_kernel.hpp>
#include <chmath/vector/vector.hpp>
#include <cstdint>
#include <utility>

namespace chm {

// Column-major memory, column vectors: (A*B)*v applies B first.
template <scalar T, std::size_t R, std::size_t C>
    requires(R > 0 && C > 0)
struct mat {
    std::array<T, R * C> elements{};
    using value_type = T;
    static constexpr std::size_t rows = R, columns = C;
    constexpr mat() noexcept = default;
    explicit constexpr mat(T diagonal) noexcept {
        for (std::size_t i = 0; i < std::min(R, C); ++i)
            (*this)(i, i) = diagonal;
    }
    explicit constexpr mat(const std::array<T, R * C> &column_major) noexcept
        : elements(column_major) {}
    template <scalar U> explicit constexpr mat(const mat<U, R, C> &other) noexcept {
        for (std::size_t i = 0; i < R * C; ++i)
            elements[i] = static_cast<T>(other.elements[i]);
    }
    [[nodiscard]] static constexpr mat identity() noexcept
        requires(R == C)
    {
        return mat(T(1));
    }
    [[nodiscard]] static constexpr mat from_rows(const std::array<vec<T, C>, R> &values) noexcept {
        mat r;
        if constexpr (detail::blocked_transpose<T, R, C>) {
            if (!std::is_constant_evaluated()) {
                detail::transpose_to<R, C>(r.data(), [&](std::size_t i) { return values[i].data(); });
                return r;
            }
        }
        for (std::size_t i = 0; i < R; ++i)
            for (std::size_t j = 0; j < C; ++j)
                r(i, j) = values[i][j];
        return r;
    }
    [[nodiscard]] constexpr T &operator()(std::size_t row, std::size_t col) noexcept {
        assert(row < R && col < C);
        return elements[col * R + row];
    }
    [[nodiscard]] constexpr const T &operator()(std::size_t row, std::size_t col) const noexcept {
        assert(row < R && col < C);
        return elements[col * R + row];
    }
    [[nodiscard]] constexpr T *data() noexcept { return elements.data(); }
    [[nodiscard]] constexpr const T *data() const noexcept { return elements.data(); }
    [[nodiscard]] constexpr vec<T, C> row(std::size_t i) const noexcept {
        vec<T, C> r;
        for (std::size_t j = 0; j < C; ++j)
            r[j] = (*this)(i, j);
        return r;
    }
    [[nodiscard]] constexpr vec<T, R> column(std::size_t j) const noexcept {
        vec<T, R> r;
        for (std::size_t i = 0; i < R; ++i)
            r[i] = (*this)(i, j);
        return r;
    }
    constexpr void set_column(std::size_t j, const vec<T, R> &v) noexcept {
        for (std::size_t i = 0; i < R; ++i)
            (*this)(i, j) = v[i];
    }
    constexpr mat &operator+=(const mat &b) noexcept {
        for (std::size_t i = 0; i < R * C; ++i)
            elements[i] += b.elements[i];
        return *this;
    }
    constexpr mat &operator-=(const mat &b) noexcept {
        for (std::size_t i = 0; i < R * C; ++i)
            elements[i] -= b.elements[i];
        return *this;
    }
    constexpr mat &operator*=(T s) noexcept {
        for (auto &x : elements)
            x *= s;
        return *this;
    }
    constexpr mat &operator/=(T s) noexcept {
        for (auto &x : elements)
            x /= s;
        return *this;
    }
    [[nodiscard]] constexpr bool operator==(const mat &) const noexcept = default;
};

template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator+(mat<T, R, C> a, const mat<T, R, C> &b) noexcept {
    return a += b;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator-(mat<T, R, C> a, const mat<T, R, C> &b) noexcept {
    return a -= b;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator-(mat<T, R, C> a) noexcept {
    for (auto &x : a.elements)
        x = -x;
    return a;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator*(mat<T, R, C> a, T s) noexcept {
    return a *= s;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator*(T s, mat<T, R, C> a) noexcept {
    return a *= s;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator/(mat<T, R, C> a, T s) noexcept {
    return a /= s;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr vec<T, R> operator*(const mat<T, R, C> &a, const vec<T, C> &b) noexcept {
    if constexpr (std::same_as<T, float> && R == 4 && C == 4 && detail::native_mat4_kernel) {
        if (!std::is_constant_evaluated()) {
            vec<T, R> r;
            detail::multiply_mat4_vec4_float(a.data(), b.data(), r.data());
            return r;
        }
    }
    // One local accumulator per row, seeded with the first product so the whole
    // dot product is a single dependency chain assigned once. This avoids the
    // read-modify-write of a zero-initialized result element for every column.
    vec<T, R> r;
    if constexpr (R <= 16) {
        for (std::size_t i = 0; i < R; ++i) {
            T sum = a(i, 0) * b[0];
            for (std::size_t j = 1; j < C; ++j)
                sum += a(i, j) * b[j];
            r[i] = sum;
        }
    } else {
        // Independent rows are contiguous in a column-major matrix. Keep the
        // same summation order per row while exposing vectorizable row updates.
        for (std::size_t i = 0; i < R; ++i)
            r[i] = a(i, 0) * b[0];
        std::size_t j = 1;
#if defined(__x86_64__) || defined(_M_X64)
        // The per-column loop is faster at these short row counts and can
        // stream very tall matrices without keeping four columns in flight.
        if constexpr (std::same_as<T, double> && R >= 32 && R < 512 && C >= 24 &&
                      R != 34 && R != 36 && R != 40) {
            // Reuse each result lane across four column updates. Applying
            // them in column order preserves the rounding of the accumulator.
            for (; C - j >= 4; j += 4) {
                const T b0 = b[j], b1 = b[j + 1], b2 = b[j + 2], b3 = b[j + 3];
                for (std::size_t i = 0; i < R; ++i) {
                    T sum = r[i];
                    sum += a(i, j) * b0;
                    sum += a(i, j + 1) * b1;
                    sum += a(i, j + 2) * b2;
                    sum += a(i, j + 3) * b3;
                    r[i] = sum;
                }
            }
        }
#endif
        for (; j < C; ++j)
            for (std::size_t i = 0; i < R; ++i)
                r[i] += a(i, j) * b[j];
    }
    return r;
}
template <scalar T, std::size_t R, std::size_t K, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> operator*(const mat<T, R, K> &a,
                                               const mat<T, K, C> &b) noexcept {
    mat<T, R, C> r;
    if constexpr (std::same_as<T, float> && R == 4 && K == 4 && C == 4 &&
                  detail::native_mat4_kernel) {
        if (!std::is_constant_evaluated()) {
            detail::multiply_mat4_float(a.data(), b.data(), r.data());
            return r;
        }
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    constexpr bool use_tiles = std::same_as<T, float>;
    constexpr std::size_t tile_rows = R % 32 == 0 && C % 2 == 0 ? 32 : 16;
    constexpr std::size_t tile_columns = tile_rows == 32 ? 2 : 4;
#elif defined(__x86_64__) || defined(_M_X64)
    constexpr bool use_tiles = std::same_as<T, double>;
    constexpr std::size_t tile_rows = 8, tile_columns = 2;
#else
    constexpr bool use_tiles = false;
    constexpr std::size_t tile_rows = 1, tile_columns = 1;
#endif
    // Small products keep the whole dot product in one local accumulator and
    // assign once. Seeding it with the first product (instead of zero) lets the
    // remaining terms contract into a single fused chain, which is both faster
    // and gives the product a fixed evaluation shape independent of how the
    // caller consumes it.
    if constexpr (R <= 4 && K <= 4 && C <= 4) {
        for (std::size_t j = 0; j < C; ++j)
            for (std::size_t i = 0; i < R; ++i) {
                T sum = a(i, 0) * b(0, j);
                for (std::size_t k = 1; k < K; ++k)
                    sum += a(i, k) * b(k, j);
                r(i, j) = sum;
            }
    } else if constexpr (use_tiles && R >= 32 && K >= 32 && R % tile_rows == 0 &&
                         C % tile_columns == 0) {
        // Reuse each source row tile across several output columns. Individual sums
        // still start at zero and consume the inner dimension in its original order.
        for (std::size_t j = 0; j < C; j += tile_columns)
            for (std::size_t base = 0; base < R; base += tile_rows) {
                T sums[tile_columns][tile_rows]{};
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t col = 0; col < tile_columns; ++col) {
                        const T coefficient = b(k, j + col);
                        for (std::size_t i = 0; i < tile_rows; ++i)
                            sums[col][i] += a(base + i, k) * coefficient;
                    }
                for (std::size_t col = 0; col < tile_columns; ++col)
                    for (std::size_t i = 0; i < tile_rows; ++i)
                        r(base + i, j + col) = sums[col][i];
            }
#if defined(__aarch64__) || defined(_M_ARM64)
    } else if constexpr (std::same_as<T, double> && R >= 64 && K >= 64) {
        // Retain a row tile in local accumulators across all source columns.
        // Each entry keeps the generic path's zero-seeded summation order.
        constexpr std::size_t tile = 32;
        for (std::size_t j = 0; j < C; ++j)
            for (std::size_t base = 0; base < R; base += tile) {
                std::array<T, tile> sums{};
                const std::size_t rows = std::min(tile, R - base);
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t i = 0; i < rows; ++i)
                        sums[i] += a(base + i, k) * b(k, j);
                for (std::size_t i = 0; i < rows; ++i)
                    r(base + i, j) = sums[i];
            }
#endif
    } else {
        for (std::size_t j = 0; j < C; ++j)
            for (std::size_t k = 0; k < K; ++k)
                for (std::size_t i = 0; i < R; ++i)
                    r(i, j) += a(i, k) * b(k, j);
    }
    return r;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, C, R> transpose(const mat<T, R, C> &a) noexcept {
    mat<T, C, R> r;
    if constexpr (detail::blocked_transpose<T, C, R>) {
        if (!std::is_constant_evaluated()) {
            detail::transpose_to<C, R>(r.data(), [&](std::size_t j) { return a.data() + j * R; });
            return r;
        }
    }
    for (std::size_t j = 0; j < C; ++j)
        for (std::size_t i = 0; i < R; ++i)
            r(j, i) = a(i, j);
    return r;
}
template <scalar T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr mat<T, R, C> outer_product(const vec<T, R> &a,
                                                   const vec<T, C> &b) noexcept {
    mat<T, R, C> r;
    for (std::size_t j = 0; j < C; ++j)
        for (std::size_t i = 0; i < R; ++i)
            r(i, j) = a[i] * b[j];
    return r;
}
template <scalar T, std::size_t N> [[nodiscard]] constexpr T trace(const mat<T, N, N> &a) noexcept {
    T r{};
    for (std::size_t i = 0; i < N; ++i)
        r += a(i, i);
    return r;
}
template <floating T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr bool is_finite(const mat<T, R, C> &a) noexcept {
    return detail::finite_components(a.elements);
}
template <floating T, std::size_t R, std::size_t C>
[[nodiscard]] constexpr bool almost_equal(const mat<T, R, C> &a, const mat<T, R, C> &b,
                                          T rel = epsilon<T>, T abs = epsilon<T>) noexcept {
    if (!tolerance_valid(rel, abs))
        return false;
    for (std::size_t i = 0; i < R * C; ++i)
        if (!detail::almost_equal_value(a.elements[i], b.elements[i], rel, abs))
            return false;
    return true;
}

// Scaled partial pivoting; scale-independent singularity policy, fixed stack storage.
namespace detail {
template <floating T> [[nodiscard]] constexpr T matrix_magnitude(T value) noexcept {
    if (std::is_constant_evaluated())
        return value < T(0) ? -value : value;
    return std::abs(value);
}
template <floating T, std::size_t N>
[[nodiscard]] inline T scaled_diagonal_product(const mat<T, N, N> &factors, int parity,
                                               T scale = T(1)) noexcept {
    T mantissa = static_cast<T>(parity);
    long long exponent = 0;
    int scale_exponent{};
    const T scale_fraction = std::frexp(scale, &scale_exponent);
    for (std::size_t i = 0; i < N; ++i) {
        int e{}, adjustment{};
        const T fraction = std::frexp(factors(i, i), &e);
        mantissa = std::frexp(mantissa * fraction * scale_fraction, &adjustment);
        exponent += static_cast<long long>(e) + scale_exponent + adjustment;
    }
    if (exponent > std::numeric_limits<T>::max_exponent + 1LL)
        return std::copysign(std::numeric_limits<T>::infinity(), mantissa);
    if (exponent < std::numeric_limits<T>::min_exponent - std::numeric_limits<T>::digits - 1LL)
        return std::copysign(T(0), mantissa);
    return std::ldexp(mantissa, static_cast<int>(exponent));
}
template <floating T, std::size_t N>
[[nodiscard]] constexpr T diagonal_product(const mat<T, N, N> &factors, int parity) noexcept {
    T r = static_cast<T>(parity);
    for (std::size_t i = 0; i < N; ++i) {
        r *= factors(i, i);
        if (!is_finite(r) || std::abs(r) < std::numeric_limits<T>::min())
            return scaled_diagonal_product(factors, parity);
    }
    return r;
}

template <floating T, std::size_t N>
inline constexpr bool check_diagonal = N >= 32 && std::numeric_limits<T>::is_iec559 &&
                                       (std::same_as<T, float> || std::same_as<T, double>) &&
                                       (sizeof(T) == 4 || sizeof(T) == 8);

// Keep the existing reciprocal rule, including the zero sentinel for N >= 32.
template <std::size_t N, floating T>
[[nodiscard]] constexpr bool usable_lu_reciprocal(T inv) noexcept {
    return is_finite(inv) && (N < 32 || inv != T(0));
}

// Row order is also the fallback when a column update overflowed before a
// later cancellation. Fetch the original RHS again in that case.
template <bool VectorRhs = false, floating T, std::size_t N, class Rhs>
#if defined(__clang__) && __has_cpp_attribute(clang::minsize) && __has_cpp_attribute(clang::noinline)
[[clang::minsize, clang::noinline]]
#endif
constexpr void solve_row_order(const mat<T, N, N> &factors, T *x, Rhs rhs) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        T value = rhs(i);
        for (std::size_t j = 0; j < i; ++j)
            value -= factors(i, j) * x[j];
        x[i] = value;
    }
    for (std::size_t i = N; i-- > 0;) {
        T value = x[i];
        for (std::size_t j = i + 1; j < N; ++j)
            value -= factors(i, j) * x[j];
        const T pivot = factors(i, i);
        if (!VectorRhs && !std::is_constant_evaluated()) {
            const T inv = T(1) / pivot;
            if (usable_lu_reciprocal<N>(inv)) {
                x[i] = value * inv;
                continue;
            }
        }
        x[i] = value / pivot;
    }
}

// Solve consecutive pivots, then apply them in order in a single pass
// over the remaining rows. A vector uses direct division. Multiple RHS
// columns share each reciprocal without an N-element diagonal buffer.
template <bool Back, std::size_t Count, std::size_t Width, bool VectorRhs, floating T,
          std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::always_inline)
[[clang::always_inline]]
#endif
inline void solve_panel(const mat<T, N, N> &factors, T *block, std::size_t pos) noexcept {
    std::array<std::array<T, Width>, Count> pivots;
    const auto index = [pos](std::size_t h) { return Back ? pos - 1 - h : pos + h; };
    for (std::size_t h = 0; h < Count; ++h) {
        const std::size_t j = index(h);
        const T inv = Back && !VectorRhs ? T(1) / factors(j, j) : T(0);
        for (std::size_t k = 0; k < Width; ++k) {
            T v = block[k * N + j];
            for (std::size_t l = 0; l < h; ++l)
                v -= factors(j, index(l)) * pivots[l][k];
            if constexpr (Back && VectorRhs)
                v /= factors(j, j);
            else if constexpr (Back)
                v = usable_lu_reciprocal<N>(inv) ? v * inv : v / factors(j, j);
            pivots[h][k] = v;
            block[k * N + j] = v;
        }
    }
    const std::size_t first = Back ? 0 : pos + Count;
    const std::size_t last = Back ? pos - Count : N;
    for (std::size_t i = first; i < last; ++i) {
        std::array<T, Count> coefficients;
        for (std::size_t h = 0; h < Count; ++h)
            coefficients[h] = factors(i, index(h));
        for (std::size_t k = 0; k < Width; ++k) {
            T v = block[k * N + i];
            for (std::size_t h = 0; h < Count; ++h)
                v -= coefficients[h] * pivots[h][k];
            block[k * N + i] = v;
        }
    }
}

template <bool Back, std::size_t Width, bool VectorRhs = false, floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::always_inline)
[[clang::always_inline]]
#endif
inline void substitute(const mat<T, N, N> &factors, T *block, std::size_t boundary) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    constexpr std::size_t matrix_step = sizeof(T) > 8 ? 3 : (Width < 3 ? 4 : 2);
    constexpr std::size_t step = VectorRhs ? 5 : matrix_step;
#else
    constexpr std::size_t step = Width == 1 ? 5 : (N < 64 ? 2 : 3);
#endif
    if constexpr (Back) {
        for (; boundary >= step; boundary -= step)
            solve_panel<true, step, Width, VectorRhs>(factors, block, boundary);
        for (; boundary > 0; --boundary)
            solve_panel<true, 1, Width, VectorRhs>(factors, block, boundary);
    } else {
        // Peel the odd row first so every two-pivot update has even length.
        if constexpr (step == 2) {
            if ((N - boundary) % 2) {
                solve_panel<false, 1, Width, VectorRhs>(factors, block, boundary);
                ++boundary;
            }
        }
        for (; boundary + step <= N; boundary += step)
            solve_panel<false, step, Width, VectorRhs>(factors, block, boundary);
        if constexpr (step != 2)
            for (; boundary < N; ++boundary)
                solve_panel<false, 1, Width, VectorRhs>(factors, block, boundary);
    }
}

// With positive-zero right-hand sides each numerator stays +0. Only
// division by a negative diagonal changes its sign. Keep invalid factors
// and negative zeros on the substitution path.
template <floating T>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline bool zero_columns(const T *factors, const T *rhs, T *x,
                                       std::size_t rows, std::size_t cols) noexcept {
    using bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    bits value = 0;
    for (std::size_t i = 0; i < rows * cols; ++i)
        value |= std::bit_cast<bits>(rhs[i]);
    if (value)
        return false;
#if defined(FE_DOWNWARD)
    // Exact cancellation can produce -0 when rounding toward minus infinity.
    if (std::fegetround() == FE_DOWNWARD)
        return false;
#endif
    for (std::size_t i = 0; i < rows; ++i) {
        const T pivot = factors[i * rows + i];
        unsigned valid = 1;
#if defined(__clang__) && (defined(__aarch64__) || defined(_M_ARM64))
#pragma clang loop unroll_count(8)
#endif
        for (std::size_t j = 0; j <= i; ++j)
            valid &= static_cast<unsigned>(std::isfinite(factors[i * rows + j]));
        if (!valid || pivot == T(0))
            return false;
        x[i] = std::copysign(T(0), pivot);
    }
    for (std::size_t j = 1; j < cols; ++j)
        std::copy_n(x, rows, x + j * rows);
    return true;
}

// A null right-hand side denotes the identity. Inverse and solve can share
// substitution without constructing or copying a second square matrix.
// An upper triangular solve uses the identity permutation without storing it.
template <bool Upper = false, floating T, std::size_t N, std::size_t M>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
constexpr void solve_columns(const mat<T, N, N> &factors,
                             const std::array<std::size_t, Upper ? 0 : N> &permutation,
                             mat<T, N, M> &x, const mat<T, N, M> *rhs = nullptr) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    constexpr bool check_zero_rhs = true;
#else
    // A single column already has a cheap contiguous substitution loop.
    constexpr bool check_zero_rhs = M > 1;
#endif
    if constexpr (check_zero_rhs && check_diagonal<T, N>) {
        if (!std::is_constant_evaluated() && rhs && (*rhs)(0, 0) == T(0) &&
            (*rhs)(N - 1, M - 1) == T(0) &&
            zero_columns(factors.data(), rhs->data(), x.data(), N, M))
            return;
    }
    const auto b = [&](std::size_t i, std::size_t col) {
        if constexpr (Upper)
            return rhs ? (*rhs)(i, col) : T(i == col);
        else
            return rhs ? (*rhs)(permutation[i], col) : T(permutation[i] == col);
    };

    // Process up to four columns together to reuse the triangular entries.
    // A fixed-width tail keeps the inner loops free of bounds checks.
    auto group = [&]<std::size_t width>(std::size_t col) constexpr noexcept {
        T *block = x.data() + col * N;
        if (!std::is_constant_evaluated()) {
            for (std::size_t k = 0; k < width; ++k)
                for (std::size_t i = 0; i < N; ++i)
                    block[k * N + i] = b(i, col + k);

            // With a verified upper triangle, L is the identity.
            std::size_t first = 0;
            if constexpr (!Upper && N >= 32) {
                bool leading_zeros = false;
                for (std::size_t k = 0; k < width; ++k)
                    leading_zeros |= block[k * N] == T(0);
                if (!rhs) {
                    // Find the first nonzero in the permuted identity block.
                    while (first < N &&
                           (permutation[first] < col || permutation[first] >= col + width))
                        ++first;
                } else if (leading_zeros) {
                    // Skip leading zeros per column to preserve signed zeros.
                    for (std::size_t k = 0; k < width; ++k) {
                        T *xi = block + k * N;
                        std::size_t start = 0;
                        while (start < N && xi[start] == T(0))
                            ++start;
                        substitute<false, 1>(factors, xi, start);
                    }
                    first = N;
                }
            }
            // The inverse of an upper triangular matrix is upper triangular.
            std::size_t end = N;
            if constexpr (Upper)
                if (!rhs)
                    end = col + width;
            if constexpr (!Upper)
                substitute<false, width>(factors, block, first);
            substitute<true, width>(factors, block, end);
            unsigned finite = 1;
            for (std::size_t i = 0; i < width * N; ++i)
                finite &= static_cast<unsigned>(std::isfinite(block[i]));
            if (finite)
                return;
        }
        // A failed neighbor must not change a finite column's rounding.
        for (std::size_t k = 0; k < width; ++k) {
            T *xi = block + k * N;
            if constexpr (width > 1) {
                if (!std::is_constant_evaluated() &&
                    std::all_of(xi, xi + N, [](T v) { return is_finite(v); }))
                    continue;
            }
            solve_row_order(factors, xi, [&](std::size_t i) { return b(i, col + k); });
        }
    };
    constexpr std::size_t width = 4;
    for (std::size_t col = 0; col < M - M % width; col += width)
        group.template operator()<width>(col);
    if constexpr (M % width != 0)
        group.template operator()<M % width>(M - M % width);
}
} // namespace detail
template <floating T, std::size_t N> struct lu_factorization {
    mat<T, N, N> factors{};
    std::array<std::size_t, N> permutation{};
    int parity = 1;

    [[nodiscard]] constexpr vec<T, N> solve(const vec<T, N> &b) const noexcept {
        vec<T, N> x;
        if constexpr (N >= 16) {
            // Column updates expose contiguous independent rows. Backward
            // substitution changes rounding; constexpr retains the row path.
            if (!std::is_constant_evaluated()) {
                for (std::size_t i = 0; i < N; ++i)
                    x[i] = b[permutation[i]];
                detail::substitute<false, 1, true>(factors, x.data(), 0);
                detail::substitute<true, 1, true>(factors, x.data(), N);
                if (is_finite(x))
                    return x;
                // A different substitution order can overflow before a later
                // cancellation. Retry the original row order in that case.
                detail::solve_row_order<true>(factors, x.data(),
                                              [&](std::size_t i) { return b[permutation[i]]; });
                return x;
            }
        }
        for (std::size_t i = 0; i < N; ++i) {
            x[i] = b[permutation[i]];
            for (std::size_t j = 0; j < i; ++j)
                x[i] -= factors(i, j) * x[j];
        }
        for (std::size_t i = N; i-- > 0;) {
            for (std::size_t j = i + 1; j < N; ++j)
                x[i] -= factors(i, j) * x[j];
            x[i] /= factors(i, i);
        }
        return x;
    }
    // Multiple right-hand sides reuse the diagonal reciprocals. A reciprocal
    // that cannot be represented falls back to division (including 0/tiny).
    template <std::size_t M>
    [[nodiscard]] constexpr mat<T, N, M> solve(const mat<T, N, M> &b) const noexcept {
        mat<T, N, M> x;
        if constexpr (N >= 16) {
            detail::solve_columns(factors, permutation, x, &b);
            return x;
        }
        // Small solves can keep all reciprocals and unroll the row loops.
        std::array<T, N> reciprocal{};
        std::array<bool, N> multiply{};
        if (!std::is_constant_evaluated()) {
            for (std::size_t i = 0; i < N; ++i) {
                reciprocal[i] = T(1) / factors(i, i);
                multiply[i] = is_finite(reciprocal[i]);
            }
        }
        for (std::size_t col = 0; col < M; ++col) {
            for (std::size_t i = 0; i < N; ++i) {
                T value = b(permutation[i], col);
                for (std::size_t j = 0; j < i; ++j)
                    value -= factors(i, j) * x(j, col);
                x(i, col) = value;
            }
            T *xi = x.elements.data() + col * N;
            for (std::size_t i = N; i-- > 0;) {
                T value = xi[i];
                for (std::size_t j = i + 1; j < N; ++j)
                    value -= factors(i, j) * xi[j];
                xi[i] = multiply[i] ? value * reciprocal[i] : value / factors(i, i);
            }
        }
        return x;
    }
    [[nodiscard]] constexpr T determinant() const noexcept {
        return detail::diagonal_product(factors, parity);
    }
};

namespace detail {
// The ordinary elimination preserves positive zero for positive pivots.
// Keep signed zeros and other unusual representations on the general path.
template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline bool positive_diagonal(const mat<T, N, N> &a) noexcept {
    if (a(0, 1) != T(0) || a(1, 0) != T(0) || a(N - 1, N - 2) != T(0) ||
        a(N - 2, N - 1) != T(0) || !(a(0, 0) > T(0)))
        return false;
    using bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    for (std::size_t j = 0; j + 1 < N; ++j) {
        // Consecutive diagonal entries have exactly N elements between them.
        const T *gap = a.data() + j * (N + 1) + 1;
        bits nonzero = 0;
        for (std::size_t k = 0; k < N; ++k)
            nonzero |= std::bit_cast<bits>(gap[k]);
        if (nonzero)
            return false;
    }
    for (std::size_t i = 0; i < N; ++i)
        if (!(a(i, i) > T(0)) || !is_finite(a(i, i)))
            return false;
    return true;
}

// Keeping vector solve and inverse dispatch compact on x86 avoids a
// separate stack frame on the dense path. The LU shortcut still applies.
#if defined(__x86_64__) || defined(_M_X64)
inline constexpr bool direct_upper = false;
#else
inline constexpr bool direct_upper = true;
#endif

// With positive pivots and only positive zeros below the diagonal,
// elimination leaves a finite upper triangle unchanged. Reject negative
// zeros above the diagonal too, since a zero update can change their sign.
template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline bool upper_pivots(const mat<T, N, N> &a, T tolerance) noexcept {
    if (a(1, 0) != T(0) || a(N - 1, N - 2) != T(0) || a(N - 1, 0) != T(0) ||
        !(a(0, 0) > T(0)) || !is_finite(tolerance) || tolerance < T(0))
        return false;
    using bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    // Reject lower bands and Hessenberg matrices before scanning the
    // full triangle, even when the first subdiagonal entry is zero.
    for (std::size_t i = 1; i < N; ++i)
        if (std::bit_cast<bits>(a(i, i - 1)))
            return false;
    for (std::size_t j = 0; j + 1 < N; ++j) {
        bits nonzero = 0;
        for (std::size_t i = j + 2; i < N; ++i)
            nonzero |= std::bit_cast<bits>(a(i, j));
        if (nonzero)
            return false;
    }
    // Keep only a block of row maxima. Match the scaled pivot test below,
    // including division when the reciprocal of the row scale overflows.
    constexpr std::size_t width = 8;
    for (std::size_t start = 0; start < N; start += width) {
        const std::size_t rows = std::min(width, N - start);
        std::array<T, width> scales{};
        unsigned valid = 1;
        for (std::size_t j = start; j < N; ++j) {
            for (std::size_t k = 0; k < rows; ++k) {
                const T value = a(start + k, j);
                valid &= static_cast<unsigned>(is_finite(value));
                valid &= static_cast<unsigned>(std::bit_cast<bits>(value) !=
                                               std::bit_cast<bits>(-T(0)));
                scales[k] = std::max(scales[k], std::abs(value));
            }
        }
        if (!valid)
            return false;
        for (std::size_t k = 0; k < rows; ++k) {
            const T pivot = a(start + k, start + k);
            if (!(pivot > T(0)))
                return false;
            const T reciprocal = T(1) / scales[k];
            if ((is_finite(reciprocal) ? pivot * reciprocal : pivot / scales[k]) <= tolerance)
                return false;
        }
    }
    return true;
}

// Match scaled pivoting even when x * (1 / x) rounds just below one.
template <floating T, std::size_t N>
[[nodiscard]] inline bool diagonal_pivots(const mat<T, N, N> &a, T tolerance) noexcept {
    if (!is_finite(tolerance) || tolerance < T(0))
        return false;
    for (std::size_t i = 0; i < N; ++i) {
        const T x = a(i, i), reciprocal = T(1) / x;
        if ((is_finite(reciprocal) ? x * reciprocal : T(1)) <= tolerance)
            return false;
    }
    return true;
}

template <bool KnownFinite = false, floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<lu_factorization<T, N>>
factor_lu_scaled(const mat<T, N, N> &input, T tolerance, T scale) noexcept {
    std::optional<lu_factorization<T, N>> storage;
    if (!is_finite(tolerance) || tolerance < T(0))
        return storage;
    // The determinant retry normalizes directly in the factor storage.
    if (scale != T(0)) {
        auto &normalized = storage.emplace().factors;
        normalized = input;
        normalized /= scale;
    }
    const auto &a = storage ? storage->factors : input;
    // For large single-precision matrices on ARM, scan wider groups of
    // rows and search for pivots across independent lanes.
#if defined(__aarch64__) || defined(_M_ARM64)
    constexpr bool large_float = std::same_as<T, float> && N > 96 &&
                                 N <= std::numeric_limits<unsigned>::max();
#else
    constexpr bool large_float = false;
#endif
    std::array<T, N> scales{};
    if constexpr (N >= 16) {
        // Traverse contiguous row groups, rejecting invalid or empty rows
        // before copying the matrix. Each lane retains its column order.
        constexpr std::size_t group = large_float ? 32 : 8;
        for (std::size_t base = 0; base < N; base += group) {
            const std::size_t rows = std::min(group, N - base);
            unsigned finite = 1;
            for (std::size_t j = 0; j < N; ++j)
                for (std::size_t k = 0; k < rows; ++k) {
                    const T value = a(base + k, j);
                    finite &= static_cast<unsigned>(is_finite(value));
                    scales[base + k] = std::max(scales[base + k], detail::matrix_magnitude(value));
                }
            if (!finite) {
                storage.reset();
                return storage;
            }
            for (std::size_t k = 0; k < rows; ++k)
                if (scales[base + k] == T(0)) {
                    storage.reset();
                    return storage;
                }
        }
    }
    // Ordinary solves copy only after checking the large input. A scaled
    // retry already has its normalized matrix in the return object.
    if (!storage)
        storage.emplace().factors = a;
    auto &lu = *storage;
    std::array<T, N < 32 ? N : 0> reciprocal_scales{};
    bool finite_reciprocals = true;
    for (std::size_t i = 0; i < N; ++i) {
        lu.permutation[i] = i;
        if constexpr (N < 16) {
            for (std::size_t j = 0; j < N; ++j) {
                if (!KnownFinite && !is_finite(a(i, j))) {
                    storage.reset();
                    return storage;
                }
                scales[i] = std::max(scales[i], detail::matrix_magnitude(a(i, j)));
            }
            if (scales[i] == T(0)) {
                storage.reset();
                return storage;
            }
        }
        if constexpr (N < 32) {
            reciprocal_scales[i] = std::is_constant_evaluated() ? T(0) : T(1) / scales[i];
            continue;
        }
        // Row scales are strictly positive. Reuse the slot for the reciprocal
        // or retain the negated divisor when the reciprocal would overflow.
        if (!std::is_constant_evaluated()) {
            const T reciprocal = T(1) / scales[i];
            if (is_finite(reciprocal)) {
                scales[i] = reciprocal;
                continue;
            }
        }
        scales[i] = -scales[i];
        if constexpr (large_float)
            finite_reciprocals = false;
    }
    for (std::size_t k = 0; k < N; ++k) {
        std::size_t pivot = k;
        T best = T(-1);
        std::size_t start = k;
        if constexpr (large_float) {
            if (finite_reciprocals && !std::is_constant_evaluated()) {
                // Independent maxima break the per-row dependency. Resolve ties
                // by the original row index so the first maximum still wins.
                constexpr std::size_t lanes = 8;
                std::array<T, lanes> scores;
                std::array<unsigned, lanes> indices{};
                scores.fill(T(-1));
                for (; start + lanes <= N; start += lanes) {
                    for (std::size_t lane = 0; lane < lanes; ++lane) {
                        const auto i = start + lane;
                        const T ratio = detail::matrix_magnitude(lu.factors(i, k)) * scales[i];
                        if (ratio > scores[lane]) {
                            scores[lane] = ratio;
                            indices[lane] = static_cast<unsigned>(i);
                        }
                    }
                }
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    if (scores[lane] > best ||
                        (scores[lane] == best && indices[lane] < pivot)) {
                        best = scores[lane];
                        pivot = indices[lane];
                    }
                }
            }
        }
        // Handle the remaining rows, or the full column if a scale
        // requires division instead of multiplication by its reciprocal.
        for (std::size_t i = start; i < N; ++i) {
            T ratio{};
            if constexpr (N < 32) {
                if (std::is_constant_evaluated() || !is_finite(reciprocal_scales[i]))
                    ratio = detail::matrix_magnitude(lu.factors(i, k)) / scales[i];
                else
                    ratio = detail::matrix_magnitude(lu.factors(i, k)) * reciprocal_scales[i];
            } else if (scales[i] < T(0))
                ratio = detail::matrix_magnitude(lu.factors(i, k)) / -scales[i];
            else
                ratio = detail::matrix_magnitude(lu.factors(i, k)) * scales[i];
            if (ratio > best) {
                best = ratio;
                pivot = i;
            }
        }
        if (best <= tolerance) {
            storage.reset();
            return storage;
        }
        if (pivot != k) {
            for (std::size_t j = 0; j < N; ++j)
                std::swap(lu.factors(k, j), lu.factors(pivot, j));
            std::swap(scales[k], scales[pivot]);
            if constexpr (N < 32)
                std::swap(reciprocal_scales[k], reciprocal_scales[pivot]);
            std::swap(lu.permutation[k], lu.permutation[pivot]);
            lu.parity = -lu.parity;
        }
        const T diagonal = lu.factors(k, k);
        const T reciprocal_pivot = std::is_constant_evaluated() ? T(0) : T(1) / diagonal;
        // The division fallback is a property of the pivot alone: hoisting it,
        // the multiplier and the pivot-column entry out of the update removes a
        // reload per eliminated row and keeps factors(i, k) out of the FMA that
        // overwrites it.
        const bool divide = !is_finite(reciprocal_pivot) || std::is_constant_evaluated();
        const T *pivot_row = lu.factors.data() + k;
        for (std::size_t i = k + 1; i < N; ++i) {
            const T entry = lu.factors(i, k);
            const T multiplier = divide ? entry / diagonal : entry * reciprocal_pivot;
            lu.factors(i, k) = multiplier;
            // Small fixed matrices benefit from keeping each multiplier local;
            // larger ones amortize the separate pass with contiguous updates.
            if constexpr (N < 16) {
                T *row = lu.factors.data() + i;
                for (std::size_t j = k + 1; j < N; ++j)
                    row[j * N] -= multiplier * pivot_row[j * N];
            }
        }
        if constexpr (N >= 32) {
            // Only the current panel is needed for pivot selection. Swap full
            // rows as usual, including the multipliers from earlier pivots.
            constexpr std::size_t width = 4;
#if defined(__aarch64__) || defined(_M_ARM64)
            constexpr std::size_t columns = N >= 64 && N % 2 == 0 ? 2 : 1;
#else
            constexpr std::size_t columns = 1;
#endif
            const std::size_t start_col = k - k % width;
            const std::size_t end = std::min(start_col + width, N);
            for (std::size_t j = k + 1; j < end; ++j) {
                const T entry = lu.factors(k, j);
                for (std::size_t i = k + 1; i < N; ++i)
                    lu.factors(i, j) -= lu.factors(i, k) * entry;
            }
            if (k + 1 == end && end < N) {
                // Solve the top of each trailing column, then stream the
                // rows below it once. Apply pivots in the original order,
                // including for a trailing panel shorter than width.
                auto update = [&](std::size_t j, std::size_t base) {
                    T *column = lu.factors.data() + j * N;
                    std::array<std::array<T, width>, columns> top;
                    for (std::size_t d = 0; d < columns; ++d) {
                        for (std::size_t c = 0; c < width; ++c) {
                            T value = column[base + c + d * N];
                            for (std::size_t h = 0; h < c; ++h)
                                value -= lu.factors(base + c, base + h) * top[d][h];
                            top[d][c] = value;
                            column[base + c + d * N] = value;
                        }
                    }
                    for (std::size_t i = end; i < N; ++i) {
                        for (std::size_t d = 0; d < columns; ++d) {
                            T value = column[i + d * N];
                            for (std::size_t h = 0; h < width; ++h)
                                value -= lu.factors(i, base + h) * top[d][h];
                            column[i + d * N] = value;
                        }
                    }
                };
                for (std::size_t j = end; j < N; j += columns)
                    update(j, start_col);
            }
        } else if constexpr (N >= 16) {
            // Share each pivot-column multiplier across adjacent columns
            // without changing the update order of any individual element.
            std::size_t j = k + 1;
            constexpr std::size_t width = 4;
            for (; j + width <= N; j += width) {
                T *column = lu.factors.data() + j * N;
                std::array<T, width> pivot_entries;
                for (std::size_t c = 0; c < width; ++c)
                    pivot_entries[c] = pivot_row[(j + c) * N];
                for (std::size_t i = k + 1; i < N; ++i) {
                    const T m = lu.factors(i, k);
                    for (std::size_t c = 0; c < width; ++c)
                        column[i + c * N] -= m * pivot_entries[c];
                }
            }
            for (; j < N; ++j) {
                T *column = lu.factors.data() + j * N;
                const T pivot_entry = pivot_row[j * N];
                for (std::size_t i = k + 1; i < N; ++i)
                    column[i] -= lu.factors(i, k) * pivot_entry;
            }
        }
    }
    if (!is_finite(lu.factors))
        storage.reset();
    return storage;
}

template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline std::optional<lu_factorization<T, N>>
diagonal_lu(const mat<T, N, N> &a, T tolerance) noexcept {
    std::optional<lu_factorization<T, N>> result;
    if (diagonal_pivots(a, tolerance)) {
        auto &lu = result.emplace();
        lu.factors = a;
        for (std::size_t i = 0; i < N; ++i)
            lu.permutation[i] = i;
    }
    return result;
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<lu_factorization<T, N>>
factor_lu(const mat<T, N, N> &a, T tolerance = epsilon<T>) noexcept {
    if constexpr (detail::check_diagonal<T, N>) {
        if (!std::is_constant_evaluated() && detail::positive_diagonal(a))
            return detail::diagonal_lu(a, tolerance);
        if constexpr (N >= 96)
            if (!std::is_constant_evaluated() && detail::upper_pivots(a, tolerance))
                return detail::diagonal_lu(a, T(0));
    }
    return detail::factor_lu_scaled(a, tolerance, T(0));
}

namespace detail {
// Subtracting a zero product can flip a negative zero in the RHS.
// Preserve the original substitution order for these uncommon inputs.
template <floating T, class Rhs>
[[nodiscard]] inline bool has_negative_zero(const Rhs &b) noexcept {
    using bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    for (T value : b.elements)
        if (std::bit_cast<bits>(value) == std::bit_cast<bits>(-T(0)))
            return true;
    return false;
}

template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline std::optional<vec<T, N>>
solve_diagonal(const mat<T, N, N> &a, const vec<T, N> &b, T tolerance) noexcept {
    std::optional<vec<T, N>> result;
    if (diagonal_pivots(a, tolerance)) {
        auto &x = result.emplace();
        for (std::size_t i = 0; i < N; ++i)
            x[i] = b[i] / a(i, i);
        if (!is_finite(x))
            result.reset();
    }
    return result;
}

template <floating T, std::size_t N, std::size_t M>
[[nodiscard]] inline std::optional<mat<T, N, M>>
solve_diagonal(const mat<T, N, N> &a, const mat<T, N, M> &b, T tolerance) noexcept {
    std::optional<mat<T, N, M>> result;
    if (is_finite(tolerance) && tolerance >= T(0)) {
        auto &x = result.emplace();
        for (std::size_t i = 0; i < N; ++i) {
            // Match scaled pivot validation and the reciprocal rounding of
            // solve_columns, reusing each reciprocal before moving to the next row.
            const T pivot = a(i, i);
            const T reciprocal = T(1) / pivot;
            if ((is_finite(reciprocal) ? pivot * reciprocal : T(1)) <= tolerance) {
                result.reset();
                return result;
            }
            const bool multiply = is_finite(reciprocal) && reciprocal != T(0);
            for (std::size_t j = 0; j < M; ++j)
                x(i, j) = multiply ? b(i, j) * reciprocal : b(i, j) / pivot;
        }
        if (!is_finite(x))
            result.reset();
    }
    return result;
}

template <floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<vec<T, N>>
solve_general(const mat<T, N, N> &a, const vec<T, N> &b, T tolerance) noexcept {
    const auto lu = factor_lu(a, tolerance);
    if (!lu)
        return std::nullopt;
    const auto x = lu->solve(b);
    if (!is_finite(x))
        return std::nullopt;
    return x;
}
template <floating T, std::size_t N, std::size_t M>
[[nodiscard]] constexpr std::optional<mat<T, N, M>>
solve_general(const mat<T, N, N> &a, const mat<T, N, M> &b, T tolerance) noexcept {
    std::optional<mat<T, N, M>> result;
    const auto lu = factor_lu(a, tolerance);
    if (!lu)
        return result;
    if constexpr (N < 16)
        result.emplace(lu->solve(b));
    else
        detail::solve_columns(lu->factors, lu->permutation, result.emplace(), &b);
    if (!is_finite(*result))
        result.reset();
    return result;
}

template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline std::optional<vec<T, N>>
solve_upper(const mat<T, N, N> &a, const vec<T, N> &b) noexcept {
    std::optional<vec<T, N>> result{b};
    auto &x = *result;
    substitute<true, 1, true>(a, x.data(), N);
    if (!is_finite(x)) {
        // Retry in row order if a column update overflowed before cancellation.
        for (std::size_t i = N; i-- > 0;) {
            x[i] = b[i];
            for (std::size_t j = i + 1; j < N; ++j)
                x[i] -= a(i, j) * x[j];
            x[i] /= a(i, i);
        }
        if (!is_finite(x))
            result.reset();
    }
    return result;
}

template <floating T, std::size_t N, std::size_t M>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline std::optional<mat<T, N, M>>
solve_upper(const mat<T, N, N> &a, const mat<T, N, M> *b = nullptr) noexcept {
    std::optional<mat<T, N, M>> result;
    solve_columns<true>(a, {}, result.emplace(), b);
    if (!is_finite(*result))
        result.reset();
    return result;
}
} // namespace detail

// Keep the LU workspace in a separate call only for large systems with a
// diagonal shortcut. Inline the helper for smaller systems as in a direct solve.
template <floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<vec<T, N>> solve(const mat<T, N, N> &a, const vec<T, N> &b,
                                                       T tolerance = epsilon<T>) noexcept {
    if (!is_finite(b))
        return std::nullopt;
    if constexpr (detail::check_diagonal<T, N> && N >= 64) {
        if (!std::is_constant_evaluated() && detail::positive_diagonal(a) &&
            !detail::has_negative_zero<T>(b))
            return detail::solve_diagonal(a, b, tolerance);
        if constexpr (N >= 96 && detail::direct_upper)
            if (!std::is_constant_evaluated() && detail::upper_pivots(a, tolerance) &&
                !detail::has_negative_zero<T>(b))
                return detail::solve_upper(a, b);
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
        [[clang::noinline]] return detail::solve_general(a, b, tolerance);
#endif
    }
#if defined(__clang__) && __has_cpp_attribute(clang::always_inline)
    [[clang::always_inline]]
#endif
    return detail::solve_general(a, b, tolerance);
}
template <floating T, std::size_t N, std::size_t M>
[[nodiscard]] constexpr std::optional<mat<T, N, M>>
solve(const mat<T, N, N> &a, const mat<T, N, M> &b, T tolerance = epsilon<T>) noexcept {
    if (!is_finite(b))
        return std::nullopt;
    if constexpr (detail::check_diagonal<T, N>) {
        if (!std::is_constant_evaluated() && detail::positive_diagonal(a) &&
            !detail::has_negative_zero<T>(b))
            return detail::solve_diagonal(a, b, tolerance);
        if constexpr (N >= 96)
            if (!std::is_constant_evaluated() && detail::upper_pivots(a, tolerance) &&
                !detail::has_negative_zero<T>(b))
                return detail::solve_upper(a, &b);
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
        [[clang::noinline]] return detail::solve_general(a, b, tolerance);
#endif
    }
#if defined(__clang__) && __has_cpp_attribute(clang::always_inline)
    [[clang::always_inline]]
#endif
    return detail::solve_general(a, b, tolerance);
}
namespace detail {
template <floating T, std::size_t N>
#if defined(__clang__) && __has_cpp_attribute(clang::noinline)
[[clang::noinline]]
#endif
[[nodiscard]] inline std::optional<mat<T, N, N>>
diagonal_inverse(const mat<T, N, N> &a, T tolerance) noexcept {
    std::optional<mat<T, N, N>> result;
    if (!diagonal_pivots(a, tolerance))
        return result;
    auto &inv = result.emplace();
    for (std::size_t i = 0; i < N; ++i) {
        inv(i, i) = T(1) / a(i, i);
        if (!is_finite(inv(i, i))) {
            result.reset();
            return result;
        }
    }
    return result;
}

template <floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<mat<T, N, N>>
inverse_general(const mat<T, N, N> &a, T tolerance) noexcept {
    std::optional<mat<T, N, N>> result;
    const auto lu = factor_lu_scaled(a, tolerance, T(0));
    if (!lu)
        return result;
    if constexpr (N < 16)
        result.emplace(lu->solve(mat<T, N, N>::identity()));
    else
        detail::solve_columns(lu->factors, lu->permutation, result.emplace());
    if (!is_finite(*result))
        result.reset();
    return result;
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] constexpr std::optional<mat<T, N, N>> inverse(const mat<T, N, N> &a,
                                                            T tolerance = epsilon<T>) noexcept {
    if constexpr (detail::check_diagonal<T, N>) {
        if (!std::is_constant_evaluated() && detail::positive_diagonal(a))
            return detail::diagonal_inverse(a, tolerance);
        if constexpr (N >= 96 && detail::direct_upper)
            if (!std::is_constant_evaluated() && detail::upper_pivots(a, tolerance))
                return detail::solve_upper<T, N, N>(a);
    }
    // On ARM Clang, keep the LU workspace out of the diagonal path.
    // The x86 solver benefits from inlining into the caller.
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__clang__) && \
    __has_cpp_attribute(clang::noinline)
    if constexpr (detail::check_diagonal<T, N>) {
        [[clang::noinline]] return detail::inverse_general(a, tolerance);
    }
#endif
    return detail::inverse_general(a, tolerance);
}
namespace detail {
template <floating T, std::size_t N>
[[nodiscard]] constexpr T determinant_general(const mat<T, N, N> &a) noexcept {
    // A zero pivot means singular; no tolerance truncation of small determinants.
    if (!is_finite(a))
        return std::numeric_limits<T>::quiet_NaN();
    // Small LU kernels can skip their per-element checks. The larger
    // kernels already combine validation with the row maxima scan.
    if (const auto lu = detail::factor_lu_scaled<(N < 16)>(a, T(0), T(0)))
        return lu->determinant();
    // Retry in a bounded range when elimination itself overflowed. This also
    // preserves true singular matrices as zero instead of fabricating an inverse.
    T scale{};
    for (T value : a.elements)
        scale = std::max(scale, std::abs(value));
    if (scale == T(0))
        return T(0);
    const auto scaled = detail::factor_lu_scaled<(N < 16)>(a, T(0), scale);
    return scaled ? detail::scaled_diagonal_product(scaled->factors, scaled->parity, scale) : T(0);
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] constexpr T determinant(const mat<T, N, N> &a) noexcept {
    if constexpr (detail::check_diagonal<T, N>) {
        if (!std::is_constant_evaluated() && detail::positive_diagonal(a))
            return detail::diagonal_product(a, 1);
        if constexpr (N >= 96)
            if (!std::is_constant_evaluated() && detail::upper_pivots(a, T(0)))
                return detail::diagonal_product(a, 1);
    }
    return detail::determinant_general(a);
}

template <class T> using mat2 = mat<T, 2, 2>;
template <class T> using mat3 = mat<T, 3, 3>;
template <class T> using mat4 = mat<T, 4, 4>;
using mat2f = mat2<float>;
using mat3f = mat3<float>;
using mat4f = mat4<float>;
using mat2d = mat2<double>;
using mat3d = mat3<double>;
using mat4d = mat4<double>;

} // namespace chm
