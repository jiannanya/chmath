#pragma once

#include <array>
#include <cassert>
#include <chmath/core/scalar.hpp>
#include <optional>

namespace chm {

// Packed, contiguous, zero-initialized; no SIMD padding or pointer aliasing tricks.
template <scalar T, std::size_t N>
    requires(N > 0)
struct vec {
    std::array<T, N> elements{};
    using value_type = T;
    static constexpr std::size_t size = N;

    constexpr vec() noexcept = default;
    explicit constexpr vec(T value) noexcept { elements.fill(value); }
    template <class... U>
        requires(sizeof...(U) == N && N > 1 && (std::convertible_to<U, T> && ...))
    constexpr vec(U... values) noexcept : elements{static_cast<T>(values)...} {}
    explicit constexpr vec(const std::array<T, N> &values) noexcept : elements(values) {}
    template <scalar U> explicit constexpr vec(const vec<U, N> &other) noexcept {
        for (std::size_t i = 0; i < N; ++i)
            elements[i] = static_cast<T>(other[i]);
    }

    [[nodiscard]] constexpr T *data() noexcept { return elements.data(); }
    [[nodiscard]] constexpr const T *data() const noexcept { return elements.data(); }
    [[nodiscard]] constexpr T &operator[](std::size_t i) noexcept {
        assert(i < N);
        return elements[i];
    }
    [[nodiscard]] constexpr const T &operator[](std::size_t i) const noexcept {
        assert(i < N);
        return elements[i];
    }
    [[nodiscard]] constexpr T &x() noexcept { return elements[0]; }
    [[nodiscard]] constexpr const T &x() const noexcept { return elements[0]; }
    [[nodiscard]] constexpr T &y() noexcept
        requires(N >= 2)
    {
        return elements[1];
    }
    [[nodiscard]] constexpr const T &y() const noexcept
        requires(N >= 2)
    {
        return elements[1];
    }
    [[nodiscard]] constexpr T &z() noexcept
        requires(N >= 3)
    {
        return elements[2];
    }
    [[nodiscard]] constexpr const T &z() const noexcept
        requires(N >= 3)
    {
        return elements[2];
    }
    [[nodiscard]] constexpr T &w() noexcept
        requires(N >= 4)
    {
        return elements[3];
    }
    [[nodiscard]] constexpr const T &w() const noexcept
        requires(N >= 4)
    {
        return elements[3];
    }

    constexpr vec &operator+=(const vec &b) noexcept {
        for (std::size_t i = 0; i < N; ++i)
            elements[i] += b[i];
        return *this;
    }
    constexpr vec &operator-=(const vec &b) noexcept {
        for (std::size_t i = 0; i < N; ++i)
            elements[i] -= b[i];
        return *this;
    }
    constexpr vec &operator*=(T s) noexcept {
        for (auto &x_ : elements)
            x_ *= s;
        return *this;
    }
    constexpr vec &operator/=(T s) noexcept {
        for (auto &x_ : elements)
            x_ /= s;
        return *this;
    }
    [[nodiscard]] constexpr bool operator==(const vec &) const noexcept = default;
};

template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator+(vec<T, N> a, const vec<T, N> &b) noexcept {
    return a += b;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator-(vec<T, N> a, const vec<T, N> &b) noexcept {
    return a -= b;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator-(vec<T, N> a) noexcept {
    for (auto &x : a.elements)
        x = -x;
    return a;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator*(vec<T, N> a, T s) noexcept {
    return a *= s;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator*(T s, vec<T, N> a) noexcept {
    return a *= s;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> operator/(vec<T, N> a, T s) noexcept {
    return a /= s;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> hadamard(vec<T, N> a, const vec<T, N> &b) noexcept {
    for (std::size_t i = 0; i < N; ++i)
        a[i] *= b[i];
    return a;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr T dot(const vec<T, N> &a, const vec<T, N> &b) noexcept {
    T result{};
    for (std::size_t i = 0; i < N; ++i)
        result += a[i] * b[i];
    return result;
}
template <scalar T>
[[nodiscard]] constexpr vec<T, 3> cross(const vec<T, 3> &a, const vec<T, 3> &b) noexcept {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
template <scalar T>
[[nodiscard]] constexpr T cross(const vec<T, 2> &a, const vec<T, 2> &b) noexcept {
    return a[0] * b[1] - a[1] * b[0];
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr T length_squared(const vec<T, N> &a) noexcept {
    return dot(a, a);
}
namespace detail {
// Reduce independent checks within one block, but stop on the first bad block.
template <floating T, std::size_t N>
[[nodiscard]] constexpr bool finite_components(const std::array<T, N> &values) noexcept {
    std::size_t i = 0;
    if constexpr (N >= 32) {
        if (!std::is_constant_evaluated()) {
            constexpr std::size_t block = 16;
            for (; N - i >= block; i += block) {
                unsigned valid = 1;
                for (std::size_t j = 0; j < block; ++j)
                    valid &= static_cast<unsigned>(std::isfinite(values[i + j]));
                if (!valid)
                    return false;
            }
        }
    }
    for (; i < N; ++i)
        if (!is_finite(values[i]))
            return false;
    return true;
}

// Smaller vectors generally keep their temporary values in registers or
// benefit from compiler unrolling. The longer reductions use bounded storage.
inline constexpr std::size_t long_vector_size = 96;

// Long vectors can exceed the stack budget when several full-size
// intermediates are live. Generate components on demand for scaled norms.
template <floating T, std::size_t N, class Value>
[[nodiscard]] inline T component_scale(Value value) noexcept {
    constexpr std::size_t lanes = 8;
    std::array<T, lanes> maxima{};
    std::size_t i = 0;
    for (; N - i >= lanes; i += lanes) {
        unsigned valid = 1;
        for (std::size_t k = 0; k < lanes; ++k) {
            const T x = value(i + k);
            valid &= static_cast<unsigned>(x == x);
            maxima[k] = std::max(maxima[k], std::abs(x));
        }
        // Preserve the first NaN, even if an earlier component was infinite.
        if (!valid) {
            for (std::size_t k = 0; k < lanes; ++k) {
                const T x = value(i + k);
                if (x != x)
                    return x;
            }
        }
    }
    T scale{};
    for (T m : maxima)
        scale = std::max(scale, m);
    for (; i < N; ++i) {
        const T x = value(i);
        if (x != x)
            return x;
        scale = std::max(scale, std::abs(x));
    }
    return scale;
}
template <floating T, std::size_t N, class Value>
[[nodiscard]] inline T scaled_norm(Value value, T scale) noexcept {
    T sum{};
    for (std::size_t i = 0; i < N; ++i) {
        const T x = value(i) / scale;
        sum += x * x;
    }
    return std::sqrt(sum);
}
template <floating T, std::size_t N, class Value>
[[nodiscard]] inline T finish_length(T squared, Value value) noexcept {
    if (squared >= std::numeric_limits<T>::min() && is_finite(squared))
        return std::sqrt(squared);
    const T scale = component_scale<T, N>(value);
    if (scale == T(0) || !is_finite(scale))
        return scale;
    return scale * scaled_norm<T, N>(value, scale);
}

// Keep the division before the multiplication for extreme inputs. Folding
// the two factors into one reciprocal can overflow or underflow.
template <floating T> struct norm_factors {
    T scale = T(1), inverse{};
    [[nodiscard]] T apply(T x) const noexcept {
        return (scale == T(1) ? x : x / scale) * inverse;
    }
};
template <floating T, std::size_t N>
[[nodiscard]] inline norm_factors<T> normalization_factors(const vec<T, N> &a, T squared) noexcept {
    if (squared >= std::numeric_limits<T>::min() && is_finite(squared))
        return {T(1), T(1) / std::sqrt(squared)};
    const auto value = [&](std::size_t i) { return a[i]; };
    const T scale = component_scale<T, N>(value);
    if (scale == T(0) || !is_finite(scale))
        return {};
    return {scale, T(1) / scaled_norm<T, N>(value, scale)};
}
template <floating T, std::size_t N>
inline bool normalize_into(const vec<T, N> &a, vec<T, N> &out) noexcept {
    const auto factors = normalization_factors(a, dot(a, a));
    if (factors.inverse == T(0))
        return false;
    for (std::size_t i = 0; i < N; ++i)
        out[i] = factors.apply(a[i]);
    return true;
}
} // namespace detail

template <floating T, std::size_t N>
[[nodiscard]] constexpr bool is_finite(const vec<T, N> &a) noexcept {
    if constexpr (N >= 32)
        return detail::finite_components(a.elements);
    for (T x : a.elements)
        if (!is_finite(x))
            return false;
    return true;
}
// Scaling avoids overflow/underflow in the norm and normalization of finite vectors.
template <floating T, std::size_t N> [[nodiscard]] inline T length(const vec<T, N> &a) noexcept {
    const T squared = dot(a, a);
    if constexpr (N >= detail::long_vector_size)
        return detail::finish_length<T, N>(squared, [&](std::size_t i) { return a[i]; });
    if (squared >= std::numeric_limits<T>::min() && is_finite(squared))
        return std::sqrt(squared);
    T scale{};
    for (T x : a.elements) {
        if (x != x)
            return x;
        scale = std::max(scale, std::abs(x));
    }
    if (scale == T(0) || !is_finite(scale))
        return scale;
    return scale * std::sqrt(length_squared(a / scale));
}
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<vec<T, N>> try_normalize(const vec<T, N> &a) noexcept {
    if constexpr (N >= 128) {
        std::optional<vec<T, N>> result;
        if (!detail::normalize_into(a, result.emplace()))
            result.reset();
        return result;
    }
    // A finite normal sum of squares proves all components finite and avoids
    // component scaling for the overwhelmingly common representable range.
    const T squared = dot(a, a);
    if (squared >= std::numeric_limits<T>::min() && is_finite(squared))
        return a * (T(1) / std::sqrt(squared));
    T scale{};
    for (T x : a.elements) {
        if (!is_finite(x))
            return std::nullopt;
        scale = std::max(scale, std::abs(x));
    }
    if (scale == T(0))
        return std::nullopt;
    const auto scaled = a / scale;
    return scaled * (T(1) / std::sqrt(dot(scaled, scaled)));
}
template <floating T, std::size_t N>
[[nodiscard]] inline vec<T, N> normalize(const vec<T, N> &a) noexcept {
    if constexpr (N >= detail::long_vector_size) {
        vec<T, N> result;
        detail::normalize_into(a, result);
        return result;
    }
    return try_normalize(a).value_or(vec<T, N>{});
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr T distance_squared(const vec<T, N> &a, const vec<T, N> &b) noexcept {
    if constexpr (N >= 32) {
        T sum{};
        for (std::size_t i = 0; i < N; ++i) {
            const T d = static_cast<T>(a[i] - b[i]);
            sum += d * d;
        }
        return sum;
    }
    return length_squared(a - b);
}
template <floating T, std::size_t N>
[[nodiscard]] inline T distance(const vec<T, N> &a, const vec<T, N> &b) noexcept {
    if constexpr (N >= detail::long_vector_size)
        return detail::finish_length<T, N>(distance_squared(a, b),
                                           [&](std::size_t i) { return a[i] - b[i]; });
    return length(a - b);
}
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> lerp(const vec<T, N> &a, const vec<T, N> &b, T t) noexcept {
    vec<T, N> r;
    for (std::size_t i = 0; i < N; ++i)
        r[i] = chm::lerp(a[i], b[i], t);
    return r;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> min(const vec<T, N> &a, const vec<T, N> &b) noexcept {
    vec<T, N> r;
    for (std::size_t i = 0; i < N; ++i)
        r[i] = std::min(a[i], b[i]);
    return r;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> max(const vec<T, N> &a, const vec<T, N> &b) noexcept {
    vec<T, N> r;
    for (std::size_t i = 0; i < N; ++i)
        r[i] = std::max(a[i], b[i]);
    return r;
}
template <scalar T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> clamp(const vec<T, N> &a, const vec<T, N> &lo,
                                        const vec<T, N> &hi) noexcept {
    if constexpr (N >= detail::long_vector_size) {
        vec<T, N> r;
        for (std::size_t i = 0; i < N; ++i)
            r[i] = std::min(std::max(a[i], lo[i]), hi[i]);
        return r;
    }
    return min(max(a, lo), hi);
}
template <floating T, std::size_t N>
[[nodiscard]] constexpr bool almost_equal(const vec<T, N> &a, const vec<T, N> &b,
                                          T rel = epsilon<T>, T abs = epsilon<T>) noexcept {
    if (!tolerance_valid(rel, abs))
        return false;
    for (std::size_t i = 0; i < N; ++i)
        if (!detail::almost_equal_value(a[i], b[i], rel, abs))
            return false;
    return true;
}
// n must be a unit normal.
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> reflect(const vec<T, N> &incident, const vec<T, N> &n) noexcept {
    if constexpr (N >= detail::long_vector_size) {
        vec<T, N> result;
        const T factor = T(2) * dot(incident, n);
        for (std::size_t i = 0; i < N; ++i) {
            const T scaled = n[i] * factor;
            result[i] = incident[i] - scaled;
        }
        return result;
    }
    return incident - T(2) * dot(incident, n) * n;
}
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<vec<T, N>> refract(const vec<T, N> &incident, const vec<T, N> &n,
                                                      T eta) noexcept {
    if (!is_finite(incident) || !is_finite(n) || !is_finite(eta) || eta <= T(0))
        return std::nullopt;
    // Work with the tangential component to avoid cancellation at the critical angle
    // and infinity*zero for finite, very large eta at normal incidence.
    if constexpr (N >= 32) {
        std::optional<vec<T, N>> result;
        auto &v = result.emplace();
        const T projection = dot(n, incident);
        for (std::size_t i = 0; i < N; ++i) {
            const T scaled = n[i] * projection;
            v[i] = incident[i] - scaled;
        }
        // Round the tangential components before scaling. Combining the
        // loops can change the sign of k at the critical angle.
        v *= eta;
        const T k = T(1) - dot(v, v);
        if (!is_finite(k) || k < T(0)) {
            result.reset();
            return result;
        }
        const T factor = std::sqrt(k);
        for (std::size_t i = 0; i < N; ++i) {
            const T scaled = n[i] * factor;
            v[i] -= scaled;
        }
        if (!is_finite(v))
            result.reset();
        return result;
    }
    const auto tangent = (incident - n * dot(n, incident)) * eta;
    const T k = T(1) - dot(tangent, tangent);
    if (!is_finite(k) || k < T(0))
        return std::nullopt;
    const auto result = tangent - std::sqrt(k) * n;
    if (!is_finite(result))
        return std::nullopt;
    return result;
}
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<vec<T, N>> project(const vec<T, N> &a,
                                                      const vec<T, N> &onto) noexcept {
    if (!is_finite(a))
        return std::nullopt;
    if constexpr (N >= 32) {
        std::optional<vec<T, N>> result;
        auto &v = result.emplace();
        if (!detail::normalize_into(onto, v)) {
            result.reset();
            return result;
        }
        v *= dot(a, v);
        if (!is_finite(v))
            result.reset();
        return result;
    }
    const auto n = try_normalize(onto);
    if (!n)
        return std::nullopt;
    const auto result = *n * dot(a, *n);
    if (!is_finite(result))
        return std::nullopt;
    return result;
}
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<T> angle_between(const vec<T, N> &a,
                                                    const vec<T, N> &b) noexcept {
    if constexpr (N >= detail::long_vector_size) {
        const auto x = detail::normalization_factors(a, dot(a, a));
        const auto y = detail::normalization_factors(b, dot(b, b));
        if (x.inverse == T(0) || y.inverse == T(0))
            return std::nullopt;
        const auto part = [&](std::size_t i, bool add) {
            const T p = x.apply(a[i]), q = y.apply(b[i]);
            return add ? p + q : p - q;
        };
        // Accumulate both lengths in input order. Regenerate components
        // only if an almost parallel or opposite pair needs scaling.
        T diff{}, sum{};
        for (std::size_t i = 0; i < N; ++i) {
            const T d = part(i, false), s = part(i, true);
            diff += d * d;
            sum += s * s;
        }
        const T d = detail::finish_length<T, N>(diff, [&](std::size_t i) { return part(i, false); });
        const T s = detail::finish_length<T, N>(sum, [&](std::size_t i) { return part(i, true); });
        return T(2) * std::atan2(d, s);
    }
    const auto na = try_normalize(a), nb = try_normalize(b);
    if (!na || !nb)
        return std::nullopt;
    // More accurate near parallel/antiparallel than acos(dot).
    return T(2) * std::atan2(length(*na - *nb), length(*na + *nb));
}

template <class T> using vec2 = vec<T, 2>;
template <class T> using vec3 = vec<T, 3>;
template <class T> using vec4 = vec<T, 4>;
using vec2f = vec2<float>;
using vec3f = vec3<float>;
using vec4f = vec4<float>;
using vec2d = vec2<double>;
using vec3d = vec3<double>;
using vec4d = vec4<double>;
using vec2i = vec2<int>;
using vec3i = vec3<int>;
using vec4i = vec4<int>;

} // namespace chm
