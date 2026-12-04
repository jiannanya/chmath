#pragma once

#include <chmath/vector/vector.hpp>
#include <span>
#include <utility>

namespace chm {

namespace detail {
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> lerp_finite(const vec<T, N> &a, const vec<T, N> &b,
                                            T t) noexcept {
    vec<T, N> r;
    for (std::size_t i = 0; i < N; ++i)
        r[i] = lerp_finite(a[i], b[i], t);
    return r;
}
// On the interpolation interval, bounded finite controls stay bounded under
// de Casteljau reduction. Validate once before the quadratic amount of work;
// retain the overflow-safe interpolation for extreme controls/extrapolation.
template <floating T, std::size_t N, std::size_t Count>
[[nodiscard]] constexpr bool bounded_bezier(const std::array<vec<T, N>, Count> &points,
                                           T t) noexcept {
    if constexpr (Count >= 5 && Count <= 33) {
        bool bounded = t >= T(0) && t < T(1);
        constexpr T limit = std::numeric_limits<T>::max() / T(4);
        for (const auto &point : points)
            for (T value : point.elements)
                bounded = bounded && value >= -limit && value <= limit;
        return bounded;
    } else {
        return false;
    }
}
// On x86, only float degrees 4-8 consistently benefit from this reduction.
// Split benefits separately because it writes every de Casteljau triangle level.
template <floating T, std::size_t Count>
inline constexpr bool fast_bezier_reduction =
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    std::same_as<T, float> && Count <= 9;
#else
    true;
#endif
template <std::size_t Stop, floating T, std::size_t N, std::size_t Count>
constexpr void reduce_bezier(std::array<vec<T, N>, Count> &work, T t) noexcept {
    if (fast_bezier_reduction<T, Count> && bounded_bezier(work, t)) {
        for (std::size_t k = Count - 1; k > Stop; --k)
            for (std::size_t i = 0; i < k; ++i)
                for (std::size_t j = 0; j < N; ++j)
                    work[i][j] += t * (work[i + 1][j] - work[i][j]);
        return;
    }
    for (std::size_t k = Count - 1; k > Stop; --k)
        for (std::size_t i = 0; i < k; ++i)
            work[i] = lerp_finite(work[i], work[i + 1], t);
}
} // namespace detail

template <floating T, std::size_t N> struct curve_sample {
    vec<T, N> position{}, derivative{};
};

template <floating T, std::size_t N, std::size_t Degree> struct bezier {
    std::array<vec<T, N>, Degree + 1> control{};
    // Evaluation of an arbitrary control array of the same degree, without
    // materialising an intermediate bezier. Callers that already own the control
    // points (patches, derivative surfaces) skip one full copy of the row.
    [[nodiscard]] static constexpr vec<T, N>
    evaluate_control(const std::array<vec<T, N>, Degree + 1> &points, T t) noexcept {
        auto work = points;
        if constexpr (Degree <= 3 || !detail::fast_bezier_reduction<T, Degree + 1>) {
            for (std::size_t k = Degree; k > 0; --k)
                for (std::size_t i = 0; i < k; ++i)
                    work[i] = detail::lerp_finite(work[i], work[i + 1], t);
        } else {
            detail::reduce_bezier<0>(work, t);
        }
        return work[0];
    }
    [[nodiscard]] constexpr curve_sample<T, N> evaluate_with_derivative(T t) const noexcept {
        if constexpr (Degree == 0) {
            return {control[0], {}};
        } else {
            auto work = control;
            if constexpr (Degree <= 3 || !detail::fast_bezier_reduction<T, Degree + 1>) {
                for (std::size_t k = Degree; k > 1; --k)
                    for (std::size_t i = 0; i < k; ++i)
                        work[i] = detail::lerp_finite(work[i], work[i + 1], t);
            } else {
                detail::reduce_bezier<1>(work, t);
            }
            return {detail::lerp_finite(work[0], work[1], t), (work[1] - work[0]) * T(Degree)};
        }
    }
    [[nodiscard]] constexpr vec<T, N> evaluate(T t) const noexcept {
        return evaluate_control(control, t);
    }
    [[nodiscard]] constexpr auto derivative() const noexcept
        requires(Degree > 0)
    {
        bezier<T, N, Degree - 1> result;
        for (std::size_t i = 0; i < Degree; ++i)
            result.control[i] = (control[i + 1] - control[i]) * T(Degree);
        return result;
    }
    [[nodiscard]] constexpr std::pair<bezier, bezier> split(T t) const noexcept {
        auto work = control;
        const bool bounded = detail::bounded_bezier(control, t);
        bezier left, right;
        left.control[0] = work[0];
        right.control[Degree] = work[Degree];
        for (std::size_t k = Degree; k > 0; --k) {
            if constexpr (Degree <= 3) {
                for (std::size_t i = 0; i < k; ++i)
                    work[i] = detail::lerp_finite(work[i], work[i + 1], t);
            } else if (bounded) {
                for (std::size_t i = 0; i < k; ++i)
                    for (std::size_t j = 0; j < N; ++j)
                        work[i][j] += t * (work[i + 1][j] - work[i][j]);
            } else {
                for (std::size_t i = 0; i < k; ++i)
                    work[i] = detail::lerp_finite(work[i], work[i + 1], t);
            }
            left.control[Degree - k + 1] = work[0];
            right.control[k - 1] = work[k - 1];
        }
        return {left, right};
    }
};
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> hermite(const vec<T, N> &a, const vec<T, N> &tangent_a,
                                          const vec<T, N> &b, const vec<T, N> &tangent_b,
                                          T t) noexcept {
    const T t2 = t * t, t3 = t2 * t;
    return a * (T(2) * t3 - T(3) * t2 + T(1)) + tangent_a * (t3 - T(2) * t2 + t) +
           b * (-T(2) * t3 + T(3) * t2) + tangent_b * (t3 - t2);
}
// Uniform Catmull-Rom, tension=0 gives the standard interpolating cubic p1 -> p2.
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> catmull_rom(const vec<T, N> &p0, const vec<T, N> &p1,
                                              const vec<T, N> &p2, const vec<T, N> &p3, T t,
                                              T tension = T(0)) noexcept {
    const T s = (T(1) - tension) / T(2);
    return hermite(p1, (p2 - p0) * s, p2, (p3 - p1) * s, t);
}
template <floating T, std::size_t N, std::size_t UDegree, std::size_t VDegree> struct bezier_patch {
    std::array<std::array<vec<T, N>, UDegree + 1>, VDegree + 1> control{}; // [v][u]
    [[nodiscard]] constexpr vec<T, N> evaluate(T u, T v) const noexcept {
        bezier<T, N, VDegree> along_v;
        for (std::size_t j = 0; j <= VDegree; ++j)
            along_v.control[j] = bezier<T, N, UDegree>::evaluate_control(control[j], u);
        return along_v.evaluate(v);
    }
    [[nodiscard]] constexpr vec<T, N> derivative_u(T u, T v) const noexcept
        requires(UDegree > 0)
    {
        bezier<T, N, VDegree> along_v;
        for (std::size_t j = 0; j <= VDegree; ++j)
            along_v.control[j] = bezier<T, N, UDegree>{control[j]}.derivative().evaluate(u);
        return along_v.evaluate(v);
    }
    [[nodiscard]] constexpr vec<T, N> derivative_v(T u, T v) const noexcept
        requires(VDegree > 0)
    {
        bezier<T, N, VDegree> along_v;
        for (std::size_t j = 0; j <= VDegree; ++j)
            along_v.control[j] = bezier<T, N, UDegree>::evaluate_control(control[j], u);
        return along_v.derivative().evaluate(v);
    }
};

namespace detail {
template <floating T, std::size_t Degree>
[[nodiscard]] bool valid_knot_intervals(std::span<const T> knots, std::size_t count) noexcept {
    if (!(knots.back() <= std::numeric_limits<T>::max() && knots[Degree] < knots[count]))
        return false;
    if (count == Degree + 1) {
        // The strict middle boundary separates two runs of at most Degree+1.
        unsigned ordered = 1;
        for (std::size_t i = 1; i <= Degree; ++i) {
            ordered &= static_cast<unsigned>(knots[i - 1] <= knots[i]);
            ordered &= static_cast<unsigned>(knots[count + i - 1] <= knots[count + i]);
        }
        return ordered != 0;
    }
    for (std::size_t i = 2; i <= Degree; ++i)
        if (!(knots[i - 1] <= knots[i]))
            return false;
    // For ordered finite knots, strict ordering Degree+1 positions apart is
    // equivalent to the multiplicity limit. Ordered comparisons reject NaNs.
    const auto ordered = [&](std::size_t i) {
        return static_cast<unsigned>(knots[i - 1] <= knots[i]) &
               static_cast<unsigned>(knots[i - Degree - 1] < knots[i]);
    };
    std::size_t i = Degree + 1;
    // The shortest valid knot vector has 2*(Degree+1) entries. Check the
    // first few complete windows before entering the vectorizable blocks.
    constexpr std::size_t prefix = Degree + 1 + std::min<std::size_t>(Degree + 1, 4);
    for (; i < prefix; ++i)
        if (!ordered(i))
            return false;
    constexpr std::size_t block = 16;
    for (; knots.size() - i >= block; i += block) {
        unsigned valid = 1;
        for (std::size_t j = 0; j < block; ++j)
            valid &= ordered(i + j);
        if (!valid)
            return false;
    }
    for (; i < knots.size(); ++i)
        if (!ordered(i))
            return false;
    return true;
}
template <floating T, std::size_t Degree>
[[nodiscard]] bool valid_knots(std::span<const T> knots, std::size_t count) noexcept {
    if (knots.size() < 2 || !(knots[0] <= knots[1]))
        return false;
    return knots.front() >= std::numeric_limits<T>::lowest() && count >= Degree + 1 &&
           count <= std::numeric_limits<std::size_t>::max() - Degree - 1 &&
           knots.size() == count + Degree + 1 && valid_knot_intervals<T, Degree>(knots, count);
}
template <floating T, std::size_t Degree>
[[nodiscard]] std::size_t knot_span(std::span<const T> knots, std::size_t count, T u) noexcept {
    // The validated domain endpoints bracket u. Search only interior knots;
    // a single span has an empty search range, including at its right endpoint.
    const auto first = knots.begin() + Degree + 1;
    const auto last = knots.begin() + static_cast<std::ptrdiff_t>(count);
    const auto next = u == knots[count] ? std::lower_bound(first, last, u)
                                        : std::upper_bound(first, last, u);
    return static_cast<std::size_t>(next - knots.begin()) - 1;
}
template <floating T, std::size_t N, std::size_t Degree>
[[nodiscard]] vec<T, N> de_boor(std::array<vec<T, N>, Degree + 1> &work, std::span<const T> knots,
                                std::size_t span, T u) noexcept {
    if constexpr (Degree > 0) {
        // A single clamped span is exactly a Bezier curve. Every de Boor
        // denominator is then the same interval width: compute alpha once.
        if (knots.size() == 2 * (Degree + 1) && knots.front() == knots[Degree] &&
            knots.back() == knots[Degree + 1]) {
            const T lo = knots[Degree], hi = knots[Degree + 1], width = hi - lo;
            const T alpha = width <= std::numeric_limits<T>::max()
                                ? (u - lo) / width
                                : (u / T(2) - lo / T(2)) / (hi / T(2) - lo / T(2));
            reduce_bezier<0>(work, alpha);
            return work[0];
        }
    }
    for (std::size_t r = 1; r <= Degree; ++r)
        for (std::size_t j = Degree; j >= r; --j) {
            const std::size_t i = span - Degree + j;
            const T hi = knots[i + Degree - r + 1], lo = knots[i];
            const T denominator = hi - lo;
            // Every interval contains the selected nonempty knot span, so
            // validated knots guarantee a strictly positive denominator.
            const T alpha = denominator <= std::numeric_limits<T>::max()
                                ? (u - lo) / denominator
                                : (u / T(2) - lo / T(2)) / (hi / T(2) - lo / T(2));
            work[j] = lerp_finite(work[j - 1], work[j], alpha);
        }
    return work[Degree];
}
} // namespace detail

// Non-owning validated view. Control and knot arrays must remain alive and unchanged.
// Degree is compile-time bounded; evaluation uses O(Degree*N) stack space, O(Degree^2*N) work.
template <floating T, std::size_t N, std::size_t Degree>
    requires(Degree <= 32)
class bspline_view {
    std::span<const vec<T, N>> control_;
    std::span<const T> knots_;
    bspline_view(std::span<const vec<T, N>> control, std::span<const T> knots) noexcept
        : control_(control), knots_(knots) {}

  public:
    [[nodiscard]] static std::optional<bspline_view> create(std::span<const vec<T, N>> control,
                                                            std::span<const T> knots) noexcept {
        if (!detail::valid_knots<T, Degree>(knots, control.size()))
            return std::nullopt;
        for (const auto &p : control)
            if (!is_finite(p))
                return std::nullopt;
        return bspline_view(control, knots);
    }
    [[nodiscard]] T domain_min() const noexcept { return knots_[Degree]; }
    [[nodiscard]] T domain_max() const noexcept { return knots_[control_.size()]; }
    [[nodiscard]] std::optional<vec<T, N>> evaluate(T u) const noexcept {
        if (!is_finite(u) || u < domain_min() || u > domain_max())
            return std::nullopt;
        const auto span = detail::knot_span<T, Degree>(knots_, control_.size(), u);
        std::array<vec<T, N>, Degree + 1> work;
        for (std::size_t j = 0; j <= Degree; ++j)
            work[j] = control_[span - Degree + j];
        const auto result = detail::de_boor<T, N, Degree>(work, knots_, span, u);
        if (!is_finite(result))
            return std::nullopt;
        return result;
    }
    [[nodiscard]] std::optional<vec<T, N>> derivative(T u) const noexcept
        requires(Degree > 0)
    {
        if (!is_finite(u) || u < domain_min() || u > domain_max())
            return std::nullopt;
        const auto span = detail::knot_span<T, Degree>(knots_, control_.size(), u);
        std::array<vec<T, N>, Degree> work;
        for (std::size_t j = 0; j < Degree; ++j) {
            const std::size_t i = span - Degree + j;
            const T d = knots_[i + Degree + 1] - knots_[i + 1];
            if (d == T(0)) {
                work[j] = {};
                continue;
            }
            const T factor =
                is_finite(d)
                    ? T(Degree) / d
                    : (T(Degree) / (knots_[i + Degree + 1] / T(2) - knots_[i + 1] / T(2))) / T(2);
            work[j] = (control_[i + 1] - control_[i]) * factor;
            if (!is_finite(work[j])) {
                for (std::size_t k = 0; k < N; ++k) {
                    const T delta = control_[i + 1][k] - control_[i][k];
                    if (!is_finite(d)) {
                        const T half_width = knots_[i + Degree + 1] / T(2) - knots_[i + 1] / T(2);
                        const T half_delta = control_[i + 1][k] / T(2) - control_[i][k] / T(2);
                        work[j][k] = multiply_divide(half_delta, T(Degree), half_width);
                    } else if (!is_finite(delta)) {
                        const T half_delta = control_[i + 1][k] / T(2) - control_[i][k] / T(2);
                        work[j][k] = multiply_divide(half_delta, T(2 * Degree), d);
                    } else {
                        work[j][k] = multiply_divide(delta, T(Degree), d);
                    }
                }
            }
        }
        const auto result = detail::de_boor<T, N, Degree - 1>(
            work, knots_.subspan(1, knots_.size() - 2), span - 1, u);
        if (!is_finite(result))
            return std::nullopt;
        return result;
    }
};
template <floating T, std::size_t N, std::size_t Degree>
    requires(Degree <= 32)
class nurbs_view {
    std::span<const vec<T, N>> control_;
    std::span<const T> weights_, knots_;
    nurbs_view(std::span<const vec<T, N>> control, std::span<const T> weights,
               std::span<const T> knots) noexcept
        : control_(control), weights_(weights), knots_(knots) {}

  public:
    [[nodiscard]] static std::optional<nurbs_view> create(std::span<const vec<T, N>> control,
                                                          std::span<const T> weights,
                                                          std::span<const T> knots) noexcept {
        if (weights.size() != control.size() ||
            !detail::valid_knots<T, Degree>(knots, control.size()))
            return std::nullopt;
        for (std::size_t i = 0; i < control.size(); ++i)
            if (!is_finite(control[i]) || !is_finite(weights[i]) || weights[i] <= T(0))
                return std::nullopt;
        return nurbs_view(control, weights, knots);
    }
    [[nodiscard]] T domain_min() const noexcept { return knots_[Degree]; }
    [[nodiscard]] T domain_max() const noexcept { return knots_[control_.size()]; }
    [[nodiscard]] std::optional<vec<T, N>> evaluate(T u) const noexcept {
        if (!is_finite(u) || u < domain_min() || u > domain_max())
            return std::nullopt;
        const auto span = detail::knot_span<T, Degree>(knots_, control_.size(), u);
        std::array<vec<T, N + 1>, Degree + 1> work;
        T scale{};
        for (std::size_t j = 0; j <= Degree; ++j)
            scale = std::max(scale, weights_[span - Degree + j]);
        for (std::size_t j = 0; j <= Degree; ++j) {
            const std::size_t i = span - Degree + j;
            const T w = weights_[i] / scale;
            for (std::size_t k = 0; k < N; ++k)
                work[j][k] = control_[i][k] * w;
            work[j][N] = w;
        }
        const auto h = detail::de_boor<T, N + 1, Degree>(work, knots_, span, u);
        if (h[N] <= T(0))
            return std::nullopt;
        vec<T, N> result;
        for (std::size_t k = 0; k < N; ++k)
            result[k] = h[k] / h[N];
        if (!is_finite(result))
            return std::nullopt;
        return result;
    }
};

} // namespace chm
