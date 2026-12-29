#pragma once

#include <chmath/vector/vector.hpp>
#include <cstring>
#include <span>
#include <utility>

namespace chm {

namespace detail {
// At large dimensions, passing each intermediate vector by value can
// materialize several full copies. Keep the small, unrolled formulas below.
template <floating T, std::size_t N>
inline constexpr bool wide_curve = N >= 1536 / sizeof(T);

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
    constexpr T limit = std::numeric_limits<T>::max() / T(4);
    const bool interpolate = t >= T(0) && t < T(1);
    if constexpr (Count >= 25) {
        // Reject extrapolation before scanning long control rows.
        if (!interpolate)
            return false;
    }
    if constexpr (Count >= 5 && Count <= 33) {
        bool bounded = interpolate;
        for (const auto &point : points)
            for (T value : point.elements)
                bounded = bounded && value >= -limit && value <= limit;
        return bounded;
    } else if constexpr (Count > 33 && Count <= 1025) {
        // The factor-of-four margin covers rounding over up to 1024 levels.
        unsigned bounded = 1;
        for (const auto &point : points)
            for (T value : point.elements)
                bounded &= static_cast<unsigned>(value >= -limit && value <= limit);
        return bounded != 0;
    } else {
        return false;
    }
}
// On x86, use this reduction for short float curves and for long rows.
// Split benefits separately because it writes every de Casteljau triangle level.
template <floating T, std::size_t Count>
inline constexpr bool fast_bezier_reduction =
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    (std::same_as<T, float> && Count <= 9) || Count >= 25;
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

  private:
    static constexpr bool use_blocks = detail::wide_curve<T, N> && (Degree == 2 || Degree == 3) &&
                                       (std::same_as<T, float> || std::same_as<T, double>);

    // Coordinates are independent. Apply the same small de Casteljau reduction
    // to small groups. Explicit return types here and in the derivative
    // helper allow Clang to construct large results directly in the
    // caller's storage.
    template <bool Joint>
    [[nodiscard]] static constexpr std::conditional_t<Joint, curve_sample<T, N>, vec<T, N>>
    evaluate_blocks(const std::array<vec<T, N>, Degree + 1> &points, T t) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
        constexpr std::size_t width = Degree == 3 ? 2 : 16 / sizeof(T);
#else
        constexpr std::size_t width = 16 / sizeof(T);
#endif
        std::conditional_t<Joint, curve_sample<T, N>, vec<T, N>> result;
        for (std::size_t start = 0; start < N; start += width) {
            // Overlap the last block so every access stays within a point.
            const std::size_t base = std::min(start, N - width);
            bezier<T, width, Degree> block;
            for (std::size_t j = 0; j <= Degree; ++j)
                for (std::size_t i = 0; i < width; ++i)
                    block.control[j][i] = points[j][base + i];
            if constexpr (Joint) {
                const auto sample = block.evaluate_with_derivative(t);
                for (std::size_t i = 0; i < width; ++i) {
                    result.position[base + i] = sample.position[i];
                    result.derivative[base + i] = sample.derivative[i];
                }
            } else {
                const auto position = block.evaluate(t);
                for (std::size_t i = 0; i < width; ++i)
                    result[base + i] = position[i];
            }
        }
        return result;
    }

    [[nodiscard]] constexpr bezier<T, N, Degree - 1> derivative_components() const noexcept
        requires(Degree > 0)
    {
        bezier<T, N, Degree - 1> result;
        for (std::size_t i = 0; i < Degree; ++i)
            for (std::size_t j = 0; j < N; ++j)
                result.control[i][j] = (control[i + 1][j] - control[i][j]) * T(Degree);
        return result;
    }

  public:
    // Evaluation of an arbitrary control array of the same degree, without
    // materialising an intermediate bezier. Callers that already own the control
    // points (patches, derivative surfaces) skip one full copy of the row.
    [[nodiscard]] static constexpr vec<T, N>
    evaluate_control(const std::array<vec<T, N>, Degree + 1> &points, T t) noexcept {
        if constexpr (Degree >= 24) {
            if (t == T(1))
                return points[Degree];
        }
        if constexpr (use_blocks)
            return evaluate_blocks<false>(points, t);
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
            if constexpr (Degree >= 24) {
                if (t == T(1))
                    return {control[Degree], (control[Degree] - control[Degree - 1]) * T(Degree)};
            }
            if constexpr (use_blocks)
                return evaluate_blocks<true>(control, t);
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
        if constexpr (detail::wide_curve<T, N>)
            return derivative_components();
        bezier<T, N, Degree - 1> result;
        for (std::size_t i = 0; i < Degree; ++i)
            result.control[i] = (control[i + 1] - control[i]) * T(Degree);
        return result;
    }
    [[nodiscard]] constexpr std::pair<bezier, bezier> split(T t) const noexcept {
        // Each reduction leaves its last point in its final position on the
        // right half. Only the first point needs copying to the left half.
        std::pair<bezier, bezier> result{bezier{}, *this};
        auto &left = result.first;
        auto &work = result.second.control;
        if constexpr (Degree >= 24) {
            if (t == T(1)) {
                left = *this;
                work.fill(control[Degree]);
                return result;
            }
        }
        const bool bounded = detail::bounded_bezier(control, t);
        left.control[0] = work[0];
        for (std::size_t k = Degree; k > 0; --k) {
            if constexpr (Degree <= 3 && detail::wide_curve<T, N>) {
                for (std::size_t i = 0; i < k; ++i)
                    for (std::size_t j = 0; j < N; ++j)
                        work[i][j] = detail::lerp_finite(work[i][j], work[i + 1][j], t);
            } else if constexpr (Degree <= 3) {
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
        }
        return result;
    }
};
namespace detail {
// Evaluate both cubic interpolants without materializing the tangent vectors.
template <floating T, std::size_t N, class TangentA, class TangentB>
[[nodiscard]] constexpr vec<T, N> hermite_components(const vec<T, N> &a, const vec<T, N> &b,
                                                    TangentA tangent_a, TangentB tangent_b,
                                                    T t) noexcept {
    const T t2 = t * t, t3 = t2 * t;
    const T w0 = T(2) * t3 - T(3) * t2 + T(1), w1 = t3 - T(2) * t2 + t;
    const T w2 = -T(2) * t3 + T(3) * t2, w3 = t3 - t2;
    vec<T, N> result;
    for (std::size_t i = 0; i < N; ++i) {
        const T p = a[i] * w0, q = tangent_a(i) * w1;
        const T r = b[i] * w2, z = tangent_b(i) * w3;
        result[i] = p + q + r + z;
    }
    return result;
}
} // namespace detail
template <floating T, std::size_t N>
[[nodiscard]] constexpr vec<T, N> hermite(const vec<T, N> &a, const vec<T, N> &tangent_a,
                                          const vec<T, N> &b, const vec<T, N> &tangent_b,
                                          T t) noexcept {
    if constexpr (detail::wide_curve<T, N>)
        return detail::hermite_components(
            a, b, [&](std::size_t i) { return tangent_a[i]; },
            [&](std::size_t i) { return tangent_b[i]; }, t);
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
    if constexpr (detail::wide_curve<T, N>)
        return detail::hermite_components(
            p1, p2, [&](std::size_t i) { return (p2[i] - p0[i]) * s; },
            [&](std::size_t i) { return (p3[i] - p1[i]) * s; }, t);
    return hermite(p1, (p2 - p0) * s, p2, (p3 - p1) * s, t);
}
template <floating T, std::size_t N, std::size_t UDegree, std::size_t VDegree> struct bezier_patch {
    std::array<std::array<vec<T, N>, UDegree + 1>, VDegree + 1> control{}; // [v][u]
    [[nodiscard]] constexpr vec<T, N> evaluate(T u, T v) const noexcept {
        bezier<T, N, VDegree> along_v;
        const std::size_t first = (VDegree >= 32 || UDegree >= 32) && v == T(1) ? VDegree : 0;
        for (std::size_t j = first; j <= VDegree; ++j)
            along_v.control[j] = bezier<T, N, UDegree>::evaluate_control(control[j], u);
        return finish(along_v, v);
    }
    [[nodiscard]] constexpr vec<T, N> derivative_u(T u, T v) const noexcept
        requires(UDegree > 0)
    {
        bezier<T, N, VDegree> along_v;
        const std::size_t first = (VDegree >= 32 || UDegree >= 32) && v == T(1) ? VDegree : 0;
        for (std::size_t j = first; j <= VDegree; ++j) {
            if constexpr (UDegree >= 32) {
                // Form the derivative directly in its reduction workspace.
                const auto &source = control[j];
                if (u == T(1)) {
                    along_v.control[j] = (source.back() - source[UDegree - 1]) * T(UDegree);
                    continue;
                }
                std::array<vec<T, N>, UDegree> row;
                for (std::size_t i = 0; i < UDegree; ++i)
                    row[i] = (source[i + 1] - source[i]) * T(UDegree);
                detail::reduce_bezier<0>(row, u);
                along_v.control[j] = row.front();
            } else {
                along_v.control[j] = bezier<T, N, UDegree>{control[j]}.derivative().evaluate(u);
            }
        }
        return finish(along_v, v);
    }
    [[nodiscard]] constexpr vec<T, N> derivative_v(T u, T v) const noexcept
        requires(VDegree > 0)
    {
        if constexpr (VDegree >= 32) {
            using row = bezier<T, N, UDegree>;
            if (v == T(1))
                return (row::evaluate_control(control.back(), u) -
                        row::evaluate_control(control[VDegree - 1], u)) * T(VDegree);
            // Only adjacent row values are needed to form each derivative.
            std::array<vec<T, N>, VDegree> work;
            auto prev = row::evaluate_control(control.front(), u);
            for (std::size_t j = 0; j < VDegree; ++j) {
                const auto next = row::evaluate_control(control[j + 1], u);
                work[j] = (next - prev) * T(VDegree);
                prev = next;
            }
            detail::reduce_bezier<0>(work, v);
            return work.front();
        } else {
            bezier<T, N, VDegree> along_v;
            for (std::size_t j = 0; j <= VDegree; ++j)
                along_v.control[j] = bezier<T, N, UDegree>::evaluate_control(control[j], u);
            return along_v.derivative().evaluate(v);
        }
    }

  private:
    [[nodiscard]] static constexpr vec<T, N> finish(bezier<T, N, VDegree> &along_v, T v) noexcept {
        if constexpr (VDegree >= 32 || UDegree >= 32) {
            if (v == T(1))
                return along_v.control.back();
            // Reduce the owned column without a second copy.
            detail::reduce_bezier<0>(along_v.control, v);
            return along_v.control.front();
        } else {
            return along_v.evaluate(v);
        }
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

// Fixed-size copies expose contiguous coordinates without indexing across vec objects.
// Reduce independent validity checks within each block and keep early rejection at the front.
template <bool Weighted, floating T>
[[nodiscard]] bool valid_spline_controls(std::span<const vec<T, 3>> control,
                                         std::span<const T> weights = {}) noexcept {
    const T max = std::numeric_limits<T>::max();
    const auto valid_weight = [&](std::size_t i) {
        if constexpr (Weighted)
            return weights[i] > T(0) && weights[i] <= max;
        else
            return true;
    };
    std::size_t i = 0;
    for (; i < 4; ++i)
        if (!is_finite(control[i]) || !valid_weight(i))
            return false;
    constexpr std::size_t block = 8;
    for (; control.size() - i >= block; i += block) {
        std::array<T, 3 * block> coordinates;
        std::memcpy(coordinates.data(), control.data() + i, coordinates.size() * sizeof(T));
        unsigned valid = 1;
        for (T value : coordinates)
            valid &= static_cast<unsigned>(std::abs(value) <= max);
        if constexpr (Weighted)
            for (std::size_t j = 0; j < block; ++j)
                valid &= static_cast<unsigned>(weights[i + j] > T(0)) &
                         static_cast<unsigned>(weights[i + j] <= max);
        if (!valid)
            return false;
    }
    for (; i < control.size(); ++i)
        if (!is_finite(control[i]) || !valid_weight(i))
            return false;
    return true;
}

template <floating T, std::size_t N>
inline constexpr bool packed_spline_controls =
    N == 3 && (std::same_as<T, float> || std::same_as<T, double>) &&
    sizeof(vec<T, N>) == 3 * sizeof(T);

template <floating T, std::size_t Degree>
[[nodiscard]] std::size_t knot_span(std::span<const T> knots, std::size_t count, T u) noexcept {
    // The validated domain endpoints bracket u. Search only interior knots;
    // a single span has an empty search range, including at its right endpoint.
#if defined(__aarch64__) || defined(_M_ARM64)
    if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
        std::size_t length = count - Degree;
        if (length == 1)
            return Degree;
        if (u != knots[count]) {
            // Start at a knot known to be at or below u. Use the same remaining
            // length in either half so only the base depends on the comparison.
            std::size_t last = Degree;
            do {
                const auto step = length / 2;
                const auto mid = last + step;
                if (knots[mid] <= u)
                    last = mid;
                length -= step;
            } while (length > 1);
            return last;
        }
    }
#endif
    const auto first = knots.begin() + Degree + 1;
    const auto last = knots.begin() + static_cast<std::ptrdiff_t>(count);
    const auto next = u == knots[count] ? std::lower_bound(first, last, u)
                                        : std::upper_bound(first, last, u);
    return static_cast<std::size_t>(next - knots.begin()) - 1;
}
// Keep the checked interpolation for x86 doubles. Their reduction
// throughput is sensitive to the layout of the inlined loop.
template <floating T, std::size_t Degree>
inline constexpr bool fast_de_boor_reduction =
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    std::same_as<T, float> &&
#endif
    Degree >= 4;

template <floating T, std::size_t N, std::size_t Degree>
[[nodiscard]] vec<T, N> de_boor(std::array<vec<T, N>, Degree + 1> &work, std::span<const T> knots,
                                std::size_t span, T u) noexcept {
    if constexpr (Degree > 0) {
        // Every interpolation interval contains the selected nonempty span.
        // If all right ends equal u, every alpha is one, even for wide knots.
        if constexpr (Degree >= 3) {
            if (u == knots[span + Degree])
                return work.back();
        }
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
    if constexpr (fast_de_boor_reduction<T, Degree>) {
        // Bound every difference once before the quadratic reduction. Leave
        // headroom for rounding over at most 32 convex interpolation levels.
        constexpr T max = std::numeric_limits<T>::max();
        // Short-circuit on narrow points. Independent checks on wider
        // points also let the compiler reduce packed coordinates together.
        unsigned bounded = knots[span + Degree] - knots[span - Degree + 1] <= max;
        for (const auto &point : work)
            for (T value : point.elements)
                if constexpr (N < 4)
                    bounded = bounded && std::abs(value) <= max / T(4);
                else
                    bounded &= static_cast<unsigned>(std::abs(value) <= max / T(4));
        if (bounded) {
            for (std::size_t r = 1; r <= Degree; ++r)
                for (std::size_t j = Degree; j >= r; --j) {
                    const std::size_t i = span - Degree + j;
                    const T hi = knots[i + Degree - r + 1], lo = knots[i];
                    const T alpha = (u - lo) / (hi - lo);
                    if (alpha == T(1))
                        continue; // Preserve the endpoint even if the ratio rounded up.
                    for (std::size_t k = 0; k < N; ++k) {
                        const T a = work[j - 1][k];
                        work[j][k] = a + alpha * (work[j][k] - a);
                    }
                }
            return work[Degree];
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

// The regular reduction already vectorizes well for moderate working sets.
// Tile wide points when it would otherwise copy long vectors at every step
// or revisit a workspace larger than the data cache.
template <floating T, std::size_t N, std::size_t Degree>
inline constexpr bool tiled_spline =
    Degree >= 2 && wide_curve<T, N> && (std::same_as<T, float> || std::same_as<T, double>) &&
    (!fast_de_boor_reduction<T, Degree> ||
     (N >= 16384 / sizeof(T) && (Degree + 1) * N >= 196608 / sizeof(T)));

// All coordinates share the same triangular sequence of de Boor factors.
// Reduce the homogeneous weight once, independently of the coordinate tiles.
template <bool Rational, floating T, std::size_t N, std::size_t Degree, class Load>
[[nodiscard]] inline std::optional<vec<T, N>>
spline_tiles(Load load, std::span<const T> knots, std::size_t span, T u,
             std::span<const T> weights = {}) noexcept {
    constexpr std::size_t width = 32;
    static_assert(N >= width && Degree >= 2);
    std::optional<vec<T, N>> result;
    auto &value = result.emplace();
    T scale{};
    if constexpr (Rational)
        for (std::size_t j = 0; j <= Degree; ++j)
            scale = std::max(scale, weights[span - Degree + j]);
    if (u == knots[span + Degree]) {
        load(span, 0, value.data(), N);
        if constexpr (Rational) {
            const T w = weights[span] / scale;
            if (w <= T(0)) {
                result.reset();
                return result;
            }
            for (std::size_t k = 0; k < N; ++k)
                value[k] = (value[k] * w) / w;
        }
        if (!is_finite(value))
            result.reset();
        return result;
    }
    std::array<T, Degree * (Degree + 1) / 2> alpha;
    std::size_t count = 0;
    for (std::size_t r = 1; r <= Degree; ++r)
        for (std::size_t j = Degree; j >= r; --j) {
            const std::size_t i = span - Degree + j;
            const T hi = knots[i + Degree - r + 1], lo = knots[i];
            const T d = hi - lo;
            alpha[count++] = d <= std::numeric_limits<T>::max()
                                 ? (u - lo) / d
                                 : (u / T(2) - lo / T(2)) / (hi / T(2) - lo / T(2));
        }

    std::array<T, Degree + 1> normalized;
    T weight{};
    if constexpr (Rational) {
        for (std::size_t j = 0; j <= Degree; ++j)
            normalized[j] = weights[span - Degree + j] / scale;
        auto temp = normalized;
        std::size_t index = 0;
        for (std::size_t r = 1; r <= Degree; ++r)
            for (std::size_t j = Degree; j >= r; --j)
                temp[j] = lerp_finite(temp[j - 1], temp[j], alpha[index++]);
        weight = temp[Degree];
        if (weight <= T(0)) {
            result.reset();
            return result;
        }
    }

    for (std::size_t base = 0; base < N; base += width) {
        // Overlap the final tile so every load and store stays in bounds.
        const auto offset = std::min(base, N - width);
        std::array<std::array<T, width>, Degree + 1> work;
        unsigned bounded = 1;
        for (std::size_t j = 0; j <= Degree; ++j) {
            load(span - Degree + j, offset, work[j].data(), width);
            for (std::size_t k = 0; k < width; ++k) {
                T &v = work[j][k];
                bounded &= static_cast<unsigned>(std::abs(v) <= std::numeric_limits<T>::max() / T(4));
                if constexpr (Rational)
                    v *= normalized[j];
            }
        }
        std::size_t index = 0;
        if (bounded) {
            for (std::size_t r = 1; r <= Degree; ++r)
                for (std::size_t j = Degree; j >= r; --j) {
                    const T t = alpha[index++];
                    if (t == T(1))
                        continue;
                    for (std::size_t k = 0; k < width; ++k) {
                        const T a = work[j - 1][k];
                        work[j][k] = a + t * (work[j][k] - a);
                    }
                }
        } else {
            for (std::size_t r = 1; r <= Degree; ++r)
                for (std::size_t j = Degree; j >= r; --j) {
                    const T t = alpha[index++];
                    for (std::size_t k = 0; k < width; ++k)
                        work[j][k] = lerp_finite(work[j - 1][k], work[j][k], t);
                }
        }
        for (std::size_t k = 0; k < width; ++k)
            value[offset + k] = Rational ? work[Degree][k] / weight : work[Degree][k];
    }
    if (!is_finite(value))
        result.reset();
    return result;
}

// A nonfinite slope in any coordinate triggers rescaling of the whole row.
// Decide once per row so overlapping tiles agree with the full-vector path.
template <floating T, std::size_t N, std::size_t Degree>
[[nodiscard]] inline std::optional<vec<T, N>>
spline_derivative_tiles(std::span<const vec<T, N>> control, std::span<const T> knots,
                        std::size_t span, T u) noexcept {
    std::array<T, Degree> factors;
    std::array<bool, Degree> rescale;
    const auto first = span - Degree;
    // The reduced spline uses only its last row at a clamped right endpoint.
    const std::size_t start = u == knots[span + Degree - 1] ? Degree - 1 : 0;
    for (std::size_t j = start; j < Degree; ++j) {
        const auto i = first + j;
        // Every such interval contains the nonempty span, hence d > 0.
        const T lo = knots[i + 1], hi = knots[i + Degree + 1], d = hi - lo;
        const T factor = is_finite(d) ? T(Degree) / d
                                      : (T(Degree) / (hi / T(2) - lo / T(2))) / T(2);
        factors[j] = factor;
        unsigned valid = 1;
        for (std::size_t k = 0; k < N; ++k)
            valid &= static_cast<unsigned>(is_finite((control[i + 1][k] - control[i][k]) * factor));
        rescale[j] = !valid;
    }
    auto load = [&](std::size_t i, std::size_t offset, T *dst, std::size_t count) {
        const auto j = i - first;
        const auto *a = control[i].data() + offset;
        const auto *b = control[i + 1].data() + offset;
        if (!rescale[j]) {
            for (std::size_t k = 0; k < count; ++k)
                dst[k] = (b[k] - a[k]) * factors[j];
            return;
        }
        const T lo = knots[i + 1], hi = knots[i + Degree + 1], d = hi - lo;
        for (std::size_t k = 0; k < count; ++k) {
            if (!is_finite(d))
                dst[k] = multiply_divide(b[k] / T(2) - a[k] / T(2), T(Degree), hi / T(2) - lo / T(2));
            else if (!is_finite(b[k] - a[k]))
                dst[k] = multiply_divide(b[k] / T(2) - a[k] / T(2), T(2 * Degree), d);
            else
                dst[k] = multiply_divide(b[k] - a[k], T(Degree), d);
        }
    };
    return spline_tiles<false, T, N, Degree - 1>(load, knots.subspan(1, knots.size() - 2),
                                                span - 1, u);
}
} // namespace detail

// Non-owning validated view. Control and knot arrays must remain alive and unchanged.
// At most O(Degree*N) scratch space and O(Degree^2*N) work. Tiled evaluations
// use O(Degree^2 + Degree*32) scratch space, independent of the point dimension.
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
        if constexpr (detail::packed_spline_controls<T, N>) {
            if (control.size() >= 32) {
                if (!detail::valid_spline_controls<false>(control))
                    return std::nullopt;
                return bspline_view(control, knots);
            }
        }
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
        if constexpr (Degree == 0 && std::same_as<T, float>)
            if (control_.size() == 1)
                return control_.front();
        const auto span = detail::knot_span<T, Degree>(knots_, control_.size(), u);
        if constexpr (Degree == 0 && std::same_as<T, float>)
            return control_[span];
        if constexpr (detail::tiled_spline<T, N, Degree>)
            return detail::spline_tiles<false, T, N, Degree>(
                [&](std::size_t i, std::size_t k, T *dst, std::size_t count) {
                    std::copy_n(control_[i].data() + k, count, dst);
                }, knots_, span, u);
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
        if constexpr (detail::tiled_spline<T, N, Degree - 1>)
            return detail::spline_derivative_tiles<T, N, Degree>(control_, knots_, span, u);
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
        if constexpr (detail::packed_spline_controls<T, N>) {
            if (control.size() >= 32) {
                if (!detail::valid_spline_controls<true>(control, weights))
                    return std::nullopt;
                return nurbs_view(control, weights, knots);
            }
        }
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
        if constexpr (Degree == 0 && std::same_as<T, float>)
            if (control_.size() == 1)
                return control_.front();
        const auto span = detail::knot_span<T, Degree>(knots_, control_.size(), u);
        // For one active control point, its validated positive weight cancels.
        if constexpr (Degree == 0 && std::same_as<T, float>)
            return control_[span];
        if constexpr (detail::tiled_spline<T, N, Degree>)
            return detail::spline_tiles<true, T, N, Degree>(
                [&](std::size_t i, std::size_t k, T *dst, std::size_t count) {
                    std::copy_n(control_[i].data() + k, count, dst);
                }, knots_, span, u, weights_);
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
