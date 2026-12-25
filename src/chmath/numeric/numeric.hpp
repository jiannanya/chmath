#pragma once

#include <array>
#include <bit>
#include <chmath/core/scalar.hpp>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>

namespace chm {

template <floating T> struct quadratic_roots {
    std::array<T, 2> values{}; // Ascending, distinct real roots.
    std::size_t count{};
    bool all_reals = false;
};
namespace detail {
template <bool FiniteCoefficients, floating T>
[[nodiscard]] inline std::optional<quadratic_roots<T>> solve_quadratic_impl(T a, T b, T c) noexcept {
    if constexpr (!FiniteCoefficients)
        if (!is_finite(a) || !is_finite(b) || !is_finite(c))
            return std::nullopt;
    quadratic_roots<T> r;
    if (a == T(0)) {
#if defined(__x86_64__) || defined(_M_X64)
        if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
            // Direct construction shortens the linear and constant return paths.
            if (b == T(0))
                return quadratic_roots<T>{{}, 0, c == T(0)};
            const T root = -c / b;
            if (!is_finite(root))
                return std::nullopt;
            return quadratic_roots<T>{{root, T(0)}, 1};
        } else
#endif
        {
            if (b == T(0)) {
                r.all_reals = c == T(0);
                return r;
            }
            r.values[0] = -c / b;
            r.count = 1;
            if (!is_finite(r.values[0]))
                return std::nullopt;
            return r;
        }
    }
    const T scale = std::max({std::abs(a), std::abs(b), std::abs(c)});
    a /= scale;
    b /= scale;
    c /= scale;
    // Scaling can erase a coefficient outside T's dynamic range; do not divide by zero.
    if (a == T(0))
        return std::nullopt;
    const T bb = b * b;
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__FMA__) && !defined(__AVX2__)
    const T a4 = -T(4) * a;
    T d;
    if constexpr (FiniteCoefficients && std::same_as<T, float>) {
        // A double holds each float product exactly. Round the two terms
        // separately, as in the two float FMAs. Use the FMAs near underflow
        // and at float midpoints where rounding via double can change a tie.
        constexpr auto midpoint = std::uint64_t{1} << 28;
        const double sum = static_cast<double>(a4) * c + bb;
        const auto bits = std::bit_cast<std::uint64_t>(sum);
        if (std::abs(sum) >= std::numeric_limits<float>::min() &&
            (bits & (2 * midpoint - 1)) != midpoint &&
            (bb == 0 || bb >= std::numeric_limits<float>::min())) {
            const double exact_square = static_cast<double>(b) * b;
            d = static_cast<float>(sum) + static_cast<float>(exact_square - bb);
        } else {
            d = std::fma(a4, c, bb) + std::fma(b, b, -bb);
        }
    } else {
        d = std::fma(a4, c, bb) + std::fma(b, b, -bb);
    }
#else
    const T d = std::fma(-T(4) * a, c, bb) + std::fma(b, b, -bb);
#endif
    if (d < T(0))
        return r;
    if (d == T(0)) {
        r.values[0] = -b / (T(2) * a);
        r.count = 1;
    } else {
        const T q = -T(0.5) * (b + std::copysign(std::sqrt(d), b));
        r.values = {q / a, c / q};
        r.count = 2;
        if (r.values[0] > r.values[1])
            std::swap(r.values[0], r.values[1]);
    }
    for (std::size_t i = 0; i < r.count; ++i)
        if (!is_finite(r.values[i]))
            return std::nullopt;
    return r;
}
} // namespace detail
template <floating T>
[[nodiscard]] inline std::optional<quadratic_roots<T>> solve_quadratic(T a, T b, T c) noexcept {
    return detail::solve_quadratic_impl<false>(a, b, c);
}
// Coefficients are ordered from constant term to highest degree; empty polynomial = 0.
template <floating T>
[[nodiscard]] constexpr T evaluate_polynomial(std::span<const T> coefficients, T x) noexcept {
    T r{};
    for (std::size_t i = coefficients.size(); i-- > 0;)
        r = r * x + coefficients[i];
    return r;
}
template <floating T> struct root_result {
    T value{}, residual{};
    std::size_t iterations{};
    bool converged = false;
};
template <floating T, class F>
[[nodiscard]] std::optional<root_result<T>> bisect(F &&f, T lo, T hi, T x_tolerance = epsilon<T>,
                                                   T f_tolerance = epsilon<T>,
                                                   std::size_t max_iterations = 128) {
    if (!is_finite(lo) || !is_finite(hi) || lo > hi || !is_finite(x_tolerance) ||
        !is_finite(f_tolerance) || x_tolerance < T(0) || f_tolerance < T(0))
        return std::nullopt;
    T fl = f(lo), fh = f(hi);
    if (!is_finite(fl) || !is_finite(fh))
        return std::nullopt;
    if (std::abs(fl) <= f_tolerance)
        return root_result<T>{lo, fl, 0, true};
    if (std::abs(fh) <= f_tolerance)
        return root_result<T>{hi, fh, 0, true};
    if (std::signbit(fl) == std::signbit(fh))
        return std::nullopt;
    root_result<T> r{lo, fl, 0, false};
    for (std::size_t i = 0; i < max_iterations; ++i) {
        const T mid = std::midpoint(lo, hi), fm = f(mid);
        if (!is_finite(fm))
            return std::nullopt;
        r = {mid, fm, i + 1, false};
        if (std::abs(fm) <= f_tolerance || std::abs(hi / T(2) - lo / T(2)) <= x_tolerance ||
            mid == lo || mid == hi) {
            r.converged = true;
            return r;
        }
        if (std::signbit(fl) == std::signbit(fm)) {
            lo = mid;
            fl = fm;
        } else {
            hi = mid;
        }
    }
    return r;
}

template <floating T> struct integration_result {
    T value{}, estimated_error{};
    std::size_t evaluations{};
    bool converged = true;
};
namespace detail {
template <floating T> T scaled_simpson_panel(T width, T a, T b, T fa, T fm, T fb) noexcept {
    const T scale = std::max({std::abs(fa), std::abs(fm), std::abs(fb)});
    if (scale == T(0))
        return T(0);
    const T average = ((fa / scale) + T(4) * (fm / scale) + (fb / scale)) / T(6);
    const bool wide = !is_finite(width);
    int ew{}, es{}, ef{};
    const T mw = std::frexp(wide ? b / T(2) - a / T(2) : width, &ew);
    const T ms = std::frexp(scale, &es), mf = std::frexp(average, &ef);
    return std::ldexp(mw * ms * mf, ew + es + ef + (wide ? 1 : 0));
}
// Keep the usual short expression on ordinary ranges; scale exponents only when
// an intermediate overflows or erases a nonzero integral through underflow.
template <floating T> T simpson_panel(T a, T b, T fa, T fm, T fb) noexcept {
    const T width = b - a, sum = fa + T(4) * fm + fb;
    const T ordinary = (width / T(6)) * sum;
    if (is_finite(ordinary) && (ordinary != T(0) || sum == T(0)))
        return ordinary;
    return scaled_simpson_panel(width, a, b, fa, fm, fb);
}
template <bool Initial = false, floating T, class F>
bool simpson_recurse(F &f, T a, T m, T b, T fa, T fm, T fb, T whole, T tol, unsigned depth,
                     std::size_t budget, integration_result<T> &r) {
    // Traverse left before right, retaining only the right child's new
    // samples. Its left endpoint is the end of the completed subtree.
    // Defer one right child per frame. Only a second left descent needs
    // another frame, and the rightmost descent uses constant space.
    struct deferred {
        T mid, end, fmid, fend, area, tolerance;
        unsigned remaining;
    } pending;
    bool has_pending = false;
    constexpr T limit = std::numeric_limits<T>::max() / T(2);
    const bool ordinary = a >= -limit && b <= limit;
    for (;;) {
        const T l = ordinary ? (a + m) / T(2) : std::midpoint(a, m);
        const T h = ordinary ? (m + b) / T(2) : std::midpoint(m, b);
        if (depth == 0 || r.evaluations > budget - 2 || l == a || h == b) {
            r.value += whole;
            r.estimated_error = std::numeric_limits<T>::infinity();
            r.converged = false;
        } else {
            const T fl = f(l), fh = f(h);
            r.evaluations += 2;
            if (!is_finite(fl) || !is_finite(fh))
                return false;
            const T left = simpson_panel(a, m, fa, fl, fm);
            const T right = simpson_panel(m, b, fm, fh, fb);
            const T delta = left + right - whole;
            if (!is_finite(left) || !is_finite(right) || !is_finite(delta))
                return false;
            if (std::abs(delta) > T(15) * tol) {
                tol /= T(2);
                --depth;
                // Keep the first panel free of traversal state when five
                // evaluations suffice. Only its children need the loop.
                if (Initial || has_pending) {
                    if (!simpson_recurse(f, a, l, m, fa, fl, fm, left, tol, depth, budget, r))
                        return false;
                    if constexpr (Initial) {
                        if (r.evaluations > budget - 2) {
                            r.value += right;
                            r.estimated_error = std::numeric_limits<T>::infinity();
                            r.converged = false;
                            return true;
                        }
                        return simpson_recurse(f, m, h, b, fm, fh, fb, right, tol, depth, budget, r);
                    }
                    a = m;
                    m = h;
                    fa = fm;
                    fm = fh;
                    whole = right;
                } else {
                    pending = {h, b, fh, fb, right, tol, depth};
                    has_pending = true;
                    b = m;
                    m = l;
                    fb = fm;
                    fm = fl;
                    whole = left;
                }
                continue;
            }
            r.value += left + right + delta / T(15);
            r.estimated_error += std::abs(delta) / T(15);
        }
        if (!has_pending)
            return true;
        has_pending = false;
        a = b;
        fa = fb;
        b = pending.end;
        m = pending.mid;
        fb = pending.fend;
        fm = pending.fmid;
        tol = pending.tolerance;
        whole = pending.area;
        depth = pending.remaining;
    }
}
} // namespace detail
// Bounded stack and evaluation budget; error is an estimate, not a rigorous interval bound.
template <floating T, class F>
[[nodiscard]] std::optional<integration_result<T>>
integrate(F &&f, T a, T b, T absolute_tolerance = epsilon<T>, unsigned max_depth = 20,
          std::size_t max_evaluations = 100001) {
    if (!is_finite(a) || !is_finite(b) || !is_finite(absolute_tolerance) ||
        absolute_tolerance <= T(0) || max_depth > 32 || max_evaluations < 3)
        return std::nullopt;
    integration_result<T> r;
    if (a == b)
        return r;
    const bool reversed = a > b;
    if (reversed)
        std::swap(a, b);
    const T fa = f(a), m = std::midpoint(a, b), fm = f(T(m)), fb = f(b);
    if (!is_finite(fa) || !is_finite(fm) || !is_finite(fb))
        return std::nullopt;
    r.evaluations = 3;
    const T whole = detail::simpson_panel(a, b, fa, fm, fb);
    if (!is_finite(whole) ||
        !detail::simpson_recurse<true>(f, a, m, b, fa, fm, fb, whole, absolute_tolerance, max_depth,
                                 max_evaluations, r) ||
        !is_finite(r.value))
        return std::nullopt;
    if (reversed)
        r.value = -r.value;
    return r;
}

// Compensated summation for CAD measurements and reductions.
template <floating T> class compensated_sum {
    T sum_{}, correction_{};

  public:
    constexpr void add(T x) noexcept {
        const T next = sum_ + x;
        correction_ += std::abs(sum_) >= std::abs(x) ? (sum_ - next) + x : (x - next) + sum_;
        sum_ = next;
    }
    [[nodiscard]] constexpr T value() const noexcept { return sum_ + correction_; }
    constexpr void reset() noexcept { sum_ = correction_ = T(0); }
};

} // namespace chm
