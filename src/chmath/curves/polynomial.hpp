#pragma once
#include <chmath/curves/curves.hpp>

namespace chm {
// Reusable power-basis cubic. Factory rejects unrepresentable coefficients;
// evaluation is the fast Horner form, requiring representable intermediates.
template <floating T, std::size_t N> struct cubic_polynomial {
    std::array<vec<T, N>, 4> coefficients{}; // constant through cubic
    [[nodiscard]] static constexpr std::optional<cubic_polynomial>
    from_bezier(const bezier<T, N, 3> &b) noexcept {
        for (const auto &p : b.control)
            if (!is_finite(p))
                return std::nullopt;
        if constexpr (detail::wide_curve<T, N>) {
            std::optional<cubic_polynomial> result;
            auto &c = result.emplace().coefficients;
            for (std::size_t i = 0; i < N; ++i) {
                c[0][i] = b.control[0][i];
                c[1][i] = (b.control[1][i] - b.control[0][i]) * T(3);
                const T delta = (b.control[2][i] - b.control[1][i]) * T(3);
                c[2][i] = delta - c[1][i];
                c[3][i] = b.control[3][i] - c[0][i] - c[1][i] - c[2][i];
            }
            if (!is_finite(c[1]) || !is_finite(c[2]) || !is_finite(c[3]))
                result.reset();
            return result;
        }
        cubic_polynomial c;
        c.coefficients[0] = b.control[0];
        c.coefficients[1] = (b.control[1] - b.control[0]) * T(3);
        c.coefficients[2] = (b.control[2] - b.control[1]) * T(3) - c.coefficients[1];
        c.coefficients[3] = b.control[3] - b.control[0] - c.coefficients[1] - c.coefficients[2];
        for (const auto &v : c.coefficients)
            if (!is_finite(v))
                return std::nullopt;
        return c;
    }
    [[nodiscard]] constexpr vec<T, N> evaluate(T t) const noexcept {
        if constexpr (detail::wide_curve<T, N>) {
            vec<T, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                const T a = coefficients[3][i] * t;
                const T b = (a + coefficients[2][i]) * t;
                const T c = (b + coefficients[1][i]) * t;
                result[i] = c + coefficients[0][i];
            }
            return result;
        }
        return ((coefficients[3] * t + coefficients[2]) * t + coefficients[1]) * t +
               coefficients[0];
    }
    [[nodiscard]] constexpr vec<T, N> derivative(T t) const noexcept {
        if constexpr (detail::wide_curve<T, N>) {
            vec<T, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                const T a = coefficients[3][i] * (T(3) * t);
                const T b = coefficients[2][i] * T(2);
                const T c = (a + b) * t;
                result[i] = c + coefficients[1][i];
            }
            return result;
        }
        return (coefficients[3] * (T(3) * t) + coefficients[2] * T(2)) * t + coefficients[1];
    }
    [[nodiscard]] constexpr vec<T, N> second_derivative(T t) const noexcept {
        if constexpr (detail::wide_curve<T, N>) {
            vec<T, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                const T a = coefficients[3][i] * (T(6) * t);
                const T b = coefficients[2][i] * T(2);
                result[i] = a + b;
            }
            return result;
        }
        return coefficients[3] * (T(6) * t) + coefficients[2] * T(2);
    }
    [[nodiscard]] constexpr curve_sample<T, N> evaluate_with_derivative(T t) const noexcept {
        if constexpr (detail::wide_curve<T, N>) {
            curve_sample<T, N> result;
            for (std::size_t i = 0; i < N; ++i) {
                const T a = coefficients[3][i] * t;
                const T q = a + coefficients[2][i];
                const T b = q * t;
                const T r = b + coefficients[1][i];
                const T c = r * t;
                const T d = (q + a) * t;
                result.position[i] = c + coefficients[0][i];
                result.derivative[i] = r + d;
            }
            return result;
        }
        const auto q = coefficients[3] * t + coefficients[2];
        const auto r = q * t + coefficients[1];
        return {r * t + coefficients[0], r + (q + coefficients[3] * t) * t};
    }
};
} // namespace chm
