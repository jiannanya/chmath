#include <atomic>
#include <charconv>
#include <chmath/chmath.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#if defined(_MSC_VER)
#define CH_ITER_NOINLINE __declspec(noinline)
#else
#define CH_ITER_NOINLINE __attribute__((noinline))
#endif
using namespace chm;
namespace {
std::string_view filter;
template <class F> CH_ITER_NOINLINE double invoke(F &f) { return f(); }
template <class F>
void measure(const std::string &name, std::size_t count, F work, double &checksum) {
    if (!filter.empty() && name.find(filter) == std::string::npos)
        return;
    for (int i = 0; i < 3; ++i)
        checksum += invoke(work);
    std::array<double, 9> times;
    for (double &time : times) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 12; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
            checksum += invoke(work);
        }
        time = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
                   .count() / double(count * 12);
    }
    std::sort(times.begin(), times.end());
    std::printf("%-36s %12.3f ns/item  min=%12.3f max=%12.3f\n", name.c_str(), times[4],
                times[0], times[8]);
}
template <floating T, std::size_t N>
void matrix_cases(std::size_t count, double &checksum) {
    const std::string suffix = (std::same_as<T, float> ? " float " : " double ") + std::to_string(N);
    std::vector<mat<T, N, N>> a(count), rhs(count), output(count);
    std::vector<lu_factorization<T, N>> lu(count);
    std::vector<vec<T, N>> vector_rhs(count), vector_output(count);
    std::vector<symmetric_eigen_result<T, N>> eigen(count);
    std::mt19937 rng(20261201);
    std::uniform_real_distribution<T> sample(T(-1), T(1));
    for (std::size_t p = 0; p < count; ++p) {
        for (T &v : rhs[p].elements)
            v = sample(rng);
        a[p] = rhs[p] * transpose(rhs[p]) + mat<T, N, N>::identity() * T(N);
        const auto factor = factor_lu(a[p]);
        if (!factor)
            std::abort();
        lu[p] = *factor;
        vector_rhs[p] = rhs[p].column(0);
    }
    measure("matrix multiply" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            output[p] = a[p] * rhs[p];
        return double(output[count / 2](0, 0));
    }, checksum);
    if (filter.empty() || std::string("matrix multiply" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            for (std::size_t j = 0; j < N; ++j)
                for (std::size_t i = 0; i < N; ++i) {
                    T expected{};
                    for (std::size_t k = 0; k < N; ++k)
                        expected += a[p](i, k) * rhs[p](k, j);
                    if (!almost_equal(output[p](i, j), expected, T(2e-4), T(2e-4)))
                        std::abort();
                }
    measure("LU vector solve" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            vector_output[p] = lu[p].solve(vector_rhs[p]);
        return double(vector_output[count / 2][0]);
    }, checksum);
    if (filter.empty() || std::string("LU vector solve" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            if (!almost_equal(a[p] * vector_output[p], vector_rhs[p], T(2e-4), T(2e-4)))
                std::abort();
    measure("LU multi solve" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            output[p] = lu[p].solve(rhs[p]);
        return double(output[count / 2](0, 0));
    }, checksum);
    if (filter.empty() || std::string("LU multi solve" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            if (!almost_equal(a[p] * output[p], rhs[p], T(2e-4), T(2e-4)))
                std::abort();
    measure("inverse" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p) {
            const auto inv = inverse(a[p]);
            if (!inv)
                std::abort();
            output[p] = *inv;
        }
        return double(output[count / 2](0, 0));
    }, checksum);
    if (filter.empty() || std::string("inverse" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            if (!almost_equal(a[p] * output[p], mat<T, N, N>::identity(), T(2e-4), T(2e-4)))
                std::abort();
    if constexpr (N <= 16) {
        measure("symmetric eigen" + suffix, count, [&] {
            for (std::size_t p = 0; p < count; ++p) {
                const auto result = symmetric_eigen(a[p]);
                if (!result || !result->converged)
                    std::abort();
                eigen[p] = *result;
            }
            return double(eigen[count / 2].values[0]);
        }, checksum);
        if (filter.empty() || std::string("symmetric eigen" + suffix).find(filter) != std::string::npos)
            for (std::size_t p = 0; p < count; ++p) {
                auto scaled = eigen[p].vectors;
                for (std::size_t j = 0; j < N; ++j)
                    for (std::size_t i = 0; i < N; ++i)
                        scaled(i, j) *= eigen[p].values[j];
                if (!almost_equal(scaled * transpose(eigen[p].vectors), a[p], T(5e-4), T(5e-4)))
                    std::abort();
            }
    }
    if constexpr (N == 32 && std::same_as<T, double>) {
        const std::string name = "symmetric eigen descending diagonal" + suffix;
        if (filter.empty() || name.find(filter) != std::string::npos) {
            for (std::size_t p = 0; p < count; ++p) {
                a[p] = {};
                for (std::size_t i = 0; i < N; ++i)
                    a[p](i, i) = T(N - i) * T(1U << (p % 3));
            }
            measure(name, count, [&] {
                for (std::size_t p = 0; p < count; ++p) {
                    const auto result = symmetric_eigen(a[p]);
                    if (!result)
                        std::abort();
                    eigen[p] = *result;
                }
                return eigen[count / 2].values[0];
            }, checksum);
            for (std::size_t p = 0; p < count; ++p) {
                if (!eigen[p].converged || eigen[p].sweeps != 0)
                    std::abort();
                for (std::size_t j = 0; j < N; ++j)
                    if (eigen[p].values[j] != a[p](N - 1 - j, N - 1 - j) ||
                        eigen[p].vectors(N - 1 - j, j) != T(1))
                        std::abort();
            }
        }
    }
}
template <floating T, std::size_t Degree>
void curve_cases(std::size_t count, double &checksum) {
    const std::string suffix = (std::same_as<T, float> ? " float " : " double ") + std::to_string(Degree);
    std::vector<bezier<T, 3, Degree>> curves(count);
    std::vector<T> parameters(count);
    std::vector<curve_sample<T, 3>> output(count);
    std::vector<std::pair<bezier<T, 3, Degree>, bezier<T, 3, Degree>>> halves(count);
    std::mt19937 rng(20261201);
    std::uniform_real_distribution<T> sample(T(-10), T(10));
    for (std::size_t p = 0; p < count; ++p) {
        for (auto &point : curves[p].control)
            point = {sample(rng), sample(rng), sample(rng)};
        parameters[p] = T(p % 101) / T(100);
    }
    measure("Bezier evaluate" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            output[p].position = curves[p].evaluate(parameters[p]);
        return double(output[count / 2].position[0]);
    }, checksum);
    measure("Bezier joint" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            output[p] = curves[p].evaluate_with_derivative(parameters[p]);
        return double(output[count / 2].position[0] + output[count / 2].derivative[0]);
    }, checksum);
    if (filter.empty() || std::string("Bezier joint" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            if (!almost_equal(output[p].derivative, curves[p].derivative().evaluate(parameters[p]),
                              T(1e-3), T(1e-3)))
                std::abort();
    measure("Bezier split" + suffix, count, [&] {
        for (std::size_t p = 0; p < count; ++p)
            halves[p] = curves[p].split(parameters[p]);
        return double(halves[count / 2].first.control[Degree][0]);
    }, checksum);
    if (filter.empty() || std::string("Bezier split" + suffix).find(filter) != std::string::npos)
        for (std::size_t p = 0; p < count; ++p)
            if (!almost_equal(halves[p].first.evaluate(T(0.37)),
                              curves[p].evaluate(parameters[p] * T(0.37)), T(1e-3), T(1e-3)) ||
                !almost_equal(halves[p].second.evaluate(T(0.63)),
                              curves[p].evaluate(parameters[p] + (T(1) - parameters[p]) * T(0.63)),
                              T(1e-3), T(1e-3)))
                std::abort();
}
template <floating T>
void spline_cases(std::size_t count, double &checksum) {
    const std::string suffix = std::same_as<T, float> ? " float" : " double";
    std::array<vec<T, 3>, 16> control;
    std::array<T, 20> knots;
    std::array<T, 16> weights;
    std::mt19937 rng(20261201);
    std::uniform_real_distribution<T> sample(T(-10), T(10));
    for (std::size_t i = 0; i < control.size(); ++i) {
        control[i] = {sample(rng), sample(rng), sample(rng)};
        weights[i] = T(i % 5 + 1);
    }
    for (std::size_t i = 0; i < knots.size(); ++i)
        knots[i] = i < 4 ? T(0) : (i >= 16 ? T(13) : T(i - 3));
    const auto spline = bspline_view<T, 3, 3>::create(control, knots);
    const auto nurbs = nurbs_view<T, 3, 3>::create(control, weights, knots);
    if (!spline || !nurbs)
        std::abort();
    std::vector<T> params(count);
    std::vector<vec<T, 3>> output(count);
    for (std::size_t p = 0; p < count; ++p)
        params[p] = T(p % 1001) / T(1000) * T(13);
    const auto run = [&](const std::string &name, auto evaluate) {
        measure(name + suffix, count, [&] {
            for (std::size_t p = 0; p < count; ++p) {
                const auto result = evaluate(params[p]);
                if (!result)
                    std::abort();
                output[p] = *result;
            }
            return double(output[count / 2][0]);
        }, checksum);
    };
    run("B-spline evaluate", [&](T t) { return spline->evaluate(t); });
    run("B-spline derivative", [&](T t) { return spline->derivative(t); });
    run("NURBS evaluate", [&](T t) { return nurbs->evaluate(t); });
    const std::array<T, 8> clamped{T(0), T(0), T(0), T(0), T(13), T(13), T(13), T(13)};
    const auto span = std::span<const vec<T, 3>>{control}.first(4);
    const auto single = bspline_view<T, 3, 3>::create(span, clamped);
    const auto rational = nurbs_view<T, 3, 3>::create(span, std::span<const T>{weights}.first(4), clamped);
    if (!single || !rational)
        std::abort();
    run("B-spline Bezier span", [&](T t) { return single->evaluate(t); });
    run("B-spline Bezier derivative", [&](T t) { return single->derivative(t); });
    run("NURBS Bezier span", [&](T t) { return rational->evaluate(t); });
}
template <floating T>
void spline_creation_cases(double &checksum) {
    constexpr std::size_t copies = 64;
    for (std::size_t n : {4U, 33U, 257U, 4096U}) {
        std::vector<vec<T, 3>> control(n);
        std::vector<T> weights(n, T(1)), knots((n + 4) * copies);
        for (std::size_t p = 0; p < copies; ++p)
            for (std::size_t i = 0; i < n + 4; ++i)
                knots[p * (n + 4) + i] = static_cast<T>(i / 4 + p);
        const auto run = [&](const char *name, auto create) {
            const std::string label = std::string(name) +
                (std::same_as<T, float> ? " float " : " double ") + std::to_string(n);
            measure(label, copies, [&] {
                double sum{};
                for (std::size_t p = 0; p < copies; ++p) {
                    const auto view = create(std::span<const T>{knots}.subspan(p * (n + 4), n + 4));
                    if (!view)
                        std::abort();
                    sum += static_cast<double>(view->domain_max());
                }
                return sum;
            }, checksum);
        };
        run("B-spline create", [&](auto k) { return bspline_view<T, 3, 3>::create(control, k); });
        run("NURBS create", [&](auto k) { return nurbs_view<T, 3, 3>::create(control, weights, k); });
    }
}
} // namespace
int main(int argc, char **argv) {
    std::size_t count = 65536;
    if (argc > 1) {
        const std::string_view arg{argv[1]};
        const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), count);
        if (result.ec != std::errc{} || result.ptr != arg.data() + arg.size() || count < 16 ||
            count > (1U << 24))
            return 1;
    }
    if (argc > 2)
        filter = argv[2];
    std::printf("convergence backend=%s points=%zu samples=9 rounds=12 warmup=3\n", batch_backend(), count);
    double checksum{};
    const auto small = std::min(count, std::size_t(64));
    matrix_cases<float, 4>(small, checksum);
    matrix_cases<double, 4>(small, checksum);
    matrix_cases<float, 8>(small, checksum);
    matrix_cases<double, 8>(small, checksum);
    matrix_cases<float, 16>(small, checksum);
    matrix_cases<double, 16>(small, checksum);
    matrix_cases<float, 32>(small, checksum);
    matrix_cases<double, 32>(small, checksum);
    matrix_cases<float, 64>(std::min(small, std::size_t(16)), checksum);
    matrix_cases<double, 64>(std::min(small, std::size_t(16)), checksum);
    const auto curves = std::min(count, std::size_t(4096));
    curve_cases<float, 3>(curves, checksum);
    curve_cases<double, 3>(curves, checksum);
    curve_cases<float, 5>(curves, checksum);
    curve_cases<double, 5>(curves, checksum);
    curve_cases<float, 8>(curves, checksum);
    curve_cases<double, 8>(curves, checksum);
    curve_cases<float, 16>(curves, checksum);
    curve_cases<double, 16>(curves, checksum);
    spline_cases<float>(curves, checksum);
    spline_cases<double>(curves, checksum);
    spline_creation_cases<float>(checksum);
    spline_creation_cases<double>(checksum);
    std::printf("checksum=%.12g\n", checksum);
    return is_finite(checksum) ? 0 : 2;
}
