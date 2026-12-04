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
#define CH_HOT_NOINLINE __declspec(noinline)
#else
#define CH_HOT_NOINLINE __attribute__((noinline))
#endif

using namespace chm;
template <class F> CH_HOT_NOINLINE double run_hotspot(F &work) {
    return work();
}
template <class F>
void measure_hotspot(const char *name, std::size_t count, F work, double &checksum, int rounds = 12) {
    for (int i = 0; i < 3; ++i)
        checksum += run_hotspot(work);
    std::array<double, 9> times{};
    for (double &time : times) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
            checksum += run_hotspot(work);
        }
        time = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
                   .count() /
               (double(count) * rounds);
    }
    std::sort(times.begin(), times.end());
    std::printf("%-32s %10.3f ns/item  min=%10.3f max=%10.3f\n", name, times[4], times[0],
                times[8]);
}

template <floating T>
void batch_hotspots(std::size_t n, const char *transform_name, const char *normalize_name,
                    const char *mixed_name, double &checksum) {
    std::vector<vec<T, 3>> input(n), output(n);
    std::mt19937 random(20261013);
    std::uniform_real_distribution<T> sample(T(-10), T(10));
    for (auto &v : input)
        v = {sample(random), sample(random), sample(random)};
    const auto a = compose(trs<T>{{T(1), T(2), T(3)},
                                  from_euler_xyz(vec<T, 3>{T(0.3), T(0.7), T(-0.9)}),
                                  {T(2), T(3), T(4)}});
    const std::span<const vec<T, 3>> in{input};
    const std::span<vec<T, 3>> out{output};
    measure_hotspot(
        transform_name, n,
        [&] {
            if (!transform_points(a, in, out))
                std::abort();
            return double(output[n / 2][0]);
        },
        checksum);
    measure_hotspot(
        normalize_name, n,
        [&] {
            if (!normalize_vectors(in, out))
                std::abort();
            return double(output[n / 2][0]);
        },
        checksum);
    // Occasional zero/extreme vectors exercise the stable fallback in a packet.
    for (std::size_t i = 0; i < n; i += 17)
        input[i] = i % 2 == 0 ? vec<T, 3>{} : vec<T, 3>{std::numeric_limits<T>::max()};
    measure_hotspot(
        mixed_name, n,
        [&] {
            if (!normalize_vectors(in, out))
                std::abort();
            return double(output[n / 2][0]);
        },
        checksum);
    for (std::size_t i = 0; i < n; ++i)
        if (!almost_equal(output[i], normalize(input[i]), T(1e-5), T(1e-5)))
            std::abort();
}

template <floating T, std::size_t R, std::size_t C>
void least_squares_hotspot(const char *name, std::size_t count, double &checksum) {
    std::vector<mat<T, R, C>> matrices(count);
    std::vector<vec<T, R>> observations(count);
    std::vector<vec<T, C>> output(count);
    std::mt19937 random(20261013);
    std::uniform_real_distribution<T> sample(T(-1), T(1));
    for (std::size_t i = 0; i < count; ++i) {
        for (T &v : matrices[i].elements)
            v = sample(random);
        for (T &v : observations[i].elements)
            v = sample(random);
    }
    measure_hotspot(
        name, count,
        [&] {
            for (std::size_t i = 0; i < count; ++i) {
                const auto x = least_squares(matrices[i], observations[i]);
                if (!x)
                    std::abort();
                output[i] = *x;
            }
            return double(output[count / 2][0]);
        },
        checksum);
    for (std::size_t i = 0; i < count; ++i)
        if (!almost_equal(transpose(matrices[i]) * (matrices[i] * output[i] - observations[i]),
                          vec<T, C>{}, T(1e-3), T(1e-3)))
            std::abort();
}

template <std::size_t R, std::size_t C>
void qr_hotspot(const char *name, std::size_t count, double &checksum) {
    std::vector<mat<double, R, C>> input(count);
    std::vector<qr_factorization<double, R, C>> output(count);
    std::mt19937 random(20261013);
    std::uniform_real_distribution<double> sample(-1, 1);
    for (auto &a : input)
        for (double &v : a.elements)
            v = sample(random);
    measure_hotspot(
        name, count,
        [&] {
            for (std::size_t i = 0; i < count; ++i) {
                const auto qr = factor_qr(input[i]);
                if (!qr)
                    std::abort();
                output[i] = *qr;
            }
            return output[count / 2].q(0, 0) + output[count / 2].r(0, 0);
        },
        checksum);
    if (!almost_equal(output[0].q * output[0].r, input[0], 1e-10, 1e-10))
        std::abort();
}

template <std::size_t N> void lu_hotspot(const char *name, std::size_t count, double &checksum) {
    std::vector<mat<double, N, N>> input(count);
    std::vector<lu_factorization<double, N>> output(count);
    std::mt19937 random(20261013);
    std::uniform_real_distribution<double> sample(-1, 1);
    for (auto &a : input) {
        for (double &v : a.elements)
            v = sample(random);
        for (std::size_t i = 0; i < N; ++i)
            a(i, i) += double(N);
    }
    measure_hotspot(
        name, count,
        [&] {
            for (std::size_t i = 0; i < count; ++i) {
                const auto lu = factor_lu(input[i]);
                if (!lu)
                    std::abort();
                output[i] = *lu;
            }
            return output[count / 2].factors(0, 0);
        },
        checksum);
    const vec<double, N> rhs{1.0};
    if (!almost_equal(input[0] * output[0].solve(rhs), rhs, 1e-10, 1e-10))
        std::abort();
}

template <std::size_t N, floating T = double>
void dense_hotspots(std::size_t count, const char *multiply_name, const char *cholesky_name,
                    double &checksum) {
    std::vector<mat<T, N, N>> input(count), factors(count);
    std::vector<vec<T, N>> rhs(count), output(count);
    std::mt19937 random(20261130);
    std::uniform_real_distribution<T> sample(T(-1), T(1));
    const T tolerance = std::same_as<T, float> ? T(1e-4) : T(1e-10);
    for (std::size_t p = 0; p < count; ++p) {
        mat<T, N, N> a;
        for (T &v : a.elements)
            v = sample(random);
        input[p] = a * transpose(a) + mat<T, N, N>::identity() * T(N);
        for (T &v : rhs[p].elements)
            v = sample(random);
    }
    measure_hotspot(
        multiply_name, count,
        [&] {
            for (std::size_t i = 0; i < count; ++i)
                output[i] = input[i] * rhs[i];
            return double(output[count / 2][0]);
        },
        checksum);
    for (std::size_t p = 0; p < count; ++p)
        for (std::size_t i = 0; i < N; ++i) {
            T expected{};
            for (std::size_t j = 0; j < N; ++j)
                expected += input[p](i, j) * rhs[p][j];
            if (!almost_equal(output[p][i], expected, tolerance, tolerance))
                std::abort();
        }
    measure_hotspot(
        cholesky_name, count,
        [&] {
            for (std::size_t i = 0; i < count; ++i) {
                const auto l = cholesky(input[i]);
                if (!l)
                    std::abort();
                factors[i] = *l;
            }
            return double(factors[count / 2](0, 0));
        },
        checksum);
    for (std::size_t i = 0; i < count; ++i)
        if (!almost_equal(factors[i] * transpose(factors[i]), input[i], tolerance, tolerance))
            std::abort();
}

template <floating T>
void frustum_hotspots(std::size_t count, double &checksum) {
    std::vector<aabb<T>> boxes(count);
    std::vector<containment> output(count);
    const auto aligned = extract_frustum(mat<T, 4, 4>::identity());
    const auto rotated = extract_frustum(to_matrix(rotation(from_euler_xyz(
        vec<T, 3>{T(0.3), T(-0.7), T(1.1)}))));
    const auto projection = perspective(T(1), T(1), T(0.1), T(100));
    if (!projection)
        std::abort();
    const auto projected = extract_frustum(*projection);
    if (!aligned || !rotated || !projected)
        std::abort();
    std::mt19937 random(20261130);
    std::uniform_real_distribution<T> sample(T(-1), T(1));
    const std::string prefix = std::same_as<T, float> ? "frustum float " : "frustum AABB ";
    const std::string names[]{prefix + "mixed", prefix + "inside", prefix + "crossing",
                              prefix + "rotated mixed", prefix + "perspective mixed"};
    for (int scenario = 0; scenario < 5; ++scenario) {
        const auto &f = scenario == 3 ? *rotated : (scenario == 4 ? *projected : *aligned);
        const bool mixed = scenario == 0 || scenario >= 3;
        for (auto &box : boxes) {
            const vec<T, 3> center{sample(random), sample(random), sample(random)};
            const T scale = mixed ? T(5) : T(0.5);
            const vec<T, 3> extent{scenario == 2 ? T(0.8) : T(0.05)};
            auto position = center * scale;
            if (!mixed)
                position[2] = center[2] * T(0.2) + T(0.5);
            box = {position - extent, position + extent};
        }
        measure_hotspot(
            names[scenario].c_str(), count,
            [&] {
                if (!classify_batch(f, std::span<const aabb<T>>{boxes},
                                    std::span<containment>{output}))
                    std::abort();
                return double(output[count / 2]);
            },
            checksum);
        for (std::size_t i = 0; i < count; ++i)
            if (output[i] != classify(f, boxes[i]))
                std::abort();
    }
}

void sparse_frustum_hotspots(double &checksum) {
    std::vector<aabb3f> boxes(64);
    std::vector<containment> output(boxes.size());
    for (float aspect : {1.0f, 1.7f}) {
        const auto f = extract_frustum(*perspective(1.0f, aspect, 0.1f, 100.0f));
        if (!f)
            std::abort();
        const std::string prefix = aspect == 1.0f ? "frustum float square only first " :
                                                   "frustum float wide only first ";
        for (float depth : {0.5f, -3.0f}) {
            boxes.front() = {{-0.01f, -0.01f, depth - 0.05f}, {0.01f, 0.01f, depth + 0.05f}};
            const auto expected = depth > 0 ? containment::outside : containment::inside;
            const auto name = prefix + (expected == containment::outside ? "outside" : "inside");
            measure_hotspot(name.c_str(), boxes.size(), [&] {
                if (!classify_batch(*f, std::span<const aabb3f>{boxes}, std::span{output}))
                    std::abort();
                return double(output.front());
            }, checksum, 1024);
            if (output.front() != expected)
                std::abort();
            for (std::size_t i = 0; i < boxes.size(); ++i)
                if (output[i] != classify(*f, boxes[i]))
                    std::abort();
        }
    }
}

template <floating T>
void point_sphere_hotspots(std::size_t n, double &checksum) {
    const auto aligned = extract_frustum(mat<T, 4, 4>::identity());
    const auto rotated = extract_frustum(to_matrix(rotation(from_euler_xyz(
        vec<T, 3>{T(0.3), T(-0.7), T(1.1)}))));
    if (!aligned || !rotated)
        std::abort();
    std::mt19937 rng(1973);
    std::uniform_real_distribution<T> sample(T(-2), T(2));
    std::vector<vec<T, 3>> points(n);
    std::vector<sphere<T>> spheres(n);
    std::vector<containment> output(n);
    for (std::size_t i = 0; i < n; ++i) {
        points[i] = {sample(rng), sample(rng), sample(rng)};
        spheres[i] = {points[i], std::abs(sample(rng)) / T(2)};
    }
    const auto run = [&]<class Shape>(const frustum<T> &f, const std::vector<Shape> &shapes,
                                      std::string name) {
        name += std::same_as<T, float> ? " float" : " double";
        const std::span<const Shape> input{shapes};
        measure_hotspot(name.c_str(), n, [&] {
            if (!classify_batch(f, input, std::span{output}))
                std::abort();
            return static_cast<double>(output[n / 2]);
        }, checksum);
        for (std::size_t i = 0; i < n; ++i)
            if (output[i] != classify(f, shapes[i]))
                std::abort();
    };
    run(*aligned, points, "aligned frustum points");
    run(*aligned, spheres, "aligned frustum spheres");
    run(*rotated, points, "rotated frustum points");
    run(*rotated, spheres, "rotated frustum spheres");
}

int main(int argc, char **argv) {
    std::size_t n = 65536;
    if (argc > 1) {
        const std::string_view arg{argv[1]};
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), n);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || n < 16 ||
            n > (1U << 24))
            return 1;
    }
    std::printf("hotspots backend=%s points=%zu samples=9 rounds=12 (only first=1024) warmup=3\n", batch_backend(),
                n);
    double checksum{};
    batch_hotspots<float>(n, "AoS float transform", "AoS float normalize",
                          "AoS float normalize mixed", checksum);
    batch_hotspots<double>(n, "AoS double transform", "AoS double normalize",
                           "AoS double normalize mixed", checksum);
    const auto small = std::min(n, std::size_t(256));
    least_squares_hotspot<double, 4, 2>("least squares double 4x2", small, checksum);
    least_squares_hotspot<float, 8, 3>("least squares float 8x3", small, checksum);
    least_squares_hotspot<double, 32, 4>("least squares double 32x4", small, checksum);
    least_squares_hotspot<double, 64, 8>("least squares double 64x8", small, checksum);
    qr_hotspot<8, 3>("QR double 8x3", small, checksum);
    qr_hotspot<32, 4>("QR double 32x4", small, checksum);
    lu_hotspot<8>("LU double 8x8", small, checksum);
    lu_hotspot<16>("LU double 16x16", small, checksum);
    lu_hotspot<32>("LU double 32x32", small, checksum);
    dense_hotspots<4>(small, "matvec double 4x4", "Cholesky double 4x4", checksum);
    dense_hotspots<8>(small, "matvec double 8x8", "Cholesky double 8x8", checksum);
    dense_hotspots<16>(small, "matvec double 16x16", "Cholesky double 16x16", checksum);
    dense_hotspots<32>(small, "matvec double 32x32", "Cholesky double 32x32", checksum);
    dense_hotspots<16, float>(small, "matvec float 16x16", "Cholesky float 16x16", checksum);
    dense_hotspots<32, float>(small, "matvec float 32x32", "Cholesky float 32x32", checksum);
    frustum_hotspots<double>(n, checksum);
    frustum_hotspots<float>(n, checksum);
    sparse_frustum_hotspots(checksum);
    point_sphere_hotspots<float>(n, checksum);
    point_sphere_hotspots<double>(n, checksum);
    std::printf("checksum=%.12g\n", checksum);
    return is_finite(checksum) ? 0 : 2;
}
