#include "test.hpp"
#include <chmath/chmath.hpp>

using namespace chm;
namespace iteration_hotpaths {
template <floating T, std::size_t N, std::size_t M> void solves(int trials = 12) {
    const T tolerance = std::same_as<T, float> ? T(4e-4) : T(4e-12);
    for (int trial = 0; trial < trials; ++trial) {
        mat<T, N, N> a;
        mat<T, N, M> expected;
        for (T &v : a.elements)
            v = test::sample<T>(T(-1), T(1));
        for (T &v : expected.elements)
            v = test::sample<T>(T(-1), T(1));
        for (std::size_t i = 0; i < N; ++i)
            a(i, i) += T(N);
        for (std::size_t j = 0; j < N; ++j)
            std::swap(a(0, j), a(N - 1, j));
        for (T scale : {std::numeric_limits<T>::min() * T(16), T(1),
                        std::numeric_limits<T>::max() / T(N * N * 64)}) {
            const auto scaled = a * scale;
            const auto lu = factor_lu(scaled);
            CHECK(lu);
            const auto rhs = scaled * expected;
            NEAR(lu->solve(rhs), expected, tolerance);
            NEAR(lu->solve(rhs.column(0)), expected.column(0), tolerance);
        }
    }
}
template <floating T, std::size_t Degree> void curves() {
    const T tolerance = std::same_as<T, float> ? T(2e-4) : T(2e-12);
    bezier<T, 3, Degree> curve;
    for (auto &p : curve.control)
        p = {test::sample<T>(), test::sample<T>(), test::sample<T>()};
    for (int step = 0; step <= 100; ++step) {
        const T t = T(step) / T(100);
        // Independent Bernstein evaluation, accumulated in extended precision.
        vec<long double, 3> expected;
        long double binomial = 1;
        for (std::size_t i = 0; i <= Degree; ++i) {
            const long double weight = binomial * std::pow(static_cast<long double>(t), int(i)) *
                std::pow(1 - static_cast<long double>(t), int(Degree - i));
            for (std::size_t j = 0; j < 3; ++j)
                expected[j] += static_cast<long double>(curve.control[i][j]) * weight;
            if (i < Degree)
                binomial *= static_cast<long double>(Degree - i) / static_cast<long double>(i + 1);
        }
        const auto sample = curve.evaluate_with_derivative(t);
        NEAR(curve.evaluate(t), (vec<T, 3>{expected}), tolerance);
        NEAR(sample.position, (vec<T, 3>{expected}), tolerance);
        NEAR(sample.derivative, curve.derivative().evaluate(t), tolerance);
        const auto halves = curve.split(t);
        for (T local : {T(0), T(0.37), T(1)}) {
            NEAR(halves.first.evaluate(local), curve.evaluate(t * local), tolerance);
            NEAR(halves.second.evaluate(local),
                 curve.evaluate(t + (T(1) - t) * local), tolerance);
        }
    }
    CHECK(curve.evaluate(T(0)) == curve.control[0]);
    CHECK(curve.evaluate(T(1)) == curve.control[Degree]);
    for (T t : {T(-0.25), T(1.25)}) {
        auto work = curve.control;
        for (std::size_t k = Degree; k > 0; --k)
            for (std::size_t i = 0; i < k; ++i)
                work[i] = lerp(work[i], work[i + 1], t);
        NEAR(curve.evaluate(t), work[0], tolerance);
        const auto halves = curve.split(t);
        NEAR(halves.first.control[Degree], work[0], tolerance);
        NEAR(halves.second.control[0], work[0], tolerance);
    }
    const T huge = std::numeric_limits<T>::max() * T(0.75);
    for (std::size_t i = 0; i <= Degree; ++i)
        curve.control[i] = vec<T, 3>{i % 2 == 0 ? huge : -huge};
    for (T t : {T(0), T(0.1), T(0.5), T(0.9), T(1)}) {
        const T expected = T(huge * std::pow(T(1) - T(2) * t, int(Degree)));
        CHECK(is_finite(curve.evaluate(t)));
        NEAR(curve.evaluate(t) / huge, (vec<T, 3>{expected / huge}), tolerance);
        const auto halves = curve.split(t);
        NEAR(halves.first.evaluate(T(0.5)) / huge,
             curve.evaluate(t / T(2)) / huge, tolerance);
        NEAR(halves.second.evaluate(T(0.5)) / huge,
             curve.evaluate((T(1) + t) / T(2)) / huge, tolerance);
    }
}
} // namespace iteration_hotpaths
CH_TEST(iteration_lu_column_solves_float) {
    iteration_hotpaths::solves<float, 16, 1>();
    iteration_hotpaths::solves<float, 16, 4>();
    iteration_hotpaths::solves<float, 17, 3>();
    iteration_hotpaths::solves<float, 32, 7>();
    // Partial row group and RHS tail on the large single-precision path.
    iteration_hotpaths::solves<float, 129, 5>(2);
    // The earlier of two equally scaled pivots lies in a later SIMD lane.
    auto tied = mat<float, 129, 129>::identity();
    tied(0, 0) = 0;
    tied(0, 7) = tied(7, 0) = tied(8, 0) = 1;
    for (float last : {1.0F, std::numeric_limits<float>::denorm_min() * 8}) {
        tied(128, 128) = last;
        const auto lu = factor_lu(tied);
        CHECK(lu && lu->permutation[0] == 7);
    }
}
CH_TEST(iteration_lu_column_solves_double) {
    iteration_hotpaths::solves<double, 16, 3>();
    iteration_hotpaths::solves<double, 32, 8>();
    iteration_hotpaths::solves<double, 32, 17>();
    iteration_hotpaths::solves<double, 65, 6>(2);
    iteration_hotpaths::solves<long double, 17, 3>();
}
CH_TEST(iteration_lu_overflow_order_fallback) {
    const auto check = []<std::size_t N>() {
        lu_factorization<double, N> lu;
        lu.factors = mat<double, N, N>::identity();
        for (std::size_t i = 0; i < N; ++i)
            lu.permutation[i] = i;
        lu.factors(0, 1) = lu.factors(0, 2) = 1e308;
        lu.factors(0, 3) = -1e308;
        vec<double, N> b{1};
        b[0] = 1e308;
        auto expected = vec<double, N>{1};
        expected[0] = 0;
        CHECK(lu.solve(b) == expected);
        mat<double, N, 3> rhs;
        for (std::size_t j = 0; j < 3; ++j)
            rhs.set_column(j, b);
        const auto result = lu.solve(rhs);
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(result.column(j) == expected);

        // Only the overflowing columns may retry in row order. The tiny
        // third coefficient contributes last in row order and first otherwise.
        vec<double, N> neighbor{};
        neighbor[0] = neighbor[1] = 1;
        neighbor[2] = -1;
        neighbor[3] = 1e-308;
        const auto finite = lu.solve(neighbor);
        CHECK(finite[0] == 0);
        mat<double, N, 8> mixed;
        for (std::size_t j = 0; j < 8; ++j)
            mixed.set_column(j, j == 1 || j == 7 ? b : neighbor);
        const auto solved = lu.solve(mixed);
        for (std::size_t j = 0; j < 8; ++j)
            CHECK(solved.column(j) == (j == 1 || j == 7 ? expected : finite));
    };
    check.template operator()<16>();
    check.template operator()<32>();
    check.template operator()<67>();
    constexpr auto identity = factor_lu(mat<double, 17, 17>::identity());
    static_assert(identity->solve(mat<double, 17, 17>::identity()) == mat<double, 17, 17>::identity());
    static_assert(identity->solve(mat<double, 17, 4>{}) == mat<double, 17, 4>{});
    constexpr auto identity32 = factor_lu(mat<double, 32, 32>::identity());
    static_assert(identity32->solve(vec<double, 32>{1}) == vec<double, 32>{1});
    // Exercise all columns, a nontrivial permutation, subnormal pivots and
    // pivots whose reciprocal is not representable, with an exact known solve.
    lu_factorization<double, 32> diagonal;
    vec<double, 32> rhs, expected;
    const std::array<double, 4> scales{std::numeric_limits<double>::denorm_min() * 8,
        std::numeric_limits<double>::min(), 1, std::numeric_limits<double>::max() / 2};
    for (std::size_t i = 0; i < 32; ++i) {
        diagonal.permutation[i] = (i + 7) % 32;
        diagonal.factors(i, i) = scales[i % 4] * (i % 2 == 0 ? 1 : -1);
        expected[i] = i % 3 == 0 ? -0.5 : 0.5;
        rhs[diagonal.permutation[i]] = diagonal.factors(i, i) * expected[i];
    }
    CHECK(diagonal.solve(rhs) == expected);
    CHECK((diagonal.solve(vec<double, 32>{}) == vec<double, 32>{}));
    mat<double, 32, 5> columns;
    columns.set_column(3, rhs);
    columns.set_column(4, rhs);
    const auto solved = diagonal.solve(columns);
    // Unlike the vector solve, a matrix solve multiplies by a representable
    // reciprocal. At max()/2 this rounds one step away from direct division.
    for (std::size_t i = 0; i < 32; ++i) {
        const auto inv = 1.0 / diagonal.factors(i, i);
        if (is_finite(inv))
            expected[i] = rhs[diagonal.permutation[i]] * inv;
    }
    CHECK(solved.column(3) == expected);
    CHECK(solved.column(4) == expected);

    // The first column is dense. The next one must skip its own leading
    // zeros, including the sign of the second zero.
    auto lower = mat<double, 32, 32>::identity();
    lower(1, 0) = -1;
    mat<double, 32, 4> sparse;
    sparse(0, 0) = 1;
    sparse(1, 1) = -0.0;
    const auto solution = solve(lower, sparse);
    CHECK(solution && std::signbit((*solution)(1, 1)));
}
CH_TEST(iteration_lu_large_zero_columns) {
    constexpr std::size_t n = 67;
    constexpr auto lu = [] {
        lu_factorization<double, n> lu;
        for (std::size_t i = 0; i < n; ++i) {
            lu.permutation[i] = (i + 7) % n;
            lu.factors(i, i) = i % 2 ? 2 : -2;
        }
        lu.factors(0, 0) = -std::numeric_limits<double>::denorm_min();
        lu.factors(0, n - 1) = 1;
        return lu;
    }();
    static_assert(lu.solve(mat<double, n, 1>{}) == mat<double, n, 1>{});
    mat<double, n, 5> rhs;
    const auto zeros = lu.solve(rhs);
    for (std::size_t j = 0; j < rhs.columns; ++j)
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(zeros(i, j) == 0);
            CHECK(std::signbit(zeros(i, j)) == std::signbit(lu.factors(i, i)));
        }
    // A negative zero inside the last column must survive the permutation
    // and be divided by a negative pivot, leaving positive zero.
    rhs(lu.permutation[n - 1], 4) = -0.0;
    CHECK(!std::signbit(lu.solve(rhs)(n - 1, 4)));
    rhs = {};
    auto invalid = lu;
    invalid.factors(0, n - 1) = std::numeric_limits<double>::infinity();
    CHECK(!is_finite(invalid.solve(rhs)(0, 0)));
    invalid = lu;
    invalid.factors(n - 1, n - 1) = 0;
    CHECK(!is_finite(invalid.solve(rhs)(n - 1, 0)));
}
CH_TEST(iteration_eigen_extreme_tangent) {
    // A rotation followed by a nontrivial permutation of repeated eigenvalues.
    // Check the association of every eigenvector with its sorted eigenvalue.
    const auto check_permutation = []<std::size_t n>() {
        mat<double, n, n> input;
        for (std::size_t i = 0; i < n; ++i)
            input(i, i) = static_cast<double>((i * 7) % 5);
        const auto diagonal = symmetric_eigen(input);
        CHECK(diagonal && diagonal->converged && diagonal->sweeps == 0);
        for (std::size_t j = 0; j < n; ++j) {
            const auto v = diagonal->vectors.column(j);
            CHECK((input * v == v * diagonal->values[j]));
        }
        input(1, n - 2) = input(n - 2, 1) = 0.5;
        const auto e = symmetric_eigen(input, 0.0, 1);
        CHECK(e && e->converged && e->sweeps == 1);
        for (std::size_t j = 0; j < n; ++j) {
            if (j)
                CHECK(e->values[j - 1] <= e->values[j]);
            const auto v = e->vectors.column(j);
            NEAR(input * v, v * e->values[j], 1e-14);
        }
        NEAR(transpose(e->vectors) * e->vectors, (mat<double, n, n>::identity()), 1e-14);
    };
    check_permutation.template operator()<5>();
    check_permutation.template operator()<8>();
    check_permutation.template operator()<17>();
    check_permutation.template operator()<65>();
    mat2d a;
    a(0, 0) = 1;
    a(0, 1) = a(1, 0) = 1e-200;
    const auto eigen = symmetric_eigen(a, 0.0);
    CHECK(eigen && eigen->converged);
    CHECK(eigen->vectors(0, 0) != 0);
    NEAR(transpose(eigen->vectors) * eigen->vectors, mat2d::identity(), 1e-14);
    for (double scale : {1e-200, 1.0, 1e200}) {
        const auto result = symmetric_eigen(mat3d::from_rows(
            {vec3d{2, 1, 0}, vec3d{1, 2, 0}, vec3d{0, 0, 4}}) * scale);
        CHECK(result && result->converged);
        NEAR(result->values / scale, vec3d{1, 3, 4}, 1e-12);
    }
}
CH_TEST(iteration_eigen_packed_band) {
    // Successive rotations introduce entries outside the input band.
    constexpr std::size_t n = 65;
    mat<double, n, n> a;
    for (std::size_t i = 0; i < n; ++i) {
        a(i, i) = double(i + 1);
        if (i)
            a(i - 1, i) = a(i, i - 1) = (i % 2 ? 0.35 : -0.25);
    }
    const auto initial = symmetric_eigen(a, epsilon<double>, 0);
    CHECK(initial && !initial->converged && initial->sweeps == 0);
    const auto partial = symmetric_eigen(a, epsilon<double>, 1);
    CHECK(partial && !partial->converged && partial->sweeps == 1);
    const auto e = symmetric_eigen(a);
    CHECK(e && e->converged && e->sweeps > 1);
    for (std::size_t j = 0; j < n; ++j) {
        const auto v = e->vectors.column(j);
        NEAR(a * v, v * e->values[j], 2e-12);
    }
    NEAR(transpose(e->vectors) * e->vectors, (mat<double, n, n>::identity()), 2e-12);

    // A nonzero outside the band still participates in symmetry validation.
    a(0, n - 1) = 0.25;
    a(n - 1, 0) = 0.25 + 1e-14;
    CHECK(symmetric_eigen(a, epsilon<double>, 0));
    CHECK(!symmetric_eigen(a, 0.0, 0));

    // Rotations in the last column can create new entries in the small
    // leading block. The next sweep must reconsider that block.
    a = {};
    for (std::size_t i = 0; i < n; ++i)
        a(i, i) = double(i + 1);
    a(0, 1) = a(1, 0) = 1e-16;
    a(0, n - 1) = a(n - 1, 0) = 2;
    a(1, n - 1) = a(n - 1, 1) = -3;
    const auto corner = symmetric_eigen(a);
    CHECK(corner && corner->converged && corner->sweeps > 1);
    for (std::size_t j = 0; j < n; ++j) {
        const auto v = corner->vectors.column(j);
        NEAR(a * v, v * corner->values[j], 2e-12);
    }
}
CH_TEST(iteration_bezier_bounded_float) {
    iteration_hotpaths::curves<float, 4>();
    iteration_hotpaths::curves<float, 8>();
    iteration_hotpaths::curves<float, 16>();
}
CH_TEST(iteration_bezier_bounded_double) {
    iteration_hotpaths::curves<double, 5>();
    iteration_hotpaths::curves<double, 16>();
    iteration_hotpaths::curves<double, 32>();
    constexpr auto curve = [] {
        bezier<double, 2, 5> c;
        for (std::size_t i = 0; i < 6; ++i)
            c.control[i] = vec2d{double(i), double(i) * 2};
        return c;
    }();
    static_assert(curve.evaluate(0.5) == vec2d{2.5, 5});
    constexpr auto halves = curve.split(0.5);
    static_assert(halves.first.control.back() == halves.second.control.front());
    static_assert(halves.second.control.back() == curve.control.back());
    constexpr bezier<double, 2, 0> point{{vec2d{2, 3}}};
    static_assert(point.split(0.4).first.control == point.control);
    static_assert(point.split(0.4).second.control == point.control);
}
CH_TEST(iteration_matmul_tile_tail) {
    mat<double, 65, 67> a;
    mat<double, 67, 7> b;
    for (double &v : a.elements)
        v = test::sample<double>();
    for (double &v : b.elements)
        v = test::sample<double>();
    const auto product = a * b;
    for (std::size_t i = 0; i < 65; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            long double expected{};
            for (std::size_t k = 0; k < 67; ++k)
                expected += static_cast<long double>(a(i, k)) * b(k, j);
            NEAR(product(i, j), double(expected), 2e-12);
        }
    constexpr auto identity = mat<double, 65, 65>::identity();
    constexpr auto column = [] {
        mat<double, 65, 1> result;
        for (std::size_t i = 0; i < 65; ++i)
            result(i, 0) = double(i);
        return result;
    }();
    static_assert(identity * column == column);
}
CH_TEST(iteration_matmul_multi_column_tiles) {
    const auto check = []<class T, std::size_t R, std::size_t C>() {
        constexpr std::size_t K = 33;
        mat<T, R, K> a;
        mat<T, K, C> b;
        for (std::size_t i = 0; i < a.elements.size(); ++i)
            a.elements[i] = T(i % 13) - T(6);
        for (std::size_t i = 0; i < b.elements.size(); ++i)
            b.elements[i] = T(i % 11) - T(5);
        const auto product = a * b;
        for (std::size_t j = 0; j < C; ++j)
            for (std::size_t i = 0; i < R; ++i) {
                T expected{};
                for (std::size_t k = 0; k < K; ++k)
                    expected += a(i, k) * b(k, j);
                CHECK(product(i, j) == expected);
            }
    };
    check.template operator()<float, 32, 2>();
    check.template operator()<float, 48, 4>();
    check.template operator()<double, 40, 6>();
    check.template operator()<double, 40, 7>();
}
CH_TEST(iteration_single_span_spline) {
    bezier<double, 3, 8> curve;
    for (std::size_t i = 0; i < curve.control.size(); ++i)
        curve.control[i] = vec3d{double(i), double(i % 3), -double(i)};
    std::array<double, 9> weights;
    weights.fill(1);
    for (double radius : {1.0, 1e-200, 1e308}) {
        std::array<double, 18> knots;
        std::fill_n(knots.begin(), 9, -radius);
        std::fill_n(knots.begin() + 9, 9, radius);
        const auto spline = bspline_view<double, 3, 8>::create(curve.control, knots);
        const auto rational = nurbs_view<double, 3, 8>::create(curve.control, weights, knots);
        CHECK(spline && rational);
        for (double t : {0.0, 0.1, 0.5, 0.9, 1.0}) {
            const double u = (2 * t - 1) * radius;
            const auto value = spline->evaluate(u), projected = rational->evaluate(u);
            const auto derivative = spline->derivative(u);
            CHECK(value && projected && derivative);
            NEAR(*value, curve.evaluate(t), 2e-12);
            NEAR(*projected, curve.evaluate(t), 2e-12);
            NEAR(*derivative * radius, curve.derivative().evaluate(t) / 2.0, 2e-12);
        }
    }
    // The same number of knots is insufficient: an unclamped cubic span is
    // a uniform B-spline, whose value at u=3 uses weights 1/6, 4/6, 1/6, 0.
    const std::array<vec2d, 4> control{vec2d{6, 0}, vec2d{0, 6}, vec2d{12, 12}, vec2d{99, 99}};
    const std::array<double, 8> knots{0, 1, 2, 3, 4, 5, 6, 7};
    const auto uniform = bspline_view<double, 2, 3>::create(control, knots);
    CHECK(uniform);
    NEAR(*uniform->evaluate(3), vec2d{3, 6}, 2e-12);
}
CH_TEST(iteration_qr_pivot_column) {
    auto diagonal = mat<double, 17, 17>::identity() * (std::numeric_limits<double>::max() * 0.75);
    const auto large = factor_qr(diagonal);
    CHECK(large);
    NEAR(large->q * (large->r / diagonal(0, 0)), (mat<double, 17, 17>::identity()), 2e-12);
    mat<double, 9, 3> rank_deficient;
    for (std::size_t i = 0; i < 9; ++i) {
        rank_deficient(i, 1) = double(i + 1);
        rank_deficient(i, 2) = double(i % 3);
    }
    const auto qr = factor_qr(rank_deficient);
    CHECK(qr);
    NEAR(qr->q * qr->r, rank_deficient, 2e-12);
    NEAR(transpose(qr->q) * qr->q, (mat<double, 9, 9>::identity()), 2e-12);
}
