#include "test.hpp"
#include <chmath/numeric/decomposition.hpp>

using namespace chm;
namespace numeric_hotpaths {
template <floating T, std::size_t R, std::size_t C> void fitting() {
    const T tol = std::same_as<T, float> ? T(2e-4) : T(2e-12);
    for (int trial = 0; trial < 20; ++trial) {
        mat<T, R, C> a;
        vec<T, C> expected;
        vec<T, R> noise;
        for (T &v : a.elements)
            v = test::sample<T>(T(-1), T(1));
        for (T &v : expected.elements)
            v = test::sample<T>();
        for (T &v : noise.elements)
            v = test::sample<T>(T(-0.01), T(0.01));
        const auto b = a * expected;
        const auto x = least_squares(a, b);
        CHECK(x);
        NEAR(*x, expected, tol);
        const auto fit = least_squares(a, b + noise);
        CHECK(fit);
        // Orthogonality of the residual characterizes the least-squares solution.
        NEAR(transpose(a) * (a * *fit - b - noise), vec<T, C>{}, tol * T(R));
        const auto qr = factor_qr(a);
        CHECK(qr);
        NEAR(qr->q * qr->r, a, tol);
        NEAR(transpose(qr->q) * qr->q, (mat<T, R, R>::identity()), tol);
    }
}
template <floating T, std::size_t N> void lu_residuals() {
    const T tol = std::same_as<T, float> ? T(3e-4) : T(3e-12);
    for (int trial = 0; trial < 20; ++trial) {
        mat<T, N, N> a;
        for (T &v : a.elements)
            v = test::sample<T>(T(-1), T(1));
        for (std::size_t i = 0; i < N; ++i)
            a(i, i) += T(N);
        // Force row interchanges as well as nontrivial elimination.
        for (std::size_t j = 0; j < N; ++j)
            std::swap(a(0, j), a(N - 1, j));
        const auto lu = factor_lu(a);
        CHECK(lu);
        mat<T, N, N> l = mat<T, N, N>::identity(), u, pa;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) {
                (i > j ? l(i, j) : u(i, j)) = lu->factors(i, j);
                pa(i, j) = a(lu->permutation[i], j);
            }
        NEAR(l * u, pa, tol);
        NEAR(a * lu->solve(mat<T, N, N>::identity()), (mat<T, N, N>::identity()), tol);
    }
}
} // namespace numeric_hotpaths

CH_TEST(numeric_hotpath_least_squares_float_tall) {
    numeric_hotpaths::fitting<float, 8, 3>();
    numeric_hotpaths::fitting<float, 32, 4>();
    numeric_hotpaths::fitting<float, 37, 17>();
}
CH_TEST(numeric_hotpath_least_squares_double_tall) {
    numeric_hotpaths::fitting<double, 32, 4>();
    numeric_hotpaths::fitting<double, 64, 8>();
    numeric_hotpaths::fitting<double, 32, 18>();
}
CH_TEST(numeric_hotpath_least_squares_square_and_singleton) {
    numeric_hotpaths::fitting<double, 1, 1>();
    numeric_hotpaths::fitting<double, 8, 8>();
}
CH_TEST(numeric_hotpath_least_squares_scaling_and_failures) {
    const auto a =
        mat<double, 4, 2>::from_rows({vec2d{1, 0}, vec2d{1, 1}, vec2d{1, 2}, vec2d{1, 3}});
    for (double scale : {1e-200, 1.0, 1e200}) {
        const auto x = least_squares(a * scale, vec4d{1, 3, 5, 7} * scale);
        CHECK(x);
        NEAR(*x, vec2d{1, 2}, 1e-12);
    }
    const double huge = std::numeric_limits<double>::max() * 0.8;
    const auto x = least_squares(mat2d::identity(), vec2d{huge, -huge});
    CHECK(x);
    NEAR(*x / huge, vec2d{1, -1}, 1e-12);
    const auto projected = least_squares(
        mat<double, 2, 1>::from_rows({vec<double, 1>{0}, vec<double, 1>{1}}), vec2d{huge, huge});
    CHECK(projected);
    NEAR((*projected)[0] / huge, 1.0, 1e-12);
    auto deficient = a;
    deficient.set_column(1, a.column(0));
    CHECK(!least_squares(deficient, vec4d{1}));
    deficient.set_column(0, vec4d{});
    CHECK(!least_squares(deficient, vec4d{1}));
    CHECK(!least_squares(a, vec4d{1}, -1.0));
    CHECK(!least_squares(a, vec4d{1}, std::numeric_limits<double>::infinity()));
    CHECK(!least_squares(a, vec4d{std::numeric_limits<double>::quiet_NaN()}));
    deficient(0, 0) = std::numeric_limits<double>::infinity();
    CHECK(!least_squares(deficient, vec4d{1}));
    auto threshold = mat<double, 8, 2>{};
    threshold(0, 0) = 1;
    threshold(1, 1) = 1e-8;
    CHECK(!least_squares(threshold, vec<double, 8>{1}, 1e-7));
    CHECK(least_squares(threshold, vec<double, 8>{1}, 1e-9));
}
CH_TEST(numeric_hotpath_tall_single_column) {
    const auto check = []<floating T, std::size_t R>() {
        mat<T, R, 1> a;
        vec<T, R> b;
        const T large = std::numeric_limits<T>::max() * T(0.8);
        const T tol = T(16) * std::numeric_limits<T>::epsilon();
        CHECK(!least_squares(a, b));
        a(0, 0) = T(1);
        b[0] = large;
        // Doubling the projected first entry would overflow.
        auto x = least_squares(a, b);
        CHECK(x);
        NEAR((*x)[0] / large, T(1), tol);
        CHECK(!least_squares(a, b, T(1)));
        a(0, 0) = -T(0);
        a(R - 1, 0) = T(1);
        b[R - 1] = -large;
        // The dot product itself overflows before rescaling the RHS.
        x = least_squares(a, b);
        CHECK(x);
        NEAR((*x)[0] / large, T(-1), tol);
        a(R - 1, 0) = std::numeric_limits<T>::infinity();
        CHECK(!least_squares(a, b));
    };
    check.template operator()<float, 128>();
    check.template operator()<double, 320>();
    check.template operator()<double, 193>();
}
CH_TEST(numeric_hotpath_tall_least_squares) {
    const auto check = []<floating T, std::size_t R, std::size_t C>() {
        mat<T, R, C> a;
        vec<T, C> expected;
        for (std::size_t j = 0; j < C; ++j) {
            expected[j] = T(j) - T(2.5);
            for (std::size_t i = 0; i < R; ++i)
                a(i, j) = T((i + 3) * (j + 1) % 17) / T(32);
            a(R - 1 - j, j) += T(2);
        }
        const auto original = a;
        const auto b = a * expected;
        const auto x = least_squares(a, b);
        CHECK(x && a == original);
        NEAR(*x, expected, std::same_as<T, float> ? T(2e-4) : T(2e-12));
        a.set_column(C / 2, vec<T, R>{});
        CHECK(!least_squares(a, b, T(0)));
        a = original;
        a.set_column(0, vec<T, R>{});
        CHECK(!least_squares(a, b));
        a = original;
        a.set_column(C - 1, vec<T, R>{std::numeric_limits<T>::max()});
        CHECK(!least_squares(a, b));
    };
    check.template operator()<float, 129, 3>();
    check.template operator()<float, 128, 11>();
    check.template operator()<double, 256, 8>();
}
CH_TEST(numeric_hotpath_lu_large_float) {
    numeric_hotpaths::lu_residuals<float, 5>();
    numeric_hotpaths::lu_residuals<float, 16>();
    numeric_hotpaths::lu_residuals<float, 66>();
}
CH_TEST(numeric_hotpath_lu_large_double) {
    numeric_hotpaths::lu_residuals<double, 8>();
    numeric_hotpaths::lu_residuals<double, 32>();
    numeric_hotpaths::lu_residuals<double, 35>();
}
CH_TEST(numeric_hotpath_upper_triangular) {
    const auto check = []<floating T, std::size_t N>() {
        using M = mat<T, N, N>;
        M a = M::identity();
        vec<T, N> b;
        mat<T, N, 5> rhs;
        for (std::size_t i = 0; i < N; ++i) {
            if (i + 1 < N)
                a(i, i + 1) = T(-0.25);
            b[i] = T(i % 7) - T(3);
            for (std::size_t j = 0; j < 5; ++j)
                rhs(i, j) = b[i] + T(j);
        }
        a(0, N - 1) = T(4);
        const auto lu = factor_lu(a);
        CHECK(lu && lu->parity == 1 && lu->factors == a && determinant(a) == T(1));
        for (std::size_t i = 0; i < N; ++i)
            CHECK(lu->permutation[i] == i);
        const auto x = solve(a, b);
        const auto y = solve(a, rhs);
        const auto inv = inverse(a);
        CHECK(x && *x == lu->solve(b));
        CHECK(y && *y == lu->solve(rhs));
        CHECK(inv && *inv == lu->solve(M::identity()));
        CHECK(!factor_lu(a, T(0.25)) && !inverse(a, T(0.25)));
        CHECK(!solve(a, b, T(0.25)) && !solve(a, rhs, T(0.25)));
        CHECK(factor_lu(a, std::nextafter(T(0.25), T(0))));
        // A negative zero can change sign under an otherwise empty update.
        a(1, 3) = -T(0);
        a(0, 3) = T(-1);
        const auto signed_lu = factor_lu(a);
        CHECK(signed_lu && !std::signbit(signed_lu->factors(1, 3)));
        a(7, 7) = T(0.125);
        a(N - 4, 7) = T(2);
        const auto pivoted = factor_lu(a);
        CHECK(pivoted && pivoted->permutation[7] == N - 4);
        // Reverse column updates overflow before the two terms cancel.
        a = M::identity();
        a(0, N - 2) = T(1);
        a(0, N - 1) = T(-1);
        b[0] = b[N - 2] = b[N - 1] = std::numeric_limits<T>::max();
        rhs.set_column(4, b);
        const auto retry = solve(a, rhs);
        CHECK(solve(a, b) == b);
        CHECK(retry && retry->column(4) == b);
        a(2, N - 1) = std::numeric_limits<T>::infinity();
        CHECK(!factor_lu(a) && !solve(a, b) && !inverse(a));
        CHECK(std::isnan(determinant(a)));
    };
    check.template operator()<float, 97>();
    check.template operator()<double, 128>();
}
CH_TEST(numeric_hotpath_lu_large_tiny_and_constexpr) {
    constexpr auto lu = factor_lu(mat<double, 16, 16>::identity());
    static_assert(lu && lu->solve(vec<double, 16>{1}) == vec<double, 16>{1});
    const auto a = mat<double, 16, 16>::identity() * 1e-310;
    const auto tiny = factor_lu(a);
    CHECK(tiny);
    NEAR(tiny->solve(vec<double, 16>{1e-310}), (vec<double, 16>{1}), 1e-12);
}

namespace numeric_hotpaths {
template <floating T, std::size_t N> void cholesky_residuals() {
    const T tol = std::same_as<T, float> ? T(3e-4) : T(3e-12);
    for (int trial = 0; trial < 10; ++trial) {
        mat<T, N, N> source;
        for (T &v : source.elements)
            v = test::sample<T>(T(-1), T(1));
        const auto a = source * transpose(source) + mat<T, N, N>::identity();
        for (T scale : {std::numeric_limits<T>::min() * T(16), T(1),
                        std::numeric_limits<T>::max() / T(N * N * 16)}) {
            const auto l = cholesky(a * scale);
            CHECK(l);
            const auto normalized = *l / std::sqrt(scale);
            NEAR(normalized * transpose(normalized), a, tol);
            for (std::size_t j = 0; j < N; ++j) {
                CHECK((*l)(j, j) > T(0));
                for (std::size_t i = 0; i < j; ++i)
                    CHECK((*l)(i, j) == T(0));
            }
        }
    }
    auto a = mat<T, N, N>::identity();
    a(N - 1, N - 1) = T(0);
    CHECK(!cholesky(a));
    a(N - 1, N - 1) = T(-1);
    CHECK(!cholesky(a));
    a = mat<T, N, N>::identity();
    a(1, 0) = T(0.25);
    CHECK(!cholesky(a));
    // Exact rows and one nearly symmetric row. Symmetry is tested after
    // normalization, and the factor must use the original lower triangle.
    a = mat<T, N, N>{T(4)};
    a(0, N - 1) = T(4) * epsilon<T>;
    const auto within = cholesky(a, epsilon<T>);
    CHECK((within && *within == mat<T, N, N>{T(2)}));
    a(0, N - 1) *= T(2);
    CHECK(!cholesky(a, epsilon<T>));
    a = mat<T, N, N>::identity();
    a(N - 1, N - 1) = epsilon<T> / T(2);
    CHECK(!cholesky(a));
    CHECK(cholesky(a, T(0)));
    a(0, 0) = std::numeric_limits<T>::quiet_NaN();
    CHECK(!cholesky(a));
    a(0, 0) = std::numeric_limits<T>::infinity();
    CHECK(!cholesky(a));
}
template <floating T> void scaled_reflectors() {
    constexpr std::size_t rows = 17, columns = 5;
    const T tol = std::same_as<T, float> ? T(4e-4) : T(4e-12);
    mat<T, rows, columns> a;
    for (T &v : a.elements)
        v = test::sample<T>(T(-1), T(1));
    // Include both pivot signs and zero prefixes/trailing rows.
    a(0, 0) = T(-1);
    for (std::size_t j = 0; j < columns; ++j)
        a(rows - 1, j) = T(0);
    const vec<T, columns> expected{T(0.5)};
    for (T scale : {std::numeric_limits<T>::min() * T(16), T(1),
                    std::numeric_limits<T>::max() / T(1024)}) {
        const auto scaled = a * scale;
        const auto qr = factor_qr(scaled);
        CHECK(qr);
        NEAR(qr->q * (qr->r / scale), a, tol);
        NEAR(transpose(qr->q) * qr->q, (mat<T, rows, rows>::identity()), tol);
        const auto x = least_squares(scaled, scaled * expected);
        CHECK(x);
        NEAR(*x, expected, tol);
    }
    a.set_column(0, {});
    a.set_column(columns - 1, a.column(1));
    const auto qr = factor_qr(a);
    CHECK(qr);
    NEAR(qr->q * qr->r, a, tol);
    NEAR(transpose(qr->q) * qr->q, (mat<T, rows, rows>::identity()), tol);
    CHECK(!least_squares(a, vec<T, rows>{T(1)}));
}
} // namespace numeric_hotpaths

CH_TEST(numeric_hotpath_cholesky_column_float) {
    numeric_hotpaths::cholesky_residuals<float, 5>();
    numeric_hotpaths::cholesky_residuals<float, 17>();
}
CH_TEST(numeric_hotpath_cholesky_column_double) {
    numeric_hotpaths::cholesky_residuals<double, 8>();
    numeric_hotpaths::cholesky_residuals<double, 32>();
}
CH_TEST(numeric_hotpath_reflector_scaled_float) {
    numeric_hotpaths::scaled_reflectors<float>();
}
CH_TEST(numeric_hotpath_reflector_scaled_double) {
    numeric_hotpaths::scaled_reflectors<double>();
    numeric_hotpaths::scaled_reflectors<long double>();
}

CH_TEST(numeric_hotpath_tall_qr_reflector_tails) {
    const auto check = []<class T, std::size_t R>() {
        constexpr std::size_t C = 7;
        const T tol = std::same_as<T, float> ? T(1e-4) : T(1e-12);
        mat<T, R, C> a;
        for (T &v : a.elements)
            v = test::sample<T>(T(-1), T(1));
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                a.set_column(0, {});
                a.set_column(C - 1, a.column(1));
            }
            const auto qr = factor_qr(a);
            CHECK(qr);
            NEAR(qr->q * qr->r, a, tol);
            for (std::size_t j = 0; j < C; ++j)
                for (std::size_t i = j + 1; i < R; ++i)
                    CHECK(qr->r(i, j) == T(0));
            // Check orthogonality without constructing a second full square matrix.
            for (std::size_t i : {std::size_t(0), C - 1, R / 2, R - 1})
                for (std::size_t j = 0; j < R; ++j)
                    NEAR(dot(qr->q.column(i), qr->q.column(j)), T(i == j), tol);
        }
        a(R - 1, C - 1) = std::numeric_limits<T>::infinity();
        CHECK(!factor_qr(a));
    };
    check.template operator()<double, 128>();
    check.template operator()<float, 257>();
}

CH_TEST(numeric_hotpath_positive_diagonal_factorizations) {
    const auto check = []<class T, std::size_t N>() {
        using M = mat<T, N, N>;
        M a;
        for (std::size_t i = 0; i < N; ++i)
            a(i, i) = T(1 + i % 4) / T(2);
        const auto lu = factor_lu(a);
        const auto inv = inverse(a);
        const auto l = cholesky(a);
        CHECK(lu && inv && l);
        CHECK(lu->factors == a && lu->parity == 1);
        CHECK(lu->determinant() == determinant(a));
        for (std::size_t j = 0; j < N; ++j) {
            CHECK(lu->permutation[j] == j);
            CHECK((*inv)(j, j) == T(1) / a(j, j));
            for (std::size_t i = 0; i < N; ++i)
                if (i != j)
                    CHECK((*inv)(i, j) == 0 && (*l)(i, j) == 0);
        }
        NEAR(*l * transpose(*l), a, epsilon<T>);
        CHECK(!factor_lu(a, T(1)) && !inverse(a, T(1)));
        CHECK(!cholesky(a, T(0.25)));
        CHECK(!inverse(a, std::numeric_limits<T>::quiet_NaN()));
        CHECK(!inverse(a, T(-1)));
        a(N - 1, N - 1) = std::numeric_limits<T>::denorm_min();
        CHECK(factor_lu(a));
        CHECK(!inverse(a));
        a(N - 1, N - 1) = std::numeric_limits<T>::infinity();
        CHECK(!factor_lu(a) && !inverse(a) && !cholesky(a));
        CHECK(std::isnan(determinant(a)));
    };
    check.template operator()<float, 33>();
    check.template operator()<double, 32>();
}
CH_TEST(numeric_hotpath_diagonal_check_interior_entries) {
    using M = mat<double, 32, 32>;
    auto a = M::identity();
    a(21, 7) = -0.0;
    const auto lu = factor_lu(a);
    CHECK(lu && std::signbit(lu->factors(21, 7)));
    a(21, 7) = 0.25;
    const auto inv = inverse(a);
    CHECK(inv && (*inv)(21, 7) == -0.25);
    CHECK(!cholesky(a));
    a(7, 21) = 0.25;
    CHECK(determinant(a) == 0.9375);
    const auto l = cholesky(a);
    CHECK(l);
    NEAR(*l * transpose(*l), a, epsilon<double>);
    a(7, 21) = std::numeric_limits<double>::quiet_NaN();
    CHECK(!factor_lu(a) && !inverse(a) && !cholesky(a));
}

CH_TEST(numeric_hotpath_direct_diagonal_solve) {
    const auto check = []<class T, std::size_t N>() {
        mat<T, N, N> a;
        mat<T, N, 7> rhs;
        vec<T, N> b;
        for (std::size_t i = 0; i < N; ++i) {
            a(i, i) = T(i + 2) / T(17);
            b[i] = T(i) - T(4);
            for (std::size_t j = 0; j < 7; ++j)
                rhs(i, j) = b[i] - T(j);
        }
        const auto compare = [&] {
            const auto lu = factor_lu(a);
            const auto x = solve(a, b);
            const auto y = solve(a, rhs);
            CHECK(lu && x && y);
            const auto ref = lu->solve(b);
            const auto refs = lu->solve(rhs);
            CHECK(*x == ref && *y == refs);
            for (std::size_t i = 0; i < N; ++i) {
                CHECK(std::signbit((*x)[i]) == std::signbit(ref[i]));
                for (std::size_t j = 0; j < 7; ++j)
                    CHECK(std::signbit((*y)(i, j)) == std::signbit(refs(i, j)));
            }
        };
        compare();
        CHECK(!solve(a, b, T(1)) && !solve(a, rhs, T(1)));
        CHECK(!solve(a, b, T(-1)) && !solve(a, rhs, std::numeric_limits<T>::quiet_NaN()));
        a(3, 3) = std::numeric_limits<T>::denorm_min();
        CHECK(!solve(a, b) && !solve(a, rhs));
        b[3] = a(3, 3);
        for (std::size_t j = 0; j < 7; ++j)
            rhs(3, j) = T(j) * b[3];
        compare();
        b[4] = rhs(4, 0) = -T(0);
        compare();
        a(N - 2, 7) = T(0.5);
        compare();
        b[1] = rhs(1, 3) = std::numeric_limits<T>::infinity();
        CHECK(!solve(a, b) && !solve(a, rhs));
    };
    check.template operator()<float, 32>();
    check.template operator()<double, 65>();
}

CH_TEST(numeric_hotpath_large_diagonal_eigen) {
    using M = mat<double, 64, 64>;
    M a;
    auto e = symmetric_eigen(a);
    CHECK(e && e->converged && e->sweeps == 0 && e->vectors == M::identity());
    for (std::size_t i = 0; i < 64; ++i)
        a(i, i) = double((63 - i) % 11) - 3;
    a(13, 19) = -0.0;
    e = symmetric_eigen(a, 0.0, 0);
    CHECK(e && e->converged && e->sweeps == 0);
    CHECK(std::is_sorted(e->values.elements.begin(), e->values.elements.end()));
    CHECK(transpose(e->vectors) * e->vectors == M::identity());
    for (std::size_t j = 0; j < 64; ++j)
        for (std::size_t i = 0; i < 64; ++i)
            if (e->vectors(i, j) != 0)
                CHECK(e->values[j] == (a(i, i) / 7.0) * 7.0);
    CHECK(!symmetric_eigen(a, -1.0));
    a(61, 62) = a(62, 61) = 0.125;
    e = symmetric_eigen(a);
    CHECK(e && e->converged && e->sweeps > 0);
    NEAR(transpose(e->vectors) * e->vectors, M::identity(), 1e-12);
    a(62, 61) = std::numeric_limits<double>::infinity();
    CHECK(!symmetric_eigen(a));
    a(62, 61) = 0.125;
    a(4, 4) = std::numeric_limits<double>::quiet_NaN();
    CHECK(!symmetric_eigen(a));
    a(61, 62) = a(62, 61) = 0.0;
    CHECK(!symmetric_eigen(a));
}
