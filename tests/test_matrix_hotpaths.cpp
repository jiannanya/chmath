#include "test.hpp"
#include <chmath/matrix/matrix.hpp>

using namespace chm;
namespace matrix_hotpaths {
template <floating T, std::size_t R, std::size_t C> void multiply() {
    for (int trial = 0; trial < 20; ++trial) {
        mat<T, R, C> a;
        vec<T, C> b;
        for (T &v : a.elements)
            v = test::sample<T>(T(-10), T(10));
        for (T &v : b.elements)
            v = test::sample<T>(T(-10), T(10));
        const auto actual = a * b;
        for (std::size_t i = 0; i < R; ++i) {
            long double expected = 0;
            for (std::size_t j = 0; j < C; ++j)
                expected += static_cast<long double>(a(i, j)) * b[j];
            NEAR(actual[i], T(expected), epsilon<T> * T(C * 100));
        }
    }
}
} // namespace matrix_hotpaths

CH_TEST(matrix_hotpath_matvec_rectangular) {
    matrix_hotpaths::multiply<float, 5, 1>();
    matrix_hotpaths::multiply<float, 8, 3>();
    matrix_hotpaths::multiply<float, 17, 1>();
    matrix_hotpaths::multiply<float, 17, 9>();
    matrix_hotpaths::multiply<double, 5, 7>();
    matrix_hotpaths::multiply<double, 16, 16>();
    matrix_hotpaths::multiply<double, 32, 32>();
    matrix_hotpaths::multiply<long double, 9, 5>();
}
CH_TEST(matrix_hotpath_matvec_constexpr) {
    constexpr auto a = mat<int, 8, 8>::identity();
    constexpr vec<int, 8> b{3};
    static_assert(a * b == b);
    constexpr auto c = mat<double, 17, 17>::identity();
    constexpr vec<double, 17> d{2.5};
    static_assert(c * d == d);
    CHECK(a * b == b);
    CHECK(c * d == d);
}
CH_TEST(matrix_hotpath_matvec_extremes) {
    const double tiny = std::numeric_limits<double>::denorm_min();
    auto a = mat<double, 17, 3>{};
    for (std::size_t i = 0; i < 17; ++i) {
        a(i, 0) = 1e300;
        a(i, 1) = -1e300;
        a(i, 2) = tiny;
    }
    CHECK(a * vec3d{1} == vec<double, 17>{tiny});
    mat<double, 17, 1> zeros;
    for (double &v : zeros.elements)
        v = -0.0;
    for (double v : (zeros * vec<double, 1>{1}).elements)
        CHECK(std::signbit(v));
    a(0, 0) = std::numeric_limits<double>::infinity();
    a(1, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto result = a * vec3d{1};
    CHECK(std::isinf(result[0]));
    CHECK(std::isnan(result[1]));
    CHECK(result[2] == tiny);
}
