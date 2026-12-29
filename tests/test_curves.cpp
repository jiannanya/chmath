#include "test.hpp"
#include <chmath/curves/curves.hpp>
#include <chmath/curves/polynomial.hpp>

using namespace chm;
constexpr bezier<double, 2, 1> constexpr_line{{vec2d{1, 2}, vec2d{3, 4}}};
static_assert(constexpr_line.evaluate(0.5) == vec2d{2, 3});

CH_TEST(bezier_evaluation_split_and_derivative) {
    const bezier<double, 3, 3> curve{
        {vec3d{0, 0, 0}, vec3d{1, 3, 0}, vec3d{3, 2, 1}, vec3d{4, 0, 2}}};
    CHECK(curve.evaluate(0) == curve.control[0]);
    CHECK(curve.evaluate(1) == curve.control[3]);
    const auto d = curve.derivative();
    CHECK(d.evaluate(0) == (curve.control[1] - curve.control[0]) * 3.0);
    for (int i = 0; i <= 100; ++i) {
        const double t = double(i) / 100;
        const auto v = curve.evaluate(t);
        const double s = 1 - t;
        const auto reference = curve.control[0] * (s * s * s) + curve.control[1] * (3 * s * s * t) +
                               curve.control[2] * (3 * s * t * t) + curve.control[3] * (t * t * t);
        NEAR(v, reference, 1e-12);
        const double h = 1e-5;
        NEAR(d.evaluate(t), (curve.evaluate(t + h) - curve.evaluate(t - h)) / (2 * h), 1e-8);
        const auto [left, right] = curve.split(0.3);
        NEAR(left.evaluate(t), curve.evaluate(0.3 * t), 1e-12);
        NEAR(right.evaluate(t), curve.evaluate(0.3 + 0.7 * t), 1e-12);
    }
    const bezier<double, 3, 0> constant{{vec3d{1, 2, 3}}};
    CHECK(constant.evaluate(0.9) == vec3d{1, 2, 3});
    CHECK(hermite(vec2d{1, 2}, vec2d{3, 4}, vec2d{5, 6}, vec2d{7, 8}, 0.0) == vec2d{1, 2});
    CHECK(hermite(vec2d{1, 2}, vec2d{3, 4}, vec2d{5, 6}, vec2d{7, 8}, 1.0) == vec2d{5, 6});
    CHECK(catmull_rom(vec2d{0, 0}, vec2d{1, 1}, vec2d{2, 0}, vec2d{3, 1}, 0.0) == vec2d{1, 1});
    CHECK(catmull_rom(vec2d{0, 0}, vec2d{1, 1}, vec2d{2, 0}, vec2d{3, 1}, 1.0) == vec2d{2, 0});
}
CH_TEST(bezier_patch_and_partials) {
    bezier_patch<double, 3, 1, 1> patch;
    patch.control = {std::array{vec3d{0, 0, 0}, vec3d{2, 0, 0}},
                     std::array{vec3d{0, 3, 0}, vec3d{2, 3, 2}}};
    NEAR(patch.evaluate(0.5, 0.5), vec3d{1, 1.5, 0.5}, 1e-14);
    NEAR(patch.derivative_u(0.5, 0.5), vec3d{2, 0, 1}, 1e-14);
    NEAR(patch.derivative_v(0.5, 0.5), vec3d{0, 3, 1}, 1e-14);

    // Linear controls give an exact reference through repeated reductions.
    bezier_patch<double, 2, 64, 1> wide;
    for (std::size_t i = 0; i <= 64; ++i) {
        wide.control[0][i] = {double(i), 0};
        wide.control[1][i] = {double(i), 2};
    }
    bezier_patch<double, 2, 1, 64> tall;
    for (std::size_t j = 0; j <= 64; ++j)
        tall.control[j] = {wide.control[0][j], wide.control[1][j]};
    const bezier<double, 2, 64> row{wide.control[0]};
    for (double u : {-0.25, 0.0, 0.5, 1.0, 1.25}) {
        const auto sample = row.evaluate_with_derivative(u);
        CHECK(sample.position == vec2d{64 * u, 0});
        CHECK(sample.derivative == vec2d{64, 0});
        CHECK(wide.evaluate(u, 0.5) == vec2d{64 * u, 1});
        CHECK(wide.derivative_u(u, 0.5) == vec2d{64, 0});
        CHECK(tall.evaluate(0.5, u) == vec2d{64 * u, 1});
        CHECK(tall.derivative_u(0.5, u) == vec2d{0, 2});
        CHECK(tall.derivative_v(0.5, u) == vec2d{64, 0});
    }
    const auto [left, right] = row.split(1.0);
    CHECK(left.control == row.control);
    for (const auto &point : right.control)
        CHECK(point == row.control.back());
}
CH_TEST(bspline_matches_bezier_and_derivative) {
    const std::array control{vec3d{0, 0, 0}, vec3d{1, 3, 0}, vec3d{3, 2, 1}, vec3d{4, 0, 2}};
    const std::array<double, 8> knots{0, 0, 0, 0, 1, 1, 1, 1};
    const auto spline = bspline_view<double, 3, 3>::create(control, knots);
    CHECK(spline);
    CHECK(spline->domain_min() == 0 && spline->domain_max() == 1);
    const bezier<double, 3, 3> b{control};
    for (int i = 0; i <= 100; ++i) {
        const double t = double(i) / 100;
        CHECK(spline->evaluate(t));
        NEAR(*spline->evaluate(t), b.evaluate(t), 1e-12);
        CHECK(spline->derivative(t));
        NEAR(*spline->derivative(t), b.derivative().evaluate(t), 1e-12);
    }
    CHECK(!spline->evaluate(-0.1));
    CHECK(!spline->evaluate(1.1));
    CHECK(!spline->evaluate(std::numeric_limits<double>::quiet_NaN()));
    CHECK(!spline->derivative(2.0));
    const std::array<double, 8> bad{0, 0, 0, 0, 0, 1, 1, 1};
    CHECK(!bspline_view<double, 3, 3>::create(control, bad));
    auto unordered = knots;
    unordered[5] = -1;
    CHECK(!bspline_view<double, 3, 3>::create(control, unordered));
    CHECK(!bspline_view<double, 3, 3>::create(control, std::span<const double>{knots}.first(7)));
}
CH_TEST(bspline_repeated_knots_and_nonclamped) {
    const std::array control{vec2d{0, 0}, vec2d{1, 1}, vec2d{2, 0}, vec2d{3, 1}, vec2d{4, 0}};
    const std::array<double, 8> knots{0, 0, 0, 0.5, 0.5, 1, 1, 1};
    const auto spline = bspline_view<double, 2, 2>::create(control, knots);
    CHECK(spline);
    NEAR(*spline->evaluate(0.5), control[2], 1e-12);
    for (double t : {0.1, 0.3, 0.7, 0.9})
        NEAR(*spline->derivative(t),
             (*spline->evaluate(t + 1e-6) - *spline->evaluate(t - 1e-6)) / (2e-6), 1e-8);
    const std::array<double, 8> uniform{0, 1, 2, 3, 4, 5, 6, 7};
    const auto open = bspline_view<double, 2, 2>::create(control, uniform);
    CHECK(open);
    NEAR(*open->evaluate(2.0), (control[0] + control[1]) / 2.0, 1e-12);
    NEAR(*open->evaluate(5.0), (control[3] + control[4]) / 2.0, 1e-12);
    // Both domain endpoints repeat inside the searchable knot range.
    const std::array<double, 8> repeated_ends{-1, 0, 0, 0, 1, 1, 1, 2};
    const auto single = bspline_view<double, 2, 2>::create(control, repeated_ends);
    CHECK(single);
    CHECK(single->evaluate(0) == control[1]);
    CHECK(single->evaluate(1) == control[3]);
    CHECK(single->derivative(0) == (control[2] - control[1]) * 2.);
    CHECK(single->derivative(1) == (control[3] - control[2]) * 2.);
    const std::array constant{vec2d{1, 2}, vec2d{3, 4}};
    const std::array<double, 3> steps{0, 1, 2};
    const auto degree0 = bspline_view<double, 2, 0>::create(constant, steps);
    CHECK(degree0);
    CHECK(degree0->evaluate(0.5) == constant[0]);
    CHECK(degree0->evaluate(1.0) == constant[1]);
    CHECK(degree0->evaluate(2.0) == constant[1]);
    const std::array linear{vec2d{0, 0}, vec2d{2, 4}};
    const std::array<double, 4> linear_knots{0, 0, 1, 1};
    const auto line = bspline_view<double, 2, 1>::create(linear, linear_knots);
    CHECK(line);
    CHECK(line->derivative(0.0) == vec2d{2, 4});
    CHECK(line->derivative(1.0) == vec2d{2, 4});
}
CH_TEST(degree_zero_spline_validated_float_controls) {
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float huge = std::numeric_limits<float>::max();
    const std::array control{vec2f{-0.0F, tiny}, vec2f{1, 2}, vec2f{huge, -0.0F}};
    const std::array weights{tiny, 1.0F, huge};
    const std::array knots{0.0F, 1.0F, 2.0F, 3.0F};
    const auto polynomial = bspline_view<float, 2, 0>::create(control, knots);
    const auto rational = nurbs_view<float, 2, 0>::create(control, weights, knots);
    CHECK(polynomial && rational);
    const auto check = [&](const auto &curve) {
        const auto first = curve.evaluate(0);
        CHECK(first && *first == control[0] && std::signbit((*first)[0]));
        CHECK(curve.evaluate(1) == control[1]);
        for (float t : {2.0F, 3.0F}) {
            const auto last = curve.evaluate(t);
            CHECK(last && *last == control[2] && std::signbit((*last)[1]));
        }
        CHECK(!curve.evaluate(-1));
        CHECK(!curve.evaluate(4));
        CHECK(!curve.evaluate(std::numeric_limits<float>::quiet_NaN()));
    };
    check(*polynomial);
    check(*rational);

    const auto single = nurbs_view<float, 2, 0>::create(
        std::span{control}.first<1>(), std::span{weights}.first<1>(), std::span{knots}.first<2>());
    CHECK(single && single->evaluate(0) == control[0] && single->evaluate(1) == control[0]);
    CHECK(!single->evaluate(2));
}
CH_TEST(nurbs_exact_quarter_circle) {
    const std::array control{vec2d{1, 0}, vec2d{1, 1}, vec2d{0, 1}};
    const std::array<double, 3> weights{1, std::sqrt(0.5), 1};
    const std::array<double, 6> knots{0, 0, 0, 1, 1, 1};
    const auto curve = nurbs_view<double, 2, 2>::create(control, weights, knots);
    CHECK(curve);
    CHECK(curve->domain_min() == 0 && curve->domain_max() == 1);
    CHECK(curve->evaluate(0) == control[0]);
    CHECK(curve->evaluate(1) == control[2]);
    for (int i = 0; i <= 100; ++i) {
        const auto p = curve->evaluate(double(i) / 100);
        CHECK(p);
        NEAR(length(*p), 1.0, 1e-12);
    }
    NEAR(*curve->evaluate(0.5), vec2d{std::sqrt(0.5), std::sqrt(0.5)}, 1e-12);
    const std::array<double, 3> huge{1e300, std::sqrt(0.5) * 1e300, 1e300};
    const auto same = nurbs_view<double, 2, 2>::create(control, huge, knots);
    CHECK(same);
    NEAR(*same->evaluate(0.3), *curve->evaluate(0.3), 1e-12);
    auto bad = weights;
    bad[0] = 0;
    CHECK(!nurbs_view<double, 2, 2>::create(control, bad, knots));
    bad[0] = -1;
    CHECK(!nurbs_view<double, 2, 2>::create(control, bad, knots));
    CHECK(!nurbs_view<double, 2, 2>::create(control, std::span<const double>{weights}.first(2),
                                            knots));
    CHECK(!curve->evaluate(-1));
    const std::array<double, 3> ones{1, 1, 1};
    const auto polynomial = nurbs_view<double, 2, 2>::create(control, ones, knots);
    CHECK(polynomial);
    NEAR(*polynomial->evaluate(0.7), (bezier<double, 2, 2>{control}.evaluate(0.7)), 1e-12);
}

CH_TEST(spline_knot_validation_windows) {
    const auto check = []<std::size_t Degree, std::size_t Count>() {
        std::array<vec3d, Count> points{};
        std::array<double, Count> weights;
        weights.fill(1);
        std::array<double, Count + Degree + 1> knots;
        for (std::size_t i = 0; i < knots.size(); ++i)
            knots[i] = static_cast<double>(i / (Degree + 1));
        const auto verify = [&](bool valid) {
            CHECK((bspline_view<double, 3, Degree>::create(points, knots).has_value() == valid));
            CHECK((nurbs_view<double, 3, Degree>::create(points, weights, knots).has_value() == valid));
        };
        verify(true);
        for (std::size_t i = 0; i < knots.size(); ++i) {
            const auto saved = knots[i];
            for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
                knots[i] = bad;
                verify(false);
            }
            knots[i] = saved;
        }
        // Extend a legal run by one, including across a validation block boundary.
        for (std::size_t i = Degree + 1; i < knots.size(); i += Degree + 1) {
            const double saved = knots[i];
            knots[i] = knots[i - 1];
            verify(false);
            knots[i] = saved;
        }
        for (std::size_t i = 1; i < knots.size(); ++i) {
            const double saved = knots[i];
            knots[i] = std::nextafter(knots[i - 1], -std::numeric_limits<double>::infinity());
            verify(false);
            knots[i] = saved;
        }
    };
    check.template operator()<0, 1>();
    check.template operator()<0, 17>();
    check.template operator()<3, 4>();
    check.template operator()<3, 15>();
    check.template operator()<3, 16>();
    check.template operator()<3, 65>();
    check.template operator()<32, 33>();
    check.template operator()<32, 97>();
}

CH_TEST(spline_control_and_weight_validation_windows) {
    const auto check = []<class T, std::size_t Count>() {
        std::array<vec<T, 3>, Count> points{};
        std::array<T, Count> weights;
        weights.fill(T(1));
        std::array<T, Count + 4> knots;
        for (std::size_t i = 0; i < knots.size(); ++i)
            knots[i] = static_cast<T>(i / 4);
        using bspline = bspline_view<T, 3, 3>;
        using nurbs = nurbs_view<T, 3, 3>;
        const T nan = std::numeric_limits<T>::quiet_NaN();
        const T inf = std::numeric_limits<T>::infinity();
        CHECK(bspline::create(points, knots));
        CHECK(nurbs::create(points, weights, knots));
        for (std::size_t i = 0; i < Count; ++i) {
            for (T bad : {nan, inf, -inf}) {
                points[i][i % 3] = bad;
                CHECK(!bspline::create(points, knots));
                CHECK(!nurbs::create(points, weights, knots));
            }
            points[i][i % 3] = std::numeric_limits<T>::max();
            for (T bad : {nan, inf, -inf, -T(1), -T(0)}) {
                weights[i] = bad;
                CHECK(!nurbs::create(points, weights, knots));
            }
            weights[i] = std::numeric_limits<T>::denorm_min();
        }
        CHECK(bspline::create(points, knots));
        CHECK(nurbs::create(points, weights, knots));
    };
    check.template operator()<float, 31>();
    check.template operator()<float, 32>();
    check.template operator()<double, 43>();
};

CH_TEST(wide_bezier_coordinate_blocks_and_endpoints) {
    const auto check = []<class T, std::size_t N, std::size_t D>() {
        bezier<T, N, D> b;
        for (auto &point : b.control)
            for (T &x : point.elements)
                x = test::sample<T>();
        b.control.front()[0] = -std::numeric_limits<T>::max();
        b.control[1][0] = std::numeric_limits<T>::max();
        b.control.back()[N - 1] = -T(0);
        const auto derivative = b.derivative();
        for (T t : {T(0), T(0.375), T(1), T(1.25)}) {
            const auto value = b.evaluate(t);
            const auto sample = b.evaluate_with_derivative(t);
            const auto halves = b.split(t);
            for (std::size_t i = 0; i < N; ++i) {
                bezier<T, 1, D> scalar_curve;
                for (std::size_t j = 0; j <= D; ++j)
                    scalar_curve.control[j][0] = b.control[j][i];
                const auto ref = scalar_curve.evaluate_with_derivative(t);
                const auto split = scalar_curve.split(t);
                const auto same = [](T x, T y) {
                    return (std::isnan(x) && std::isnan(y)) || almost_equal(x, y);
                };
                CHECK(same(value[i], ref.position[0]));
                CHECK(same(sample.position[i], ref.position[0]));
                CHECK(same(sample.derivative[i], ref.derivative[0]));
                for (std::size_t j = 0; j <= D; ++j) {
                    CHECK(same(halves.first.control[j][i], split.first.control[j][0]));
                    CHECK(same(halves.second.control[j][i], split.second.control[j][0]));
                }
                CHECK(same(derivative.control[0][i], scalar_curve.derivative().control[0][0]));
            }
        }
        CHECK(std::signbit(b.evaluate(T(1))[N - 1]));
    };
    check.template operator()<float, 385, 2>();
    check.template operator()<float, 387, 3>();
    check.template operator()<double, 192, 2>();
    check.template operator()<double, 193, 3>();
}

CH_TEST(wide_cubic_polynomial_and_tangents) {
    using B = bezier<double, 193, 3>;
    using P = cubic_polynomial<double, 193>;
    constexpr auto endpoint = [] {
        B b;
        b.control.back()[192] = 2;
        return b.evaluate_with_derivative(1.0);
    }();
    static_assert(endpoint.position[192] == 2 && endpoint.derivative[192] == 6);
    B b;
    auto &q = b.control;
    for (auto &point : q)
        for (double &x : point.elements)
            x = test::sample<double>(-1.0, 1.0);
    const auto p = P::from_bezier(b);
    CHECK(p);
    for (double t : {-0.5, 0.0, 0.25, 1.0, 1.5}) {
        const auto sample = p->evaluate_with_derivative(t);
        NEAR(p->evaluate(t), b.evaluate(t), 1e-12);
        NEAR(sample.position, p->evaluate(t), 1e-12);
        NEAR(sample.derivative, b.derivative().evaluate(t), 1e-12);
        NEAR(p->derivative(t), sample.derivative, 1e-12);
        NEAR(p->second_derivative(t), b.derivative().derivative().evaluate(t), 1e-12);
        NEAR(catmull_rom(q[0], q[1], q[2], q[3], t, 0.25),
             hermite(q[1], (q[2] - q[0]) * 0.375, q[2], (q[3] - q[1]) * 0.375, t), 1e-12);
    }
    q[2][192] = std::numeric_limits<double>::max();
    CHECK(!P::from_bezier(b));
    q[2][192] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!P::from_bezier(b));
}

CH_TEST(wide_splines_repeated_knots_and_tail) {
    const auto check = []<class T, std::size_t N>() {
        constexpr std::array<T, 11> knots{0, 0, 0, 0, 1, 1, 2, 3, 3, 3, 3};
        constexpr std::array<T, 7> weights{1, 2, 3, 5, 7, 1, 4};
        std::array<vec<T, N>, 7> points;
        for (auto &p : points)
            for (T &x : p.elements)
                x = test::sample<T>();
        points.back()[N - 1] = -T(0);
        const auto b = bspline_view<T, N, 3>::create(points, knots);
        const auto h = nurbs_view<T, N, 3>::create(points, weights, knots);
        CHECK(b && h);
        CHECK(!b->evaluate(T(-1)) && !h->evaluate(T(4)));
        for (T u : {T(0), T(0.25), T(1), T(1.75), std::nextafter(T(3), T(0)), T(3)}) {
            const auto v = b->evaluate(u);
            const auto d = b->derivative(u);
            const auto r = h->evaluate(u);
            CHECK(v && d && r);
            for (std::size_t k = 0; k < N; ++k) {
                std::array<vec<T, 1>, 7> column;
                for (std::size_t j = 0; j < points.size(); ++j)
                    column[j][0] = points[j][k];
                const auto s = bspline_view<T, 1, 3>::create(column, knots);
                const auto n = nurbs_view<T, 1, 3>::create(column, weights, knots);
                CHECK(s && n);
                NEAR((*v)[k], (*s->evaluate(u))[0], epsilon<T>);
                NEAR((*d)[k], (*s->derivative(u))[0], epsilon<T>);
                NEAR((*r)[k], (*n->evaluate(u))[0], epsilon<T>);
            }
        }
        CHECK(std::signbit((*b->evaluate(T(3)))[N - 1]));
        CHECK(std::signbit((*h->evaluate(T(3)))[N - 1]));
    };
    check.template operator()<float, 385>();
    check.template operator()<double, 193>();
}

CH_TEST(wide_splines_extreme_controls_and_weights) {
    constexpr double max = std::numeric_limits<double>::max();
    constexpr std::array<double, 8> knots{-max, -max, -max, -max, max, max, max, max};
    std::array<vec<double, 193>, 4> points;
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i][0] = i % 2 ? max : -max;
        points[i][192] = i % 2 ? max / 2 : -max / 2;
    }
    const auto b = bspline_view<double, 193, 3>::create(points, knots);
    CHECK(b);
    const auto mid = b->evaluate(0);
    const auto start = b->derivative(-max);
    const auto end = b->derivative(max);
    CHECK(mid && start && end);
    CHECK((*mid)[0] == 0 && (*mid)[192] == 0);
    NEAR((*start)[0], 3.0, 1e-12);
    NEAR((*end)[192], 1.5, 1e-12);
    const std::array<double, 4> weights{max, max, max, std::numeric_limits<double>::denorm_min()};
    const auto h = nurbs_view<double, 193, 3>::create(points, weights, knots);
    CHECK(h && h->evaluate(0));
    CHECK(!h->evaluate(max));
}
