#include "boundary_helpers.hpp"
#include "test.hpp"
using namespace chm;

CH_TEST(geometry_empty_box_never_overlaps) {
    CHECK(!overlaps(aabb3d{}, aabb3d{}));
}
CH_TEST(geometry_inverted_box_invalid) {
    const aabb3d b{{1, 0, 0}, {0, 1, 1}};
    CHECK(b.empty());
    CHECK(!b.valid());
    CHECK(!b.contains(vec3d{}));
}
CH_TEST(geometry_nan_box_invalid) {
    const aabb3d b{{boundary::nan, 0, 0}, {1, 1, 1}};
    CHECK(b.empty());
    CHECK(!b.valid());
}
CH_TEST(geometry_box_huge_midpoint) {
    const aabb3d b{{-boundary::maximum, 0, 0}, {boundary::maximum, 0, 0}};
    CHECK(b.center() == vec3d{});
}
CH_TEST(geometry_box_point_degenerate) {
    const aabb3d b{{1, 2, 3}, {1, 2, 3}};
    CHECK(b.valid());
    CHECK(b.contains(vec3d{1, 2, 3}));
    CHECK(volume(b) == 0);
}
CH_TEST(geometry_ray_negative_interval) {
    const auto h =
        intersect(ray3d{{2, 0, 0}, {1, 0, 0}}, aabb3d{{-1, -1, -1}, {1, 1, 1}}, -10.0, 0.0);
    CHECK(h);
    CHECK(h->enter == -3 && h->exit == -1);
}
CH_TEST(geometry_ray_box_tangent_single_parameter) {
    const auto h = intersect(ray3d{{-2, 0, 0}, {1, 0, 0}}, aabb3d{{0, 0, 0}, {0, 0, 0}});
    CHECK(h);
    CHECK(h->enter == 2 && h->exit == 2);
}
CH_TEST(geometry_ray_box_parallel_on_face) {
    CHECK(intersect(ray3d{{1, 0, 2}, {-0.0, 0, -1}}, aabb3d{{-1, -1, -1}, {1, 1, 1}}));
}
CH_TEST(geometry_ray_box_parallel_outside_face) {
    CHECK(!intersect(ray3d{{1.01, 0, 2}, {-0.0, 0, -1}}, aabb3d{{-1, -1, -1}, {1, 1, 1}}));
}
CH_TEST(geometry_ray_box_nan_interval) {
    CHECK(!intersect(ray3d{{0, 0, 2}, {0, 0, -1}}, aabb3d{{-1, -1, -1}, {1, 1, 1}}, 0.0,
                     boundary::nan));
}
CH_TEST(geometry_ray_sphere_surface_outward) {
    const auto h = intersect(ray3d{{1, 0, 0}, {1, 0, 0}}, sphered{{}, 1});
    CHECK(h);
    CHECK(h->enter == 0 && h->exit == 0);
}
CH_TEST(geometry_ray_sphere_surface_inward) {
    const auto h = intersect(ray3d{{1, 0, 0}, {-1, 0, 0}}, sphered{{}, 1});
    CHECK(h);
    CHECK(h->enter == 0);
    NEAR(h->exit, 2.0, 1e-14);
}
CH_TEST(geometry_ray_sphere_tiny_scale) {
    const auto h = intersect(ray3d{{0, 0, 3e-200}, {0, 0, -1e-200}}, sphered{{}, 1e-200});
    CHECK(h);
    NEAR(h->enter, 2.0, 1e-13);
    NEAR(h->exit, 4.0, 1e-13);
}
CH_TEST(geometry_ray_sphere_zero_radius_hit) {
    const auto h = intersect(ray3d{{2, 0, 0}, {-1, 0, 0}}, sphered{{}, 0});
    CHECK(h);
    NEAR(h->enter, 2.0, 1e-13);
}
CH_TEST(geometry_ray_sphere_scaled_parameter_extremes) {
    const auto check = []<floating T>() {
        const T huge = std::ldexp(T(1), std::numeric_limits<T>::max_exponent - 1);
        const auto large = intersect(ray<T>{{huge, 0, 0}, {-huge, 0, 0}},
                                     sphere<T>{{-huge, 0, 0}, huge / T(2)});
        CHECK(large);
        NEAR(large->enter, T(1.5), epsilon<T>);
        NEAR(large->exit, T(2.5), epsilon<T>);

        const T tiny = std::numeric_limits<T>::denorm_min();
        const auto small = intersect(ray<T>{{}, {tiny, 0, 0}}, sphere<T>{{}, tiny}, T(-2));
        CHECK(small && small->enter == T(-1) && small->exit == T(1));
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
CH_TEST(geometry_sphere_overlap_overflow_separated) {
    CHECK(!overlaps(sphered{{1e308, 0, 0}, 9e307}, sphered{{-1e308, 0, 0}, 9e307}));
}
CH_TEST(geometry_sphere_overlap_overflow_touching) {
    CHECK(overlaps(sphered{{1e308, 0, 0}, 1e308}, sphered{{-1e308, 0, 0}, 1e308}));
}
CH_TEST(geometry_sphere_aabb_corner_miss) {
    CHECK(!overlaps(sphered{{2, 2, 2}, 1}, aabb3d{{-1, -1, -1}, {1, 1, 1}}));
}
CH_TEST(geometry_plane_offset_normalization) {
    const auto p = make_plane(vec3d{0, 0, 10}, -30.0);
    CHECK(p);
    CHECK(p->offset == -3);
    CHECK(p->normal == vec3d{0, 0, 1});
}
CH_TEST(geometry_plane_from_tiny_triangle) {
    const auto p = plane_from_points(vec3d{}, vec3d{1e-200, 0, 0}, vec3d{0, 1e-200, 0});
    CHECK(p);
    NEAR(p->normal, vec3d{0, 0, 1}, 1e-14);
}
CH_TEST(geometry_plane_from_huge_triangle) {
    const auto p = plane_from_points(vec3d{}, vec3d{1e200, 0, 0}, vec3d{0, 1e200, 0});
    CHECK(p);
    NEAR(p->normal, vec3d{0, 0, 1}, 1e-14);
    const auto wide =
        plane_from_points(vec3d{-1e308, 0, 0}, vec3d{1e308, 0, 0}, vec3d{0, 1e308, 0});
    CHECK(wide);
    NEAR(wide->normal, vec3d{0, 0, 1}, 1e-14);
}
CH_TEST(geometry_ray_plane_coplanar_no_unique_hit) {
    CHECK(!intersect(ray3d{{1, 2, 0}, {1, 0, 0}}, plane<double>{{0, 0, 1}, 0}));
}
CH_TEST(geometry_ray_plane_negative_tolerance) {
    CHECK(!intersect(ray3d{{0, 0, 1}, {0, 0, -1}}, plane<double>{{0, 0, 1}, 0}, 0.0, 10.0, -1.0));
}
CH_TEST(geometry_triangle_vertex_hit) {
    const triangle<double> t{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    const auto h = intersect(ray3d{{0, 0, 1}, {0, 0, -1}}, t);
    CHECK(h);
    CHECK(h->barycentric == vec3d{1, 0, 0});
}
CH_TEST(geometry_triangle_edge_hit) {
    const triangle<double> t{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    const auto h = intersect(ray3d{{0.5, 0.5, 1}, {0, 0, -1}}, t);
    CHECK(h);
    NEAR(h->barycentric, vec3d{0, 0.5, 0.5}, 1e-14);
}
CH_TEST(geometry_triangle_outside_barycentrics) {
    const triangle<double> t{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    CHECK(!intersect(ray3d{{0.6, 0.6, 1}, {0, 0, -1}}, t));
}
CH_TEST(geometry_triangle_winding_flips_normal) {
    const triangle<double> t{{0, 0, 0}, {0, 1, 0}, {1, 0, 0}};
    const auto h = intersect(ray3d{{0.2, 0.2, 1}, {0, 0, -1}}, t);
    CHECK(h);
    CHECK(!h->front_face);
    CHECK(h->normal == vec3d{0, 0, -1});
}
CH_TEST(geometry_triangle_tiny_scale_hit) {
    const triangle<double> t{{0, 0, 0}, {1e-200, 0, 0}, {0, 1e-200, 0}};
    const auto h = intersect(ray3d{{2e-201, 2e-201, 1e-200}, {0, 0, -1e-200}}, t);
    CHECK(h);
    NEAR(h->t, 1.0, 1e-13);
}
CH_TEST(geometry_triangle_closest_collapsed_point) {
    const triangle<double> t{{1, 2, 3}, {1, 2, 3}, {1, 2, 3}};
    CHECK(closest_point(t, vec3d{}) == vec3d{1, 2, 3});
}
CH_TEST(geometry_segment_extreme_endpoints) {
    const auto p = closest_point(segment<double>{{-1e308, 0, 0}, {1e308, 0, 0}}, vec3d{0, 1, 0});
    CHECK(is_finite(p));
    NEAR(p, vec3d{}, 1e-13);
    const segment<double> tiny_segment{{0, 0, 0}, {1e-308, 0, 0}};
    CHECK(closest_point(tiny_segment, vec3d{1e308, 1e308, 0}) == tiny_segment.b);
    CHECK(closest_point(tiny_segment, vec3d{-1e308, 1e308, 0}) == tiny_segment.a);
}
CH_TEST(geometry_obb_nonorthogonal_axes_rejected) {
    obb<double> b{{}, {1, 1, 1}, mat3d::identity()};
    b.axes(0, 1) = 0.1;
    CHECK(!b.valid());
    CHECK(!overlaps(b, b));
}
CH_TEST(geometry_obb_valid_matches_gram_matrix) {
    constexpr obb<double> box{{}, {1, 1, 1}};
    static_assert(box.valid(0.0));
    auto b = box;
    for (double value : {0.0, 0.125, -0.125, 1.0, boundary::maximum}) {
        b.axes = box.axes;
        b.axes(2, 0) = value;
        for (double tolerance : {0.0, 0.125, 1.0, boundary::maximum, -1.0, boundary::nan}) {
            const bool expected =
                almost_equal(transpose(b.axes) * b.axes, mat3d::identity(), tolerance, tolerance);
            CHECK(b.valid(tolerance) == expected);
        }
    }
    b.axes(2, 0) = boundary::inf;
    CHECK(!b.valid(boundary::maximum));
    b.axes(2, 0) = boundary::nan;
    CHECK(!b.valid(boundary::maximum));
}
CH_TEST(geometry_obb_zero_extent_point_contact) {
    const obb<double> a{{}, {}, mat3d::identity()}, b{{}, {1, 1, 1}, mat3d::identity()};
    CHECK(overlaps(a, b));
}
CH_TEST(geometry_obb_negative_margin_rejected) {
    const obb<double> b{{}, {1, 1, 1}, mat3d::identity()};
    CHECK(!overlaps(b, b, -1.0));
}
CH_TEST(geometry_frustum_nonfinite_matrix_rejected) {
    auto m = mat4d::identity();
    m(1, 2) = boundary::inf;
    CHECK(!extract_frustum(m));
}
CH_TEST(geometry_frustum_disabled_infinite_plane) {
    const auto p = perspective(1.0, 1.0, 0.1, boundary::inf);
    CHECK(p);
    const auto f = extract_frustum(*p);
    CHECK(f);
    CHECK(f->active_mask != 63);
    CHECK(classify(*f, vec3d{0, 0, -1e100}) == containment::inside);
}
CH_TEST(geometry_transform_bounds_mirrored_axes) {
    const auto b = transform_bounds(scaling(vec3d{-2, 3, -4}), aabb3d{{1, 2, 3}, {4, 5, 6}});
    CHECK(b.lower == vec3d{-8, 6, -24});
    CHECK(b.upper == vec3d{-2, 15, -12});
}
CH_TEST(geometry_frustum_batch_matches_plane_tests) {
    const auto compare = []<class T>() {
        using V = vec<T, 3>;
        constexpr std::size_t count = 97;
        std::array<aabb<T>, count> boxes;
        const T huge = std::numeric_limits<T>::max();
        const T tiny = std::numeric_limits<T>::denorm_min();
        const T inf = std::numeric_limits<T>::infinity();
        const T nan = std::numeric_limits<T>::quiet_NaN();
        for (auto &box : boxes) {
            const V center{test::sample<T>(), test::sample<T>(), test::sample<T>()};
            box = {center - V{T(1)}, center + V{T(1)}};
        }
        boxes[0] = {};
        boxes[1] = {V{-huge}, V{huge}};
        boxes[2] = {V{-inf}, V{huge}};
        boxes[3] = {V{-huge}, V{inf}};
        boxes[4] = {V{}, V{nan}};
        boxes[5] = {V{-tiny}, V{tiny}};
        boxes[6] = {V{T(1)}, V{T(1)}};
        boxes[7] = {V{std::nextafter(T(1), inf)}, V{T(2)}};
        std::array<V, count> points;
        std::array<sphere<T>, count> spheres;
        for (std::size_t i = 0; i < count; ++i) {
            points[i] = boxes[i].lower;
            spheres[i] = {points[i], T(0.25)};
        }
        points[8] = V{inf};
        spheres[8] = {V{huge}, huge};
        spheres[9] = {V{}, nan};
        spheres[10] = {V{}, -tiny};
        spheres[11] = {V{}, inf};
        spheres[12] = {V{T(1.25), T(0), T(0.5)}, T(0.25)};
        spheres[13] = {spheres[12].center, std::nextafter(T(0.25), T(0))};
        auto f = *extract_frustum(mat<T, 4, 4>::identity());
        const auto verify_shapes = [&]<class Shape>(const std::array<Shape, count> &shapes) {
            std::array<containment, count> result;
            for (std::size_t n : {std::size_t(63), std::size_t(64), shapes.size()}) {
                CHECK(classify_batch(f, std::span<const Shape>{shapes}.first(n),
                                     std::span<containment>{result}.first(n)));
                for (std::size_t i = 0; i < n; ++i)
                    CHECK(result[i] == classify(f, shapes[i]));
            }
        };
        const auto verify = [&] {
            verify_shapes(boxes);
            verify_shapes(points);
            verify_shapes(spheres);
        };
        for (unsigned mask = 0; mask < 64; ++mask) {
            f.active_mask = static_cast<std::uint8_t>(mask);
            verify();
        }
        const auto aligned = f;
        f = *extract_frustum(to_matrix(rotation(from_euler_xyz(
            V{T(0.3), T(-0.7), T(1.1)}))));
        for (unsigned mask = 0; mask < 64; ++mask) {
            f.active_mask = static_cast<std::uint8_t>(mask);
            verify();
        }
        // Put each point on or one ULP beside an oblique plane. Radius is
        // chosen from the scalar distance to exercise rounded sphere tangencies.
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto &plane = f.planes[0];
            for (std::size_t i = 0; i < count; ++i) {
                V p{test::sample<T>(), test::sample<T>(), test::sample<T>()};
                p[axis] -= plane.signed_distance(p) / plane.normal[axis];
                if (i % 3 != 0)
                    p[axis] = std::nextafter(p[axis], i % 3 == 1 ? inf : -inf);
                points[i] = p;
                const T d = std::abs(plane.signed_distance(p));
                spheres[i] = {p, i % 2 == 0 ? d : std::nextafter(d, inf)};
            }
            for (unsigned mask : {1U, 31U, 63U}) {
                f.active_mask = static_cast<std::uint8_t>(mask);
                verify_shapes(points);
                verify_shapes(spheres);
            }
            f.active_mask = 1;
            verify_shapes(boxes);
        }
        f = aligned;
        // Duplicate and contradictory half-spaces can still intersect a wide box.
        f.planes[2] = f.planes[0];
        f.planes[2].offset = T(-3);
        f.planes[4].offset = tiny;
        f.planes[5].offset = huge;
        verify();
        // Public frusta can contain non-unit or non-finite planes.
        f.planes[0].normal[1] = tiny;
        verify();
        f.planes[0].normal = V{};
        verify();
        f.planes[0].normal[0] = T(2);
        verify();
        f.planes[0].normal[0] = nan;
        verify();
        f.planes[0].normal[0] = T(1);
        f.planes[0].offset = inf;
        verify();
    };
    compare.template operator()<float>();
    compare.template operator()<double>();
}
CH_TEST(geometry_perspective_batch_matches_scalar_at_plane_boundaries) {
    const auto check = []<class T>() {
        using V = vec<T, 3>;
        const T inf = std::numeric_limits<T>::infinity();
        const T max = std::numeric_limits<T>::max();
        constexpr std::size_t count = 4129;
        std::array<aabb<T>, count> boxes;
        std::array<containment, count> output;
        for (const auto hand : {handedness::left, handedness::right})
            for (const auto direction : {depth_direction::forward, depth_direction::reverse})
                for (const auto range : {depth_range::zero_to_one, depth_range::minus_one_to_one})
                    for (const T far : {T(50), inf})
                        for (const T aspect : {T(1), T(1.7)}) {
                            const auto projection = perspective(T(1.1), aspect, T(0.125), far,
                                                                hand, range, direction);
                            CHECK(projection);
                            auto f = extract_frustum(*projection, range);
                            CHECK(f);
                            for (std::size_t j = 4; j < 6; ++j)
                                if ((f->active_mask & (1U << j)) == 0)
                                    f->planes[j] = {V{std::numeric_limits<T>::quiet_NaN()}, inf};
                            for (std::size_t i = 0; i < boxes.size(); ++i) {
                                const auto &face = f->planes[i % 4];
                                const std::size_t axis = i % 4 < 2 ? 0 : 1;
                                V p{};
                                p[2] = (hand == handedness::left ? T(1) : T(-1)) *
                                       (T(1) + std::abs(test::sample<T>()));
                                p[axis] = -face.normal[2] * p[2] / face.normal[axis];
                                if (i % 3)
                                    p[axis] = std::nextafter(p[axis], i % 3 == 1 ? inf : -inf);
                                const V delta{i % 5 == 0 ? T(0.02) : T(0)};
                                boxes[i] = {p - delta, p + delta};
                            }
                            boxes[1] = {V{-max}, V{max}};
                            boxes[2] = {};
                            boxes[16].upper[1] = inf;
                            boxes[31].lower[0] = std::numeric_limits<T>::quiet_NaN();
                            boxes[127] = {V{}, V{std::numeric_limits<T>::denorm_min()}};
                            boxes[4064].upper[1] = -inf; // Invalid first box of a late block.
                            for (std::size_t n : {63U, 64U, 127U, 128U, 255U, 256U,
                                                  257U, 1024U, 4095U, 4096U, 4129U}) {
                                CHECK(classify_batch(*f, std::span<const aabb<T>>{boxes}.first(n),
                                                     std::span<containment>{output}.first(n)));
                                for (std::size_t i = 0; i < n; ++i)
                                    CHECK(output[i] == classify(*f, boxes[i]));
                            }
                        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
    // At this contact the two orders of contracting a multiply-add have
    // opposite signs. Compare against the scalar oracle under each FP mode.
    frustum<double> f;
    f.active_mask = 63;
    f.planes = {plane<double>{{0.93485553537262489, 0, -0.35502834814020517}, 0},
                plane<double>{{-0.93485553537262489, 0, -0.35502834814020517}, 0},
                plane<double>{{0, 0.9458584949256873, -0.32457927779960594}, 0},
                plane<double>{{0, -0.9458584949256873, -0.32457927779960594}, 0},
                plane<double>{{0, 0, -1}, -0.01}, plane<double>{{0, 0, 1}, 999999.99387301074}};
    const vec3d contact{31.991180060127853, 4.417995582932889, -84.238714792718923};
    std::array<aabb3d, 4096> boxes;
    boxes.fill({contact, contact});
    std::array<containment, 4096> output;
    CHECK(classify_batch(f, std::span<const aabb3d>{boxes}, std::span{output}));
    for (std::size_t i = 0; i < boxes.size(); ++i)
        CHECK(output[i] == classify(f, boxes[i]));
    frustum<float> infinite;
    infinite.active_mask = 31;
    constexpr float x = 0x1.b47e1ap-1f, z = 0x1.0b9daap-1f;
    infinite.planes = {plane<float>{{x, 0, z}, 0}, plane<float>{{-x, 0, z}, 0},
                       plane<float>{{0, x, z}, 0}, plane<float>{{0, -x, z}, 0},
                       plane<float>{{0, 0, 1}, -0.125f}, plane<float>{}};
    const vec3f on_side{0x1.2674ap+2f, 0, 0x1.e044ecp+2f};
    std::array<aabb3f, 4096> points;
    points.fill({on_side, on_side});
    CHECK(classify_batch(infinite, std::span<const aabb3f>{points}, std::span{output}));
    for (std::size_t i = 0; i < points.size(); ++i)
        CHECK(output[i] == classify(infinite, points[i]));
}
CH_TEST(geometry_parallel_plane_batch_matches_scalar) {
    const auto run = []<class T>() {
        using V = vec<T, 3>;
        constexpr std::size_t count = 4103;
        std::array<aabb<T>, count> boxes;
        std::array<containment, count> output;
        auto f = *extract_frustum(to_matrix(rotation(from_euler_xyz(V{T(0.3), T(-0.7), T(1.1)}))));
        const T inf = std::numeric_limits<T>::infinity();
        const T max = std::numeric_limits<T>::max();
        for (std::size_t i = 0; i < count; ++i) {
            const auto &face = f.planes[i % 6];
            V p{test::sample<T>(), test::sample<T>(), test::sample<T>()};
            p[0] -= face.signed_distance(p) / face.normal[0];
            if (i % 3)
                p[0] = std::nextafter(p[0], i % 3 == 1 ? inf : -inf);
            boxes[i] = {p, p + V{i % 5 == 0 ? T(0.25) : T(0)}};
        }
        boxes[8] = {};
        boxes[31] = {V{-max}, V{max}};
        boxes[32].upper[2] = std::numeric_limits<T>::quiet_NaN();
        const auto verify = [&] {
            for (std::size_t n : {255U, 256U, 257U, 4103U}) {
                CHECK(classify_batch(f, std::span<const aabb<T>>{boxes}.first(n),
                                     std::span<containment>{output}.first(n)));
                for (std::size_t i = 0; i < n; ++i)
                    CHECK(output[i] == classify(f, boxes[i]));
            }
        };
        verify();
        f.planes[0].offset = T(-4);
        verify();
        f.planes[1].normal[0] = std::nextafter(f.planes[1].normal[0], inf);
        verify();
        f.active_mask = 31;
        verify();
    };
    run.template operator()<float>();
    run.template operator()<double>();
}
CH_TEST(geometry_sparse_box_batches_match_scalar) {
    const auto check = []<class T>() {
        using V = vec<T, 3>;
        const auto projection = *perspective(T(1), T(1.7), T(0.1), T(100));
        const auto perspective_frustum = *extract_frustum(projection);
        auto partial = perspective_frustum;
        partial.active_mask &= ~1U;
        partial.planes[0].normal[0] = std::numeric_limits<T>::quiet_NaN();
        const auto rotated = *extract_frustum(to_matrix(rotation(from_euler_xyz(V{T(.2), T(.6), T(.3)}))));
        const aabb<T> inside{{T(-.01), T(-.01), T(-3.1)}, {T(.01), T(.01), T(-2.9)}};
        const aabb<T> crossing{{T(-.01), T(-.01), T(-.12)}, {T(.01), T(.01), T(-.08)}};
        std::array<aabb<T>, 4097> boxes;
        std::array<containment, 4099> output;
        for (const auto &f : {perspective_frustum, partial, rotated}) {
            for (std::size_t n : {63U, 64U, 65U, 71U, 129U, 4097U}) {
                for (std::size_t pos = 0; pos < 64; ++pos) {
                    auto input = std::span{boxes}.first(n);
                    const auto axis = pos % 3;
                    aabb<T> empty{V{}, V{}};
                    switch (pos % 4) {
                    case 0: empty.lower[axis] = T(1); break;
                    case 1: empty.upper[axis] = std::numeric_limits<T>::quiet_NaN(); break;
                    case 2: empty.lower[axis] = -std::numeric_limits<T>::infinity(); break;
                    case 3: empty.upper[axis] = std::numeric_limits<T>::infinity(); break;
                    }
                    std::fill(input.begin(), input.end(), empty);
                    input[pos % n] = inside;
                    if (pos % 4 == 1)
                        input.back() = crossing;
                    if (pos % 4 == 2)
                        std::fill(input.begin() + n / 2, input.end(), crossing);
                    if (pos % 4 == 3)
                        input[n - 2].upper[axis] = std::numeric_limits<T>::infinity();
                    std::fill_n(output.begin(), n + 2, containment::intersecting);
                    CHECK(classify_batch(f, std::span<const aabb<T>>{input},
                                         std::span{output}.subspan(1, n)));
                    CHECK(output[0] == containment::intersecting);
                    CHECK(output[n + 1] == containment::intersecting);
                    for (std::size_t i = 0; i < n; ++i)
                        CHECK(output[i + 1] == classify(f, input[i]));
                }
            }
        }
        for (std::size_t survivor : {0U, 1U, 2U, 15U, 16U, 17U, 2047U, 4096U}) {
            auto unordered = inside;
            unordered.lower[0] = std::numeric_limits<T>::quiet_NaN();
            boxes.fill(unordered);
            boxes[survivor] = crossing;
            CHECK(classify_batch(perspective_frustum, std::span<const aabb<T>>{boxes},
                                 std::span{output}.first(boxes.size())));
            for (std::size_t i = 0; i < boxes.size(); ++i)
                CHECK(output[i] == classify(perspective_frustum, boxes[i]));
        }
        const auto inf = std::numeric_limits<T>::infinity();
        for (auto hand : {handedness::left, handedness::right}) {
            const auto unbounded = *extract_frustum(*perspective(T(1), T(1.7), T(.1), inf, hand));
            const T depth = hand == handedness::left ? T(3) : T(-3);
            for (std::size_t axis = 0; axis < 2; ++axis) {
                for (T sign : {T(-1), T(1)}) {
                    V outside{T(0), T(0), depth};
                    outside[axis] = sign * T(100);
                    V contact{T(0), T(0), depth};
                    const auto &face = unbounded.planes[2 * axis + (sign > 0)];
                    contact[axis] = -face.normal[2] * depth / face.normal[axis];
                    for (std::size_t stop : {1U, 2U, 31U, 63U, 64U, 65U, 4096U}) {
                        boxes.fill({outside, outside});
                        boxes[stop] = {contact, contact};
                        boxes[stop / 2].lower[axis] = -inf;
                        CHECK(classify_batch(unbounded, std::span<const aabb<T>>{boxes},
                                             std::span{output}.first(boxes.size())));
                        for (std::size_t i = 0; i < boxes.size(); ++i)
                            CHECK(output[i] == classify(unbounded, boxes[i]));
                    }
                }
            }
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

CH_TEST(geometry_wide_box_expansion_and_aliasing) {
    using V = vec<double, 194>;
    using Box = aabb<double, 194>;
    Box box;
    CHECK(box.extent() == V{});
    box.expand(V{-1});
    box.expand(V{2});
    box.expand(box.upper);
    box.expand(box);
    CHECK(box.extent() == V{3});
    const Box touching{V{2}, V{4}};
    CHECK(overlaps(box, touching));
    box.expand(touching);
    CHECK(box.upper == V{4});
    Box invalid{V{-3}, V{5}};
    invalid.lower[193] = boundary::nan;
    box.expand(invalid);
    CHECK(box.lower == V{-1} && box.upper == V{4});
    V point;
    point[193] = -6;
    point[192] = 8;
    box.expand(point);
    CHECK(box.extent()[193] == 10 && box.extent()[192] == 9);
    box.expand(box.lower);
    CHECK(box.contains(point));
}

CH_TEST(geometry_wide_ray_owns_source_and_handles_tiny_direction) {
    using V = vec<double, 193>;
    using Prepared = prepared_ray<double, 193>;
    ray<double, 193> r;
    CHECK(!Prepared::create(r));
    r.direction[192] = boundary::tiny;
    const auto cached = Prepared::create(r);
    CHECK(cached);
    V end;
    end[192] = 2 * boundary::tiny;
    CHECK(r.at(2) == end);
    r.direction[192] = boundary::inf;
    CHECK(!Prepared::create(r));
    CHECK(cached->source().at(2) == end);
    const auto hit = cached->intersect({end, end});
    CHECK(hit && hit->enter == 2 && hit->exit == 2);
}

CH_TEST(geometry_wide_segment_and_sphere_scaled_differences) {
    using V = vec<double, 128>;
    using Ball = sphere<double, 128>;
    using Line = segment<double, 128>;
    const double m = boundary::maximum;
    V a, b, q;
    a[127] = -m;
    b[127] = m;
    CHECK(closest_point(Line{a, b}, q) == q);
    CHECK(closest_point(Line{a, a}, b) == a);
    CHECK(overlaps(Ball{a, m}, Ball{b, m}));
    CHECK(!overlaps(Ball{a, m}, Ball{b, 0}));
    const auto hit = intersect(ray<double, 128>{a, b}, Ball{b, m});
    CHECK(hit && hit->enter == 1 && hit->exit == 3);
    b[127] = boundary::tiny;
    q[0] = m;
    CHECK(closest_point(Line{V{}, b}, q) == V{});
    q[127] = 1;
    CHECK(closest_point(Line{V{}, b}, q) == b);
}

CH_TEST(geometry_wide_sphere_closed_intervals) {
    using Ball = sphere<float, 256>;
    ray<float, 256> r;
    r.direction[255] = -2;
    const auto origin = intersect(r, Ball{});
    CHECK(origin && origin->enter == 0 && origin->exit == 0);
    CHECK(!intersect(r, Ball{}, 1.0f));
    r.origin[255] = 4;
    r.origin[16] = 1;
    const Ball unit{{}, 1};
    const auto tangent = intersect(r, unit, 2.0f, 2.0f);
    CHECK(tangent && tangent->enter == 2 && tangent->exit == 2);
    CHECK(!intersect(r, unit, 0.0f, std::nextafter(2.0f, 0.0f)));
    r.origin[16] = 0;
    const auto clipped = intersect(r, unit, 2.0f, 2.25f);
    CHECK(clipped && clipped->enter == 2 && clipped->exit == 2.25f);
}
