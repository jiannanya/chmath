#pragma once
#include <bit>
#include <chmath/core/span.hpp>
#include <chmath/geometry/frustum.hpp>
#include <chmath/geometry/intersection.hpp>
#include <chmath/parallel/parallel.hpp>

namespace chm {
// Owns its ray and cached reciprocals. Intended for many boxes sharing one ray;
// it does not require the original ray to remain alive or immutable.
template <floating T, std::size_t N = 3> class prepared_ray {
    ray<T, N> ray_;
    vec<T, N> reciprocal_{};
    // Whether a reciprocal is usable is a property of the direction alone and
    // never changes between queries, so it is decided once here instead of on
    // every interval endpoint. A non-finite reciprocal still falls back to the
    // overflow-safe quotient.
    std::array<bool, N> reciprocal_usable_{};
    explicit prepared_ray(const ray<T, N> &r) noexcept : ray_(r) {
        for (std::size_t i = 0; i < N; ++i) {
            // Parallel axes never use the reciprocal; keep the divisor nonzero
            // even under aggressive constant propagation.
            reciprocal_[i] = T(1) / (r.direction[i] == T(0) ? T(1) : r.direction[i]);
            reciprocal_usable_[i] = is_finite(reciprocal_[i]);
        }
    }

  public:
    [[nodiscard]] static std::optional<prepared_ray> create(const ray<T, N> &r) noexcept {
        if constexpr (N >= 128) {
            // Construct the cached ray in the optional's storage. A converting
            // factory keeps the validating constructor private and avoids a
            // second full-size prepared_ray on the stack.
            struct factory {
                const ray<T, N> &source;
                operator prepared_ray() const noexcept { return prepared_ray(source); }
            };
            if (!r.valid())
                return std::nullopt;
            return std::optional<prepared_ray>{factory{r}};
        }
        return r.valid() ? std::optional<prepared_ray>{prepared_ray(r)} : std::nullopt;
    }
    [[nodiscard]] const ray<T, N> &source() const noexcept { return ray_; }
    [[nodiscard]] std::optional<ray_interval<T>>
    intersect(const aabb<T, N> &box, T lo = T(0),
              T hi = std::numeric_limits<T>::infinity()) const noexcept {
        if (!box.valid() || !detail::valid_interval(lo, hi))
            return std::nullopt;
        const T original_lo = lo, original_hi = hi;
        for (std::size_t i = 0; i < N; ++i) {
            if (ray_.direction[i] == T(0)) {
                if (ray_.origin[i] < box.lower[i] || ray_.origin[i] > box.upper[i])
                    return std::nullopt;
                continue;
            }
            const T origin = ray_.origin[i], direction = ray_.direction[i];
            const T dl = box.lower[i] - origin, dh = box.upper[i] - origin;
            const bool usable = reciprocal_usable_[i];
            const T inverse = reciprocal_[i];
            T a = usable && is_finite(dl)
                      ? dl * inverse
                      : detail::difference_quotient(box.lower[i], origin, direction);
            T b = usable && is_finite(dh)
                      ? dh * inverse
                      : detail::difference_quotient(box.upper[i], origin, direction);
            if (a > b)
                std::swap(a, b);
            lo = std::max(lo, a);
            hi = std::min(hi, b);
            if (lo > hi) {
                // Resolve borderline separation using division, as in the
                // original query, instead of losing tangencies to a reciprocal.
                const T scale = std::max(std::abs(lo), std::abs(hi));
                return is_finite(lo) && is_finite(hi) &&
                               lo - hi <= T(8) * std::numeric_limits<T>::epsilon() * scale
                           ? chm::intersect(ray_, box, original_lo, original_hi)
                           : std::nullopt;
            }
        }
        if (!is_finite(lo))
            return std::nullopt;
        if (is_finite(hi) && hi - lo <= T(8) * std::numeric_limits<T>::epsilon() *
                                            std::max(std::abs(lo), std::abs(hi)))
            return chm::intersect(ray_, box, original_lo, original_hi);
        return ray_interval<T>{lo, hi};
    }
};
template <floating T, std::size_t N>
[[nodiscard]] inline std::optional<ray_interval<T>>
intersect(const prepared_ray<T, N> &r, const aabb<T, N> &b, T lo = T(0),
          T hi = std::numeric_limits<T>::infinity()) noexcept {
    return r.intersect(b, lo, hi);
}
template <floating T, std::size_t N>
[[nodiscard]] inline bool
intersect_many(const prepared_ray<T, N> &r, std::span<const aabb<T, N>> boxes,
               std::span<std::optional<ray_interval<T>>> output, T lo = T(0),
               T hi = std::numeric_limits<T>::infinity()) noexcept {
    if (boxes.size() != output.size() || !detail::valid_interval(lo, hi) ||
        detail::spans_overlap(boxes, output) ||
        detail::spans_overlap(std::span<const prepared_ray<T, N>>{&r, 1}, output))
        return false;
    for (std::size_t i = 0; i < boxes.size(); ++i)
        output[i] = r.intersect(boxes[i], lo, hi);
    return true;
}
namespace detail {
// An axis-aligned orthographic frustum reduces to up to six interval tests.
// Recognize only exact signed coordinate axes, preserving strict plane tests.
template <floating T, bool Sphere = false>
[[nodiscard]] inline bool axis_aligned_limits(const frustum<T> &f, aabb<T> &limits) noexcept {
    constexpr T unbounded =
        Sphere ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max();
    limits.lower = vec<T, 3>{-unbounded};
    limits.upper = vec<T, 3>{unbounded};
    for (std::size_t i = 0; i < f.planes.size(); ++i) {
        if ((f.active_mask & (1U << i)) == 0)
            continue;
        const auto &plane = f.planes[i];
        if (!is_finite(plane.offset))
            return false;
        std::size_t axis = 0;
        while (axis < 3 && plane.normal[axis] == T(0))
            ++axis;
        if (axis == 3 || std::abs(plane.normal[axis]) != T(1))
            return false;
        for (std::size_t j = axis + 1; j < 3; ++j)
            if (plane.normal[j] != T(0))
                return false;
        if (plane.normal[axis] > T(0))
            limits.lower[axis] = std::max(limits.lower[axis], -plane.offset);
        else
            limits.upper[axis] = std::min(limits.upper[axis], plane.offset);
    }
    return true;
}
// Extracted orthographic frusta commonly store the six signed axes in this order.
template <floating T>
[[nodiscard]] inline bool canonical_box_limits(const frustum<T> &f, aabb<T> &limits) noexcept {
    constexpr std::array<vec<T, 3>, 6> normals{{
        {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    if ((f.active_mask & 63U) != 63U)
        return false;
    for (std::size_t i = 0; i < normals.size(); ++i)
        if (f.planes[i].normal != normals[i])
            return false;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        limits.lower[axis] = -f.planes[2 * axis].offset;
        limits.upper[axis] = f.planes[2 * axis + 1].offset;
    }
    return is_finite(limits.lower) && is_finite(limits.upper);
}
template <floating T>
inline bool classify_axis_aligned(const frustum<T> &f, std::span<const aabb<T>> input,
                                  std::span<containment> output) noexcept {
    aabb<T> limits;
    if (!canonical_box_limits(f, limits) && !axis_aligned_limits(f, limits))
        return false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto &b = input[i];
        // Independent comparisons let the compiler vectorize across boxes.
        // Ordered finite endpoints are part of the AABB validity contract.
        unsigned overlaps = 1, inside = 1;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const T lo = b.lower[axis], hi = b.upper[axis];
            overlaps &= static_cast<unsigned>(lo <= hi && lo >= std::numeric_limits<T>::lowest() &&
                                              hi <= std::numeric_limits<T>::max() &&
                                              hi >= limits.lower[axis] && lo <= limits.upper[axis]);
            inside &= static_cast<unsigned>(lo >= limits.lower[axis] && hi <= limits.upper[axis]);
        }
        output[i] = overlaps ? (inside ? containment::inside : containment::intersecting)
                             : containment::outside;
    }
    return true;
}
// Long batches of points and spheres can share a straight-line reduction.
// Keep early rejection on ARM double, where there are only two SIMD lanes.
template <floating T> inline constexpr bool reduce_all_planes =
#if CHMATH_ENABLE_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
    std::same_as<T, float>;
#elif CHMATH_ENABLE_SIMD && (defined(__SSE2__) || defined(_M_X64))
    true;
#else
    false;
#endif

template <floating T>
[[nodiscard]] inline bool valid_center_radius(const vec<T, 3> &center, T radius) noexcept {
    constexpr T limit = std::numeric_limits<T>::max();
    unsigned valid = static_cast<unsigned>(radius >= T(0) && radius <= limit);
    for (T x : center.elements)
        valid &= static_cast<unsigned>(std::abs(x) <= limit);
    return valid != 0;
}

template <floating T>
[[nodiscard]] inline containment classify_with_limits(const aabb<T> &limits,
                                                      const vec<T, 3> &p) noexcept {
    unsigned inside = 1;
    for (std::size_t j = 0; j < 3; ++j)
        inside &= static_cast<unsigned>(p[j] >= limits.lower[j] && p[j] <= limits.upper[j]);
    return inside ? containment::inside : containment::outside;
}
template <floating T>
[[nodiscard]] inline containment classify_with_limits(const aabb<T> &limits,
                                                      const sphere<T> &s) noexcept {
    if constexpr (!reduce_all_planes<T>) {
        if (!s.valid())
            return containment::outside;
    }
    T nearest = std::numeric_limits<T>::infinity();
    for (std::size_t j = 0; j < 3; ++j) {
        // Compare signed distances to the radius to retain rounded tangencies.
        nearest = std::min(nearest, s.center[j] - limits.lower[j]);
        nearest = std::min(nearest, limits.upper[j] - s.center[j]);
    }
    if constexpr (reduce_all_planes<T>) {
        if (!valid_center_radius(s.center, s.radius))
            return containment::outside;
    }
    if (nearest < -s.radius)
        return containment::outside;
    return nearest < s.radius ? containment::intersecting : containment::inside;
}
template <floating T, class Shape>
inline bool classify_axis_aligned(const frustum<T> &f, std::span<const Shape> input,
                                  std::span<containment> output) noexcept {
    aabb<T> limits;
    // Missing planes cannot cut even a maximum-radius sphere. Finite limits
    // for points also reject infinite coordinates without a separate scan.
    if (!axis_aligned_limits<T, std::same_as<Shape, sphere<T>>>(f, limits))
        return false;
    for (std::size_t i = 0; i < input.size(); ++i)
        output[i] = classify_with_limits(limits, input[i]);
    return true;
}
// Each plane chooses the same two support corners for every box. Pointers to
// members select the endpoints without assuming a layout for aabb or vec.
template <bool AllActive, floating T>
inline void classify_boxes(const frustum<T> &f, std::span<const aabb<T>> input,
                           std::span<containment> output) noexcept {
    using bound = vec<T, 3> aabb<T>::*;
    struct corners {
        const plane<T> *face;
        bound positive[3], negative[3];
    };
    std::array<corners, 6> support;
    std::size_t count = 0;
    for (std::size_t i = 0; i < f.planes.size(); ++i) {
        if (!AllActive && (f.active_mask & (1U << i)) == 0)
            continue;
        auto &entry = support[count++];
        entry.face = &f.planes[i];
        for (std::size_t j = 0; j < 3; ++j) {
            const bool positive = f.planes[i].normal[j] >= T(0);
            entry.positive[j] = positive ? &aabb<T>::upper : &aabb<T>::lower;
            entry.negative[j] = positive ? &aabb<T>::lower : &aabb<T>::upper;
        }
    }
    for (std::size_t n = 0; n < input.size(); ++n) {
        const auto &box = input[n];
        auto state = containment::outside;
        if (box.valid()) {
            state = containment::inside;
            for (std::size_t i = 0; i < (AllActive ? support.size() : count); ++i) {
                const auto &face = AllActive ? f.planes[i] : *support[i].face;
                const auto corner = [&](const bound (&bounds)[3]) {
                    return vec<T, 3>{(box.*bounds[0])[0], (box.*bounds[1])[1],
                                     (box.*bounds[2])[2]};
                };
                if (face.signed_distance(corner(support[i].positive)) < T(0)) {
                    state = containment::outside;
                    break;
                }
                if (face.signed_distance(corner(support[i].negative)) < T(0))
                    state = containment::intersecting;
            }
        }
        output[n] = state;
    }
}
// Test the weaker of each pair of mirrored side planes. Their common depth
// term makes the ordering depend only on the support coordinates.
template <floating T> struct perspective_box_limits {
    vec<T, 3> left, bottom;
    T lower, upper;
    bool positive_depth;

    // A run well beyond one side can share an inexpensive rejection test.
    // The slope margin avoids rounded contacts. The unit floor and normal
    // side coefficient keep the rejected side product out of the subnormal range.
    [[nodiscard]] std::size_t outside_prefix(std::span<const aabb<T>> input) const noexcept {
        if (input.size() < 8)
            return 0;
        const auto &first = input.front();
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const bool high = first.lower[axis] > T(1);
            if (!high && !(first.upper[axis] < T(-1)))
                continue;
            const auto same_side = [&](const aabb<T> &box) {
                return high ? box.lower[axis] > T(1) : box.upper[axis] < T(-1);
            };
            if (!same_side(input.back()) || !same_side(input[input.size() / 2]))
                continue;
            const auto &normal = axis == 0 ? left : bottom;
            if (!(normal[axis] >= std::numeric_limits<T>::min()))
                continue;
            const T slope = T(1.125) * std::abs(normal[2] / normal[axis]);
            if (!(slope >= std::numeric_limits<T>::min() && is_finite(slope)))
                continue;
            const auto beyond = [&](const aabb<T> &box) {
                const T front = positive_depth ? box.upper[2] : box.lower[2];
                const T side = high ? box.lower[axis] : -box.upper[axis];
                return side > std::max(T(1), std::abs(front) * slope);
            };
            if (beyond(input[7]) && beyond(first)) {
                std::size_t count = 1;
                while (count < input.size() && beyond(input[count]))
                    ++count;
                return count >= 8 ? count : 0;
            }
        }
        return 0;
    }

    template <bool Square, bool SingleDepthPlane = false>
    void classify(std::span<const aabb<T>> input,
                  std::span<containment> output) const noexcept {
        // Use the same three-component dot product as the scalar plane test.
        // Dropping a zero term can change multiply-add contraction at contact.
        const auto above_sides = [&](T sx, T sy, T depth) {
            if constexpr (Square) {
                const T side = std::min(sx, sy);
                return dot(left, vec<T, 3>{side, sy, depth}) >= T(0);
            } else {
                const vec<T, 3> point{sx, sy, depth};
                return dot(left, point) >= T(0) && dot(bottom, point) >= T(0);
            }
        };
        // Inflate the side slope to reserve near-cancellation for the original dot
        // product. The unit floor below keeps the rejected side product normal.
        const T side_slope = SingleDepthPlane && left[0] >= std::numeric_limits<T>::min() &&
                             std::abs(left[2]) >= std::numeric_limits<T>::min()
            ? std::abs(left[2] / left[0]) * (T(1) + T(8) * std::numeric_limits<T>::epsilon())
            : std::numeric_limits<T>::infinity();
        std::size_t i = 0;
        while (i < input.size()) {
            if (!input[i].valid()) {
                const auto first = i++;
                // An empty or unordered first interval alone rejects a box.
                // Skip complete runs before examining the other coordinates.
                for (; input.size() - i >= 8; i += 8) {
                    unsigned ordered = 0;
                    for (std::size_t k = 0; k < 8; ++k)
                        ordered |= static_cast<unsigned>(
                            input[i + k].lower[0] <= input[i + k].upper[0]);
                    if (ordered)
                        break;
                }
                while (i < input.size() && !input[i].valid())
                    ++i;
                std::fill(output.begin() + static_cast<std::ptrdiff_t>(first),
                          output.begin() + static_cast<std::ptrdiff_t>(i), containment::outside);
                continue;
            }
            const auto end = i + std::min<std::size_t>(input.size() - i, 32);
            for (; i < end; ++i) {
                const auto &lo = input[i].lower, &hi = input[i].upper;
                const T front = positive_depth ? hi[2] : lo[2];
                if constexpr (SingleDepthPlane) {
                    // With an unbounded depth interval a side plane often rejects first.
                    if (hi[0] < -std::max(T(1), std::abs(front) * side_slope)) {
                        output[i] = containment::outside;
                        continue;
                    }
                }
                if (!(hi[2] >= lower && lo[2] <= upper)) {
                    output[i] = containment::outside;
                    continue;
                }
                const bool valid = input[i].valid();
                if constexpr (SingleDepthPlane) {
                    if (!valid) {
                        output[i] = containment::outside;
                        continue;
                    }
                }
                const T back = positive_depth ? lo[2] : hi[2];
                const unsigned overlaps = valid & static_cast<unsigned>(
                    above_sides(std::min(hi[0], -lo[0]), std::min(hi[1], -lo[1]), front));
                const unsigned inside = static_cast<unsigned>(lo[2] >= lower) &
                    static_cast<unsigned>(hi[2] <= upper) & static_cast<unsigned>(
                    above_sides(std::min(lo[0], -hi[0]), std::min(lo[1], -hi[1]), back));
                output[i] = overlaps ? (inside ? containment::inside : containment::intersecting)
                                     : containment::outside;
            }
        }
    }
};

template <floating T>
inline bool classify_perspective_boxes(const frustum<T> &f, std::span<const aabb<T>> input,
                                       std::span<containment> output) noexcept {
    const auto &[left, right, bottom, top, a, b] = f.planes;
    const T x = left.normal[0], y = bottom.normal[1];
    const T zx = left.normal[2], zy = bottom.normal[2];
    if (!(x > T(0) && x <= T(1) && y > T(0) && y <= T(1)) ||
        left.normal[1] != T(0) || right.normal != vec<T, 3>{-x, T(0), zx} ||
        bottom.normal[0] != T(0) || top.normal != vec<T, 3>{T(0), -y, zy} ||
        !((zx > T(0) && zy > T(0)) || (zx < T(0) && zy < T(0))) ||
        std::abs(zx) > T(1) || std::abs(zy) > T(1) ||
        left.offset != T(0) || right.offset != T(0) || bottom.offset != T(0) || top.offset != T(0))
        return false;
    // A missing depth plane leaves that end of the interval unbounded.
    // Only inspect active planes, including for user-constructed frusta.
    const bool has_a = (f.active_mask & 16U) != 0;
    const bool has_b = (f.active_mask & 32U) != 0;
    const auto &depth = has_a ? a : b;
    const T z = depth.normal[2];
    if (std::abs(z) != T(1) || depth.normal[0] != T(0) || depth.normal[1] != T(0) ||
        !is_finite(depth.offset))
        return false;
    T opposite = std::numeric_limits<T>::infinity();
    if (has_a && has_b) {
        if (b.normal != -depth.normal || !is_finite(b.offset))
            return false;
        opposite = b.offset;
    }
    const perspective_box_limits<T> limits{left.normal, bottom.normal,
                                           z > T(0) ? -depth.offset : -opposite,
                                           z > T(0) ? opposite : depth.offset, zx > T(0)};
    if (!has_a || !has_b) {
        // Probe the far end before checking the prefix for a common rejecting side.
        const auto &box = input.back();
        const T abs_depth = std::max(T(1), std::abs(zx > T(0) ? box.upper[2] : box.lower[2]));
        const bool lateral = box.lower[0] > abs_depth || box.upper[0] < -abs_depth ||
                             box.lower[1] > abs_depth || box.upper[1] < -abs_depth;
        const auto rejected = lateral ? limits.outside_prefix(input) : 0;
        if (rejected != 0) {
            std::fill_n(output.begin(), rejected, containment::outside);
            if (rejected == input.size())
                return true;
            input = input.subspan(rejected);
            output = output.subspan(rejected);
        }

        if (x == y && zx == zy)
            limits.template classify<true, true>(input, output);
        else
            limits.template classify<false, true>(input, output);
        return true;
    }
    if (x == y && zx == zy)
        limits.template classify<true>(input, output);
    else
        limits.template classify<false>(input, output);
    return true;
}
// Opposite normals project a box onto the same interval with reversed
// endpoints. Both planes can therefore share two dot products.
template <floating T>
inline bool classify_parallel_pairs(const frustum<T> &f, std::span<const aabb<T>> input,
                                    std::span<containment> output) noexcept {
    using endpoint = vec<T, 3> aabb<T>::*;
    struct interval {
        vec<T, 3> normal;
        T lower, upper;
        endpoint high[3], low[3];
    };
    std::array<interval, 3> axes;
    for (std::size_t j = 0; j < axes.size(); ++j) {
        auto &axis = axes[j];
        const auto &p = f.planes[2 * j], &q = f.planes[2 * j + 1];
        if (q.normal != -p.normal || !is_finite(p.offset) || !is_finite(q.offset))
            return false;
        axis.normal = p.normal;
        axis.lower = -p.offset;
        axis.upper = q.offset;
        for (std::size_t k = 0; k < 3; ++k) {
            if (!(std::abs(axis.normal[k]) <= T(1)))
                return false;
            const bool positive = axis.normal[k] >= T(0);
            axis.high[k] = positive ? &aabb<T>::upper : &aabb<T>::lower;
            axis.low[k] = positive ? &aabb<T>::lower : &aabb<T>::upper;
        }
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto &box = input[i];
        auto state = containment::outside;
        if (box.valid()) {
            unsigned overlaps = 1, inside = 1;
            for (std::size_t j = 0; j < axes.size(); ++j) {
                const auto &axis = axes[j];
                const auto project = [&](const endpoint (&ends)[3]) {
                    return dot(axis.normal, vec<T, 3>{(box.*ends[0])[0], (box.*ends[1])[1],
                                                      (box.*ends[2])[2]});
                };
                const T hi = project(axis.high);
                if (j == 0 && hi < axis.lower) {
                    overlaps = 0;
                    break;
                }
                const T lo = project(axis.low);
                overlaps &= static_cast<unsigned>(hi >= axis.lower && lo <= axis.upper);
                if (!overlaps)
                    break;
                inside &= static_cast<unsigned>(lo >= axis.lower && hi <= axis.upper);
            }
            state = overlaps ? (inside ? containment::inside : containment::intersecting)
                             : containment::outside;
        }
        output[i] = state;
    }
    return true;
}
template <floating T, class Shape>
[[nodiscard]] constexpr const vec<T, 3> &shape_center(const Shape &shape) noexcept {
    if constexpr (std::same_as<Shape, sphere<T>>)
        return shape.center;
    else
        return shape;
}

// A fixed number of projections allows vectorization across shapes.
// Three projections suffice for six planes with opposing normals.
template <std::size_t Projections, floating T, class Shape>
[[nodiscard]] inline std::size_t classify_dense_planes(const frustum<T> &f,
                                                       std::span<const Shape> input,
                                                       std::span<containment> output) noexcept {
    const auto &planes = f.planes;
    // A multiple of a full vector avoids a separate scalar epilogue for
    // every specialization. The caller handles the remaining shapes once.
    constexpr std::size_t width = 16 / sizeof(T);
    const std::size_t end = input.size() - input.size() % width;
    for (std::size_t i = 0; i < end; ++i) {
        const auto &shape = input[i];
        const auto &center = shape_center<T>(shape);
        T radius{};
        if constexpr (std::same_as<Shape, sphere<T>>)
            radius = shape.radius;
        const bool valid = valid_center_radius(center, radius);
        T nearest = std::numeric_limits<T>::infinity();
        if constexpr (Projections == 3) {
            // Projection onto the opposite normal is the negated dot
            // product. Apply each plane's offset separately for tangencies.
            for (std::size_t j = 0; j < 6; j += 2) {
                const T v = dot(planes[j].normal, center);
                nearest = std::min(nearest, v + planes[j].offset);
                nearest = std::min(nearest, planes[j + 1].offset - v);
            }
        } else {
            for (std::size_t j = 0; j < Projections; ++j) {
                const auto &plane = planes[j];
                nearest = std::min(nearest, plane.signed_distance(center));
            }
        }
        output[i] = !valid || nearest < -radius
                        ? containment::outside
                        : (nearest < radius ? containment::intersecting : containment::inside);
    }
    return end;
}

// For a sphere the nearest signed distance decides both containment tests.
// A point is the zero-radius case. Keep the current minimum as the first
// operand so a NaN plane distance is ignored, as in the scalar comparisons.
template <floating T, class Shape, class Plane, std::size_t Extent>
inline void classify_planes(std::span<Plane, Extent> planes, std::span<const Shape> input,
                            std::span<containment> output) noexcept {
    const auto plane_at = [&](std::size_t i) -> const plane<T> & {
        if constexpr (std::same_as<Plane, const plane<T>>)
            return planes[i];
        else
            return *planes[i];
    };
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto &shape = input[i];
        const auto &center = shape_center<T>(shape);
        T radius{};
        if constexpr (std::same_as<Shape, sphere<T>>)
            radius = shape.radius;
        const bool valid = is_finite(center) && std::isfinite(radius) && radius >= T(0);
        if (!valid) {
            output[i] = containment::outside;
            continue;
        }
        T nearest = std::numeric_limits<T>::infinity();
        // Reject against the first pair together, then reduce the remaining
        // distances without branching once per plane on this backend.
        const std::size_t first = std::min(std::size_t(2), planes.size());
        for (std::size_t j = 0; j < first; ++j)
            nearest = std::min(nearest, plane_at(j).signed_distance(center));
        if (nearest < -radius) {
            output[i] = containment::outside;
            continue;
        }
        for (std::size_t j = first; j < planes.size(); ++j)
            nearest = std::min(nearest, plane_at(j).signed_distance(center));
        output[i] = nearest < -radius ? containment::outside
                                      : (nearest < radius ? containment::intersecting
                                                          : containment::inside);
    }
}
// A failed endpoint test on one axis is sufficient to reject a box. Classify the
// lone possible survivor normally. Leave the first dense block to the regular path.
template <floating T, class Predicate>
inline std::size_t classify_sparse_blocks(const frustum<T> &f, std::span<const aabb<T>> input,
                                          std::span<containment> output, Predicate possible) noexcept {
    constexpr std::size_t width = 8;
    std::size_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    // Skip fully rejected groups without building a survivor mask or writing
    // each small block. A dense suffix can resume directly at the first survivor group.
    const bool first_possible = possible(input.front());
    const bool leading_survivor = first_possible && input.size() >= 2048 && !possible(input[1]);
    if ((!first_possible || leading_survivor) && !possible(input[7])) {
        constexpr std::size_t group = 32;
        if (leading_survivor) {
            i = 1;
            while (i < group && !possible(input[i]))
                ++i;
        }
        while (input.size() - i >= group) {
            unsigned any = 0;
            for (std::size_t j = 0; j + 1 < group; ++j)
                any |= static_cast<unsigned>(possible(input[i + j]));
            if (any != 0)
                break;
            // A survivor at the group boundary can be left for the scalar tail.
            i += group - 1;
            if (possible(input[i]))
                break;
            ++i;
        }
        std::fill_n(output.begin(), i, containment::outside);
        if (leading_survivor)
            output.front() = classify(f, input.front());
        if (input.size() - i <= 2) {
            for (; i < input.size(); ++i)
                output[i] = classify(f, input[i]);
            return i;
        }
    }
#endif
    if (possible(input[i + 1]) || (possible(input.back()) && possible(input[i + (input.size() - i) / 2])))
        return i;
    for (; input.size() - i >= width; i += width) {
        unsigned live = 0;
        for (std::size_t j = 0; j < width; ++j)
            live |= static_cast<unsigned>(possible(input[i + j])) << j;
        if (live != 0 && !std::has_single_bit(live))
            return i;
        std::fill_n(output.begin() + static_cast<std::ptrdiff_t>(i), width, containment::outside);
        if (live != 0) {
            const auto j = static_cast<std::size_t>(std::countr_zero(live));
            output[i + j] = classify(f, input[i + j]);
        }
    }
    for (; i < input.size(); ++i)
        output[i] = classify(f, input[i]);
    return i;
}
template <floating T>
inline std::size_t classify_sparse_boxes(const frustum<T> &f, std::span<const aabb<T>> input,
                                         std::span<containment> output) noexcept {
    const auto &sample = input[2];
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!(sample.lower[axis] <= sample.upper[axis])) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
            // The regular x86 loop already skips long runs with an empty X interval.
            if (axis == 0 && input.size() >= 256)
                return 0;
#else
            // A coherent run of NaN X minima needs only one load per box.
            if (axis == 0 && input.size() >= 2048 && std::isnan(sample.lower[0]) &&
                std::isnan(input.front().lower[0])) {
                constexpr std::size_t width = 16;
                std::size_t count = 0;
                while (input.size() - count >= width) {
                    unsigned ordered = 0;
                    for (std::size_t j = 0; j < width; ++j)
                        ordered |= static_cast<unsigned>(!std::isnan(input[count + j].lower[0]));
                    if (ordered != 0)
                        break;
                    count += width;
                }
                if (count != 0) {
                    std::fill_n(output.begin(), count, containment::outside);
                    return count;
                }
            }
#endif
            return classify_sparse_blocks(f, input, output, [axis](const aabb<T> &box) {
                return box.lower[axis] <= box.upper[axis];
            });
        }
        if (sample.lower[axis] < std::numeric_limits<T>::lowest())
            return classify_sparse_blocks(f, input, output, [axis](const aabb<T> &box) {
                return box.lower[axis] >= std::numeric_limits<T>::lowest();
            });
        if (sample.upper[axis] > std::numeric_limits<T>::max())
            return classify_sparse_blocks(f, input, output, [axis](const aabb<T> &box) {
                return box.upper[axis] <= std::numeric_limits<T>::max();
            });
    }
    return 0;
}
template <floating T, class Shape>
inline void classify_active_planes(const frustum<T> &f, std::span<const Shape> input,
                                   std::span<containment> output) noexcept {
    const auto mask = f.active_mask & 63U;
    std::array<const plane<T> *, 6> planes;
    std::size_t count = 0;
    for (std::size_t i = 0; i < f.planes.size(); ++i)
        if ((mask & (1U << i)) != 0)
            planes[count++] = &f.planes[i];
    classify_planes<T>(std::span{planes}.first(count), input, output);
}
template <floating T, class Shape>
inline void classify_range(const frustum<T> &f, std::span<const Shape> input,
                           std::span<containment> output) noexcept {
    if constexpr (std::same_as<Shape, aabb<T>>) {
        if (input.size() >= 64) {
            // An active coordinate plane has a zero or signed unit X component.
            const auto &x = f.planes[0].normal[0];
            if (((f.active_mask & 1U) == 0 || x == T(0) || std::abs(x) == T(1)) &&
                classify_axis_aligned(f, input, output))
                return;
            if (!input[2].valid()) {
                const auto consumed = classify_sparse_boxes(f, input, output);
                if (consumed == input.size())
                    return;
                // Continue at the first block with multiple possible survivors.
                input = input.subspan(consumed);
                output = output.subspan(consumed);
            }
            const auto mask = f.active_mask & 63U;
            if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
                // Short unbounded batches ending in an invalid box benefit
                // from checking validity first in the generic plane loop.
                const bool single_depth = mask == 31U || mask == 47U;
                if (mask == 63U || (single_depth && (input.size() >= 4096 || input.back().valid()))) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
                    // Sampling only selects between equivalent kernels.
                    const bool try_perspective = input[input.size() / 4].valid() ||
                        input[input.size() / 2].valid() || input.back().valid();
#else
                    constexpr bool try_perspective = true;
#endif
                    if (try_perspective && classify_perspective_boxes(f, input, output))
                        return;
                }
#if defined(__aarch64__) || defined(_M_ARM64)
                if (input.size() >= 256 && mask == 63U && input.front().valid() &&
                    classify_parallel_pairs(f, input, output))
                    return;
#endif
            }
            if (mask == 63U) {
                classify_boxes<true>(f, input, output);
            } else {
                classify_boxes<false>(f, input, output);
            }
            return;
        }
    }
#if defined(__aarch64__) || defined(_M_ARM64) || \
    (CHMATH_ENABLE_SIMD && (defined(__SSE2__) || defined(_M_X64)))
    if constexpr ((std::same_as<T, float> || std::same_as<T, double>) &&
                  (std::same_as<Shape, vec<T, 3>> || std::same_as<Shape, sphere<T>>)) {
        if (input.size() >= 64) {
            if (classify_axis_aligned(f, input, output))
                return;
            const auto mask = f.active_mask & 63U;
            if constexpr (reduce_all_planes<T>) {
                if ((mask & 31U) == 31U) {
                    const auto &p = f.planes;
                    const bool paired = mask == 63U && p[1].normal == -p[0].normal &&
                                        p[3].normal == -p[2].normal && p[5].normal == -p[4].normal;
                    std::size_t end;
                    if (paired)
                        end = classify_dense_planes<3>(f, input, output);
                    else if (mask == 63U)
                        end = classify_dense_planes<6>(f, input, output);
                    else
                        end = classify_dense_planes<5>(f, input, output);
                    for (std::size_t i = end; i < input.size(); ++i)
                        output[i] = classify(f, input[i]);
                    return;
                }
#if defined(__aarch64__) || defined(_M_ARM64)
                classify_active_planes(f, input, output);
                return;
#endif
            } else {
                if ((f.active_mask & 63U) == 63U) {
                    classify_planes<T>(std::span{f.planes}, input, output);
                } else {
                    std::array<plane<T>, 6> planes;
                    std::size_t count = 0;
                    for (std::size_t i = 0; i < f.planes.size(); ++i)
                        if ((f.active_mask & (1U << i)) != 0)
                            planes[count++] = f.planes[i];
                    classify_planes<T>(std::span<const plane<T>>{planes}.first(count), input, output);
                }
                return;
            }
        }
    }
#endif
    for (std::size_t i = 0; i < input.size(); ++i)
        output[i] = classify(f, input[i]);
}
} // namespace detail
template <floating T, class Shape>
    requires requires(const frustum<T> &f, const Shape &shape) {
        { classify(f, shape) } -> std::same_as<containment>;
    }
[[nodiscard]] inline bool classify_batch(const frustum<T> &f, std::span<const Shape> input,
                                         std::span<containment> output) noexcept {
    if (input.size() != output.size() || detail::spans_overlap(input, output) ||
        detail::spans_overlap(std::span<const frustum<T>>{&f, 1}, output))
        return false;
    detail::classify_range(f, input, output);
    return true;
}
// Opt-in parallel overloads. The whole-batch contract is checked first, then
// the query is split into independent cache-line-aligned ranges; see the note
// in chmath/simd/batch.hpp for the exact guarantees. The interval endpoints are
// explicit here so that the worker count is never confused with a t value.
template <floating T, std::size_t N>
[[nodiscard]] inline bool
intersect_many(const prepared_ray<T, N> &r, std::span<const aabb<T, N>> boxes,
               std::span<std::optional<ray_interval<T>>> output, T lo, T hi, unsigned workers) {
    if (boxes.size() != output.size() || !detail::valid_interval(lo, hi) ||
        detail::spans_overlap(boxes, output) ||
        detail::spans_overlap(std::span<const prepared_ray<T, N>>{&r, 1}, output))
        return false;
    parallel_for(output.size(), workers, sizeof(std::optional<ray_interval<T>>),
                 [&](std::size_t begin, std::size_t end) {
                     for (std::size_t i = begin; i < end; ++i)
                         output[i] = r.intersect(boxes[i], lo, hi);
                 });
    return true;
}
template <floating T, class Shape>
    requires requires(const frustum<T> &f, const Shape &shape) {
        { classify(f, shape) } -> std::same_as<containment>;
    }
[[nodiscard]] inline bool classify_batch(const frustum<T> &f, std::span<const Shape> input,
                                         std::span<containment> output, unsigned workers) {
    if (input.size() != output.size() || detail::spans_overlap(input, output) ||
        detail::spans_overlap(std::span<const frustum<T>>{&f, 1}, output))
        return false;
    parallel_for(output.size(), workers, sizeof(containment), [&](std::size_t begin,
                                                                  std::size_t end) {
        detail::classify_range(f, input.subspan(begin, end - begin),
                               output.subspan(begin, end - begin));
    });
    return true;
}
} // namespace chm
