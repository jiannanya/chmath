#pragma once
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
template <floating T>
[[nodiscard]] inline bool axis_aligned_limits(const frustum<T> &f, aabb<T> &limits) noexcept {
    limits.lower = vec<T, 3>{std::numeric_limits<T>::lowest()};
    limits.upper = vec<T, 3>{std::numeric_limits<T>::max()};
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
template <floating T>
inline bool classify_axis_aligned(const frustum<T> &f, std::span<const aabb<T>> input,
                                  std::span<containment> output) noexcept {
    aabb<T> limits;
    if (!axis_aligned_limits(f, limits))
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
template <floating T, class Shape>
inline void classify_range(const frustum<T> &f, std::span<const Shape> input,
                           std::span<containment> output) noexcept {
    if constexpr (std::same_as<Shape, aabb<T>>) {
        if (input.size() >= 64) {
            if (classify_axis_aligned(f, input, output))
                return;
            if ((f.active_mask & 63U) == 63U)
                classify_boxes<true>(f, input, output);
            else
                classify_boxes<false>(f, input, output);
            return;
        }
    }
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
