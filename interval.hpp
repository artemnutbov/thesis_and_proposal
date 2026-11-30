#include <cassert>
#include <compare>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>

namespace interval_detail {
template <typename T, typename = void>
struct default_distance_traits {};

template <typename T>
struct default_distance_traits<
    T, std::void_t<decltype(std::declval<const T&>() - std::declval<const T&>())>> {
    // if T is a pointer we want distance type to be std::ptrdiff_t not pointer
    using distance_type =
        std::remove_cvref_t<decltype(std::declval<const T&>() - std::declval<const T&>())>;

    static constexpr auto zero() noexcept(noexcept(distance_type{0}))
        requires requires { distance_type{0}; }
    {
        return distance_type{0};
    }

    // fallback for strong types that forbid constructing from raw 0 and expose ::zero() instead
    // negated check avoids ambiguity when both {0} and ::zero() exist(like std::chrono::duration)
    static constexpr auto zero() noexcept(noexcept(distance_type::zero()))
        requires(
            !requires { distance_type{0}; } &&
            requires {
                { distance_type::zero() } -> std::same_as<distance_type>;
            })
    {
        return distance_type::zero();
    }
};
}  // namespace interval_detail

// customization point for non-integral length(). The distance type must own
// its evaluated value and zero() must return the additive identity
template <typename T, typename Enable = void>
struct interval_distance_traits : interval_detail::default_distance_traits<T, Enable> {};

namespace interval_detail {
template <typename T>
using distance_t = typename interval_distance_traits<T>::distance_type;

template <typename T>
concept has_distance = requires(const T& lo, const T& hi) {
    typename interval_distance_traits<T>::distance_type;
    requires std::is_object_v<distance_t<T>>;
    requires(!std::is_array_v<distance_t<T>>);
    requires std::same_as<distance_t<T>, std::remove_cvref_t<distance_t<T>>>;
    requires std::destructible<distance_t<T>>;
    { interval_distance_traits<T>::zero() } -> std::same_as<distance_t<T>>;
    { static_cast<distance_t<T>>(hi - lo) } -> std::same_as<distance_t<T>>;
};

}  // namespace interval_detail

// Half-open interval [lower(), upper()), invariant: lower_ <= upper_(no NaN bounds)
// All empty intervals compare equal and sort first while still keeping their bounds
// Nonempty intervals sort by lower, then upper
//
// About T
// - NaN is invalid as a bound and returns false in contains()
// - Default-constructed endpoints must denote the same value(for empty intervals)
// - Moving lo in a 2-arg ctor requires lo and hi to be different objects when T is nontrivially
// moved.
// - String literals deduce pointer bounds (const char*) use string or string_view for text
template <typename T>
    requires(std::is_object_v<T> && !std::is_array_v<T> && std::same_as<T, std::remove_cv_t<T>> &&
             std::totally_ordered<T> && std::destructible<T>)
class interval {
    T lower_{}, upper_{};

    static constexpr bool nothrow_transfer =
        std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>;

    static constexpr bool is_valid_bounds(const T& lo, const T& hi) noexcept(
        std::floating_point<T> || noexcept(std::ranges::less_equal{}(lo, hi))) {
        if constexpr (std::floating_point<T>)
            // std::ranges::less_equal requires std::totally_ordered, floating_point is
            // std::totally_ordered in compile time but if floating_point is NaN it not
            // std::totally_ordered in runtime and passing it to std::ranges::less_equal is UB
            //
            // std::ranges::less_equal{}(lo, hi) is defined as !(hi < lo)
            // if lo is NaN and hi is 1.0, 1.0 < NaN is false, so !(1.0 < NaN) returns true (wrong)
            // built-in NaN <= 1.0 returns false (correct)
            return lo <= hi;
        else
            // still UB for user floating_point type if pass
            // NaN or something that not std::totally_ordered
            return std::ranges::less_equal{}(lo, hi);
    }

    template <typename Lo, typename Hi>
    static constexpr bool nothrow_bounds =
        std::is_nothrow_constructible_v<T, Lo> && std::is_nothrow_constructible_v<T, Hi> &&
        noexcept(is_valid_bounds(std::declval<const T&>(), std::declval<const T&>()));

    static constexpr bool nothrow_copy_bounds =
        nothrow_bounds<const T&, const T&> &&
        noexcept(std::ranges::less{}(std::declval<const T&>(), std::declval<const T&>()));

    constexpr void check_bounds() const noexcept(noexcept(is_valid_bounds(lower_, upper_))) {
        assert(is_valid_bounds(lower_, upper_) &&
               "invalid interval bounds: unordered or lower > upper");
    }

    static consteval bool endpoint_comparison_is_nothrow() {
        if constexpr (std::three_way_comparable<T>)
            return noexcept(
                std::compare_three_way{}(std::declval<const T&>(), std::declval<const T&>()));
        else
            return noexcept(
                std::ranges::less{}(std::declval<const T&>(), std::declval<const T&>()));
    }

    static constexpr auto compare_endpoints(const T& a,
                                            const T& b) noexcept(endpoint_comparison_is_nothrow()) {
        if constexpr (std::three_way_comparable<T>)
            return std::compare_three_way{}(a, b);
        else {
            // fallback for totally_ordered types that don't define operator<=>
            if (std::ranges::less{}(a, b)) return std::weak_ordering::less;
            if (std::ranges::less{}(b, a)) return std::weak_ordering::greater;
            return std::weak_ordering::equivalent;
        }
    }

public:
    using value_type = T;

    constexpr interval() noexcept(std::is_nothrow_default_constructible_v<T>)
        requires std::default_initializable<T>
    = default;

    constexpr interval(const T& lo, const T& hi) noexcept(nothrow_bounds<const T&, const T&>)
        requires std::copy_constructible<T>
        : lower_(lo), upper_(hi) {
        check_bounds();
    }

    constexpr interval(T&& lo, T&& hi) noexcept(nothrow_bounds<T&&, T&&>)
        requires std::move_constructible<T>
        : lower_(std::move(lo)), upper_(std::move(hi)) {
        check_bounds();
    }

    constexpr interval(const T& lo, T&& hi) noexcept(nothrow_bounds<const T&, T&&>)
        requires std::copy_constructible<T>
        : lower_(lo), upper_(std::move(hi)) {
        check_bounds();
    }

    constexpr interval(T&& lo, const T& hi) noexcept(nothrow_bounds<T&&, const T&>)
        requires std::copy_constructible<T>
        : lower_(std::move(lo)), upper_(hi) {
        check_bounds();
    }

    constexpr interval(const interval&) = default;

    constexpr interval(interval&&)
        requires std::is_trivially_move_constructible_v<T>
    = default;

    // every step including resetting both source bounds, must be nonthrowing
    // otherwise an rvalue can use the copy constructor when T is copyable
    constexpr interval(interval&& other) noexcept
        requires(!std::is_trivially_move_constructible_v<T> && nothrow_transfer &&
                 std::is_nothrow_default_constructible_v<T>)
        : lower_(std::move(other.lower_)), upper_(std::move(other.upper_)) {
        other.lower_ = T();
        other.upper_ = T();
    }

    constexpr interval& operator=(const interval&) noexcept
        requires std::is_nothrow_copy_assignable_v<T>
    = default;

    constexpr interval& operator=(const interval& other) noexcept(
        std::is_nothrow_copy_constructible_v<T>)
        requires(!std::is_nothrow_copy_assignable_v<T> && std::copy_constructible<T> &&
                 std::is_nothrow_move_assignable_v<T>)
    {
        // both copies finish before either destination endpoint changes
        interval staged(other);
        lower_ = std::move(staged.lower_);
        upper_ = std::move(staged.upper_);
        return *this;
    }

    constexpr interval& operator=(interval&&)
        requires std::is_trivially_move_assignable_v<T>
    = default;

    // swaps so other ends up with our valid old bounds instead of moving from values
    constexpr interval& operator=(interval&& other) noexcept
        requires(!std::is_trivially_move_assignable_v<T> && nothrow_transfer)
    {
        swap(other);
        return *this;
    }

    [[nodiscard]] constexpr const T& lower() const noexcept {
        return lower_;
    }
    [[nodiscard]] constexpr const T& upper() const noexcept {
        return upper_;
    }

    [[nodiscard]] constexpr bool empty() const
        noexcept(noexcept(std::ranges::equal_to{}(lower_, upper_))) {
        return std::ranges::equal_to{}(lower_, upper_);
    }

    // cast to unsigned to prevent signed overflow UB
    [[nodiscard]] constexpr auto length() const noexcept
        requires(std::integral<T> && !std::same_as<T, bool>)
    {
        using U = std::make_unsigned_t<T>;
        return static_cast<U>(static_cast<U>(upper_) - static_cast<U>(lower_));
    }

    [[nodiscard]] constexpr auto length() const
        noexcept(noexcept(empty()) && noexcept(interval_distance_traits<T>::zero()) &&
                 noexcept(static_cast<interval_detail::distance_t<T>>(upper_ - lower_)))
        requires(!std::integral<T> && interval_detail::has_distance<T>)
    {
        using D = interval_detail::distance_t<T>;
        if (empty()) return interval_distance_traits<T>::zero();  // avoids inf - inf == NaN
        return static_cast<D>(upper_ - lower_);
    }

    [[nodiscard]] constexpr auto elements() const
        noexcept(noexcept(std::views::iota(lower_, upper_)))
        requires(std::integral<T> && !std::same_as<T, bool>)
    {
        return std::views::iota(lower_, upper_);
    }

    [[nodiscard]] constexpr bool contains(const T& value) const
        noexcept(std::floating_point<T> || noexcept(std::ranges::less_equal{}(lower_, value) &&
                                                    std::ranges::less{}(value, upper_))) {
        // returns false for NaN
        if constexpr (std::floating_point<T>) return lower_ <= value && value < upper_;

        return std::ranges::less_equal{}(lower_, value) && std::ranges::less{}(value, upper_);
    }

    [[nodiscard]] constexpr bool includes(const interval& other) const
        noexcept(noexcept(other.empty() || (std::ranges::less_equal{}(lower_, other.lower_) &&
                                            std::ranges::less_equal{}(other.upper_, upper_)))) {
        return other.empty() || (std::ranges::less_equal{}(lower_, other.lower_) &&
                                 std::ranges::less_equal{}(other.upper_, upper_));
    }

    [[nodiscard]] constexpr bool overlaps(const interval& other) const
        noexcept(noexcept(!empty() && !other.empty() && std::ranges::less{}(lower_, other.upper_) &&
                          std::ranges::less{}(other.lower_, upper_))) {
        return !empty() && !other.empty() && std::ranges::less{}(lower_, other.upper_) &&
               std::ranges::less{}(other.lower_, upper_);
    }

    // true when both are nonempty and either overlap or touch
    [[nodiscard]] constexpr bool contiguous(const interval& other) const
        noexcept(noexcept(!empty() && !other.empty() &&
                          std::ranges::less_equal{}(lower_, other.upper_) &&
                          std::ranges::less_equal{}(other.lower_, upper_))) {
        return !empty() && !other.empty() && std::ranges::less_equal{}(lower_, other.upper_) &&
               std::ranges::less_equal{}(other.lower_, upper_);
    }

    [[nodiscard]] constexpr interval intersection(const interval& other) const
        noexcept(nothrow_copy_bounds)
        requires std::copy_constructible<T>
    {
        const T& lo = std::ranges::less{}(lower_, other.lower_) ? other.lower_ : lower_;
        const T& hi = std::ranges::less{}(upper_, other.upper_) ? upper_ : other.upper_;
        if (std::ranges::less{}(lo, hi)) return interval{lo, hi};
        return interval{lo, lo};  // empty interval without needing T to be default-constructible
    }

    [[nodiscard]] constexpr interval hull(const interval& other) const
        noexcept(nothrow_copy_bounds && noexcept(empty()))
        requires std::copy_constructible<T>
    {
        if (empty()) return other;
        if (other.empty()) return *this;
        const T& lo = std::ranges::less{}(other.lower_, lower_) ? other.lower_ : lower_;
        const T& hi = std::ranges::less{}(upper_, other.upper_) ? other.upper_ : upper_;
        return interval{lo, hi};
    }

    friend constexpr bool operator==(const interval& a,
                                     const interval& b) noexcept(noexcept(a.empty())) {
        const bool a_empty = a.empty(), b_empty = b.empty();
        if (a_empty || b_empty) return a_empty && b_empty;
        return std::ranges::equal_to{}(a.lower_, b.lower_) &&
               std::ranges::equal_to{}(a.upper_, b.upper_);
    }

    friend constexpr auto operator<=>(const interval& a, const interval& b) noexcept(
        noexcept(a.empty()) && noexcept(compare_endpoints(a.lower_, b.lower_))) {
        // cap at weak_ordering because [1, 1) and [2, 2) are equal but have different bounds
        using R = std::common_comparison_category_t<decltype(compare_endpoints(a.lower_, b.lower_)),
                                                    std::weak_ordering>;
        const bool a_empty = a.empty(), b_empty = b.empty();
        if (a_empty) return b_empty ? R::equivalent : R::less;
        if (b_empty) return R::greater;
        if (auto cmp = compare_endpoints(a.lower_, b.lower_); cmp != 0) return static_cast<R>(cmp);
        return static_cast<R>(compare_endpoints(a.upper_, b.upper_));
    }

    constexpr void swap(interval& other) noexcept
        requires nothrow_transfer
    {
        if (this == std::addressof(other)) return;
        // swap via moves instead of T::swap so a noexcept custom swap with hidden
        // allocator preconditions (like POCS == false) can't cause UB
        const auto exchange = [](T& a, T& b) noexcept {
            T saved(std::move(a));
            a = std::move(b);
            b = std::move(saved);
        };
        exchange(lower_, other.lower_);
        exchange(upper_, other.upper_);
    }

    friend constexpr void swap(interval& a, interval& b) noexcept
        requires nothrow_transfer
    {
        a.swap(b);
    }

    template <std::size_t I>
        requires(I < 2)
    [[nodiscard]] friend constexpr const T& get(const interval& value) noexcept {
        if constexpr (I == 0)
            return value.lower_;
        else
            return value.upper_;
    }
};

template <typename T>
interval(T, T) -> interval<T>;

namespace std {
template <typename T>
struct tuple_size<::interval<T>> : integral_constant<size_t, 2> {};

template <size_t I, typename T>
    requires(I < 2)
struct tuple_element<I, ::interval<T>> {
    // const so structured bindings can't mutate bounds and break lower_ <= upper_
    using type = const T;
};

template <typename T>
    requires(is_default_constructible_v<hash<T>> &&
             is_invocable_r_v<size_t, const hash<T>&, const T&>)
struct hash<::interval<T>> {
    [[nodiscard]] size_t operator()(const ::interval<T>& value) const
        noexcept(noexcept(value.empty()) && noexcept(hash<T>{}) &&
                 is_nothrow_invocable_r_v<size_t, const hash<T>&, const T&>) {
        if (value.empty()) return 0;  // all empty intervals have same hash

        const hash<T> hash_endpoint{};
        const size_t lo = hash_endpoint(value.lower());
        const size_t hi = hash_endpoint(value.upper());
        // mix the seeded lower hash before combining it with the upper hash
        // so zero hashes do not stay
        const auto mixed_lower = mix(lo + 0x9e3779b97f4a7c15ULL);
        return static_cast<size_t>(mix(mixed_lower ^ hi));
    }

private:
    // used SplitMix64 for mixing
    // from: https://github.com/Quuxplusone/Xoshiro256ss/blob/main/splitmix64.h
    static constexpr uint_least64_t mix(uint_least64_t bits) noexcept {
        bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
        bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
        return bits ^ (bits >> 31);
    }
};

}  // namespace std
