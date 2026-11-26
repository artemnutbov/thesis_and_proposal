#include <algorithm>
#include <array>
#include <cassert>
#include <compare>
#include <concepts>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include <version>

#include "interval.hpp"

// Set of points stored as a sorted vector of nonempty, gapped half-open intervals
// Overlapping or touching intervals get merged on insert
// iteration and size() count stored intervals, not individual points
// strong exception guarantee(on an exception set is left unchanged)
template <typename T, typename Allocator = std::allocator<interval<T>>>
    requires(requires { typename interval<T>; } && std::copy_constructible<T> &&
             std::copy_constructible<interval<T>> && std::movable<interval<T>> &&
             std::same_as<typename Allocator::value_type, interval<T>>)
class flat_interval_set {
public:
    using point_type = T;
    using interval_type = interval<T>;
    using key_type = interval_type;
    using value_type = interval_type;
    using allocator_type = Allocator;
    using container_type = std::vector<value_type, allocator_type>;
    using size_type = typename container_type::size_type;
    using difference_type = typename container_type::difference_type;
    using reference = const value_type&;
    using const_reference = const value_type&;
    using iterator = typename container_type::const_iterator;
    using const_iterator = iterator;
    using reverse_iterator = typename container_type::const_reverse_iterator;
    using const_reverse_iterator = reverse_iterator;

private:
    using alloc_traits = std::allocator_traits<allocator_type>;
    container_type intervals_;

    static constexpr std::ranges::less less{};
    static constexpr std::ranges::less_equal less_equal{};
    static constexpr bool nothrow_shift = std::is_nothrow_move_constructible_v<interval_type> &&
                                          std::is_nothrow_move_assignable_v<interval_type>;

    // std::allocator just constructs the interval directly, even if an STL(like libc++)
    // doesn't mark allocator_traits::construct as noexcept
    static constexpr bool nothrow_relocate =
        (std::same_as<allocator_type, std::allocator<interval_type>> &&
         std::is_nothrow_move_constructible_v<interval_type>) ||
        noexcept(alloc_traits::construct(std::declval<allocator_type&>(),
                                         std::declval<interval_type*>(),
                                         std::declval<interval_type&&>()));
    static constexpr bool nothrow_move_assignment =
        alloc_traits::propagate_on_container_move_assignment::value ||
        alloc_traits::is_always_equal::value;

    static constexpr void sort_and_coalesce(container_type& intervals) {
        if (intervals.size() < 2) return;

        // &interval_type::lower transforms each element before the algorithm compares them
        // tells function to call .lower() on each interval
        if (!std::ranges::is_sorted(intervals, less, &interval_type::lower))
            std::ranges::sort(intervals, less, &interval_type::lower);

        auto current = intervals.begin();
        for (auto next = std::next(current); next != intervals.end(); ++next) {
            if (less(current->upper(), next->lower())) {
                ++current;
                if (current != next) *current = std::move(*next);  // to correct the indexing
            } else if (less(current->upper(), next->upper()))
                // if next is completely inside current we do nothing
                *current = interval_type{current->lower(), next->upper()};
        }
        intervals.erase(std::next(current), intervals.end());
    }

    static constexpr void normalize(container_type& intervals) {
        const auto removed = std::ranges::remove_if(intervals, &interval_type::empty);
        intervals.erase(removed.begin(), removed.end());
        sort_and_coalesce(intervals);
    }

    // both inputs are already sorted, nonempty, and separated by gaps
    [[nodiscard]] static constexpr flat_interval_set union_of(std::span<const interval_type> left,
                                                              std::span<const interval_type> right,
                                                              const allocator_type& alloc) {
        flat_interval_set result(alloc);
        auto& segments = result.intervals_;
        const auto append = [&segments](const interval_type& segment) {
            // if they do not overlap and do not touch
            if (segments.empty() || less(segments.back().upper(), segment.lower()))
                segments.push_back(segment);
            else if (less(segments.back().upper(), segment.upper()))
                // if they overlap or touch
                segments.back() = interval_type{segments.back().lower(), segment.upper()};

            // and do nothing if segment is completely inside
        };

        auto a = left.begin();
        auto b = right.begin();
        while (a != left.end() && b != right.end()) {
            if (less(b->lower(), a->lower()))
                append(*b++);
            else
                append(*a++);
        }
        for (; a != left.end(); ++a) append(*a);
        for (; b != right.end(); ++b) append(*b);
        return result;
    }

    // both inputs are already sorted, nonempty, and separated by gaps
    [[nodiscard]] static constexpr flat_interval_set difference_of(
        std::span<const interval_type> left, std::span<const interval_type> right,
        const allocator_type& alloc) {
        flat_interval_set result(alloc);
        auto b = right.begin();
        for (const auto& a : left) {
            // skip right intervals completely to the left of a
            while (b != right.end() && less_equal(b->upper(), a.lower())) ++b;

            // pointer instead of value so we don't copy T until we actually emit a segment
            const T* next_lower = std::addressof(a.lower());
            while (b != right.end() && less(b->lower(), a.upper())) {
                if (less(*next_lower, b->lower()))
                    result.intervals_.emplace_back(*next_lower, b->lower());
                if (less_equal(a.upper(), b->upper())) {
                    // don't ++b because this b can still cover the next a
                    // point to a.upper() so the check after the loop won't emit a tail
                    next_lower = std::addressof(a.upper());
                    break;
                }
                next_lower = std::addressof(b->upper());
                ++b;
            }
            if (less(*next_lower, a.upper()))
                result.intervals_.emplace_back(*next_lower, a.upper());
        }
        return result;
    }

    // replaces [first, last) with 0, 1, or 2 pieces (can grow size by at most 1)
    constexpr const_iterator replace_segments(const_iterator first, const_iterator last,
                                              std::span<interval_type> pieces) {
        const auto offset = first - begin();
        const auto removed = last - first;
        const bool grows = pieces.size() > static_cast<size_type>(removed);
        assert(!grows || pieces.size() - 1 == static_cast<size_type>(removed));
        const bool reallocates = grows && size() == intervals_.capacity();
        if (!nothrow_shift || (reallocates && !nothrow_relocate)) {
            // shifting in-place or relocating via a custom allocator's construct could throw,
            // so build a new vector by copying from intervals_ and swap only after it succeeds
            container_type result(get_allocator());
            const auto retained = size() - static_cast<size_type>(removed);
            if (retained > result.max_size() || pieces.size() > result.max_size() - retained)
                throw std::length_error("too many intervals in flat_interval_set");
            size_type new_capacity = intervals_.capacity();  // keep reserved capacity
            if (reallocates) {
                // double capacity safely without overflowing max_size()
                const size_type room = result.max_size() - size();
                const size_type grown = size() + std::min(size(), room);
                new_capacity = std::max<size_type>(retained + pieces.size(), grown);
            }
            result.reserve(new_capacity);
            for (auto it = begin(); it != first; ++it) result.push_back(*it);
            for (auto& piece : pieces) result.push_back(std::move(piece));  // caller-owned local
            for (auto it = last; it != end(); ++it) result.push_back(*it);
            intervals_.swap(result);
            return begin() + offset;
        }

        if (grows) {
            const auto insertion = last - begin();
            // push_back gives strong exception safety; everything after it is noexcept
            intervals_.push_back(std::move(pieces.back()));
            auto target = intervals_.begin() + insertion;
            auto appended = std::prev(intervals_.end());
            if (target != appended) {
                interval_type extra(std::move(*appended));
                std::move_backward(target, appended, intervals_.end());
                *target = std::move(extra);
            }
            pieces = pieces.first(pieces.size() - 1);
        }
        auto current = intervals_.begin() + offset;
        for (auto& piece : pieces) *current++ = std::move(piece);
        const auto tail = intervals_.begin() + offset + removed;
        if (current != tail) {
            const auto new_end = std::move(tail, intervals_.end(), current);
            intervals_.erase(new_end, intervals_.end());
        }
        return begin() + offset;
    }

    template <typename Segment>
    constexpr const_iterator insert_one(Segment&& value) {
        if (value.empty()) return end();

        // lower_bound on upper() touching on the left(it->upper() == value.lower())
        const auto first =
            std::ranges::lower_bound(begin(), end(), value.lower(), less, &interval_type::upper);
        if (first != end() && less_equal(first->lower(), value.lower()) &&
            less_equal(value.upper(), first->upper())) {
            return first;  // already covered, don't touch buffer
        }

        // upper_bound on lower() touching on the right(it->lower() == value.upper())
        const auto last =
            std::ranges::upper_bound(first, end(), value.upper(), less, &interval_type::lower);
        if (first == last) {
            // appending into spare capacity never reallocates or shifts existing elements
            if (first == end() && size() < capacity()) {
                intervals_.push_back(std::forward<Segment>(value));
                return std::prev(end());
            }
            interval_type piece(std::forward<Segment>(value));
            return replace_segments(first, last, {std::addressof(piece), 1});
        }

        interval_type merged{std::min(value.lower(), first->lower(), less),
                             std::max(value.upper(), std::prev(last)->upper(), less)};
        return replace_segments(first, last, {std::addressof(merged), 1});
    }

public:
    constexpr flat_interval_set() noexcept(std::is_nothrow_default_constructible_v<allocator_type>)
        requires std::default_initializable<allocator_type>
    = default;

    constexpr explicit flat_interval_set(const allocator_type& alloc) noexcept
        : intervals_(alloc) {}

    constexpr explicit flat_interval_set(container_type intervals)
        : intervals_(std::move(intervals)) {
        normalize(intervals_);
    }

    constexpr flat_interval_set(const container_type& intervals, const allocator_type& alloc)
        : flat_interval_set(container_type(intervals, alloc)) {}

    constexpr flat_interval_set(container_type&& intervals, const allocator_type& alloc)
        : flat_interval_set(container_type(std::move(intervals), alloc)) {}

    template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
        requires std::convertible_to<std::iter_reference_t<InputIt>, interval_type>
    constexpr flat_interval_set(InputIt first, Sentinel last,
                                const allocator_type& alloc = allocator_type())
        : intervals_(alloc) {
        insert(std::move(first), std::move(last));
    }

// make compilable in c++20 without #if defined compilable only in c++23
#if defined(__cpp_lib_ranges_to_container) || defined(__cpp_lib_containers_ranges)
    template <std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_reference_t<R>, interval_type>
    constexpr flat_interval_set(std::from_range_t, R&& intervals,
                                const allocator_type& alloc = allocator_type())
        : intervals_(alloc) {
        insert_range(std::forward<R>(intervals));
    }
#endif

    constexpr flat_interval_set(std::initializer_list<interval_type> init,
                                const allocator_type& alloc = allocator_type())
        : flat_interval_set(init.begin(), init.end(), alloc) {}

    constexpr flat_interval_set(const flat_interval_set&) = default;

    constexpr flat_interval_set(const flat_interval_set& other, const allocator_type& alloc)
        : intervals_(other.intervals_, alloc) {}

    constexpr flat_interval_set(flat_interval_set&& other) noexcept
        : intervals_(std::move(other.intervals_)) {
        other.clear();
    }

    // if allocators differ, copy instead of moving so an exception can't leave empty intervals in
    // other
    constexpr flat_interval_set(flat_interval_set&& other, const allocator_type& alloc) noexcept(
        alloc_traits::is_always_equal::value &&
        std::is_nothrow_constructible_v<container_type, container_type&&, const allocator_type&>)
        : intervals_(alloc == other.get_allocator()
                         ? container_type(std::move(other.intervals_), alloc)
                         : container_type(other.intervals_, alloc)) {
        other.clear();
    }

    constexpr flat_interval_set& operator=(const flat_interval_set& other) {
        if (this == std::addressof(other)) return *this;
        auto alloc = get_allocator();
        if constexpr (alloc_traits::propagate_on_container_copy_assignment::value) {
            const auto source_alloc = other.get_allocator();
            alloc = source_alloc;
        }
        container_type copy(other.intervals_, alloc);
        if constexpr (alloc_traits::propagate_on_container_copy_assignment::value &&
                      !alloc_traits::propagate_on_container_swap::value) {
            // swap can't propagate the allocator (and is UB if allocators differ),
            // so destroy and placement-move-construct intervals_ in place (always noexcept)
            auto* storage = std::addressof(intervals_);
            std::destroy_at(storage);
            std::construct_at(storage, std::move(copy));
        } else
            intervals_.swap(copy);
        return *this;
    }

    constexpr flat_interval_set& operator=(flat_interval_set&& other) noexcept(
        nothrow_move_assignment) {
        if (this == std::addressof(other)) return *this;
        if constexpr (nothrow_move_assignment) {
            intervals_ = std::move(other.intervals_);
            other.clear();
        } else {
            flat_interval_set moved(std::move(other), get_allocator());
            intervals_.swap(moved.intervals_);
        }
        return *this;
    }

    [[nodiscard]] constexpr allocator_type get_allocator() const noexcept {
        return intervals_.get_allocator();
    }

    [[nodiscard]] constexpr const_iterator begin() const noexcept {
        return intervals_.cbegin();
    }
    [[nodiscard]] constexpr const_iterator end() const noexcept {
        return intervals_.cend();
    }
    [[nodiscard]] constexpr const_iterator cbegin() const noexcept {
        return begin();
    }
    [[nodiscard]] constexpr const_iterator cend() const noexcept {
        return end();
    }

    [[nodiscard]] constexpr const_reverse_iterator rbegin() const noexcept {
        return intervals_.crbegin();
    }
    [[nodiscard]] constexpr const_reverse_iterator rend() const noexcept {
        return intervals_.crend();
    }
    [[nodiscard]] constexpr const_reverse_iterator crbegin() const noexcept {
        return rbegin();
    }
    [[nodiscard]] constexpr const_reverse_iterator crend() const noexcept {
        return rend();
    }

    [[nodiscard]] constexpr bool empty() const noexcept {
        return intervals_.empty();
    }
    [[nodiscard]] constexpr size_type size() const noexcept {
        return intervals_.size();
    }
    [[nodiscard]] constexpr size_type max_size() const noexcept {
        return intervals_.max_size();
    }
    [[nodiscard]] constexpr size_type capacity() const noexcept {
        return intervals_.capacity();
    }

    constexpr void reserve(size_type count) {
        if (count <= capacity()) return;
        if constexpr (nothrow_relocate)
            intervals_.reserve(count);
        else {
            // copy instead of relocating directly so a throwing allocator::construct leaves
            // intervals_ intact
            container_type result(get_allocator());
            result.reserve(count);
            for (const auto& segment : intervals_) result.push_back(segment);
            intervals_.swap(result);
        }
    }

    constexpr void shrink_to_fit() {
        if (size() == capacity()) return;
        if constexpr (nothrow_relocate)
            intervals_.shrink_to_fit();
        else {
            container_type compact(intervals_, get_allocator());
            if (compact.capacity() < capacity()) intervals_.swap(compact);
        }
    }

    // smallest interval covering the whole set(including gaps)
    [[nodiscard]] constexpr interval_type hull() const
        requires std::default_initializable<T>
    {
        if (empty()) return interval_type{};
        return interval_type{intervals_.front().lower(), intervals_.back().upper()};
    }

    [[nodiscard]] constexpr const container_type& base() const& noexcept {
        return intervals_;
    }
    const container_type& base() const&& = delete;  // prevents dangling reference on temporaries

    // moves the underlying vector out and guarantees *this ends up empty
    [[nodiscard]] constexpr container_type extract() && noexcept {
        container_type result(get_allocator());
        result.swap(intervals_);
        return result;
    }

    constexpr void replace(const container_type& intervals) {
        flat_interval_set result(intervals, get_allocator());
        swap(result);
    }

    constexpr void replace(container_type&& intervals) {
        flat_interval_set result(std::move(intervals), get_allocator());
        swap(result);
    }

    // first interval with upper() > point (either contains point or comes right after a gap)
    [[nodiscard]] constexpr const_iterator find_at_or_after(const T& point) const {
        if constexpr (std::floating_point<T>) {
            if (point != point) return end();  // don't pass NaN to binary search
        }
        return std::ranges::upper_bound(intervals_, point, less, &interval_type::upper);
    }

    [[nodiscard]] constexpr const_iterator find(const T& point) const {
        const auto it = find_at_or_after(point);
        if (it != end() && less_equal(it->lower(), point)) return it;
        return end();
    }

    [[nodiscard]] constexpr bool contains(const T& point) const {
        return find(point) != end();
    }

    [[nodiscard]] constexpr bool includes(const interval_type& value) const {
        if (value.empty()) return true;
        const auto it = find(value.lower());
        return it != end() && less_equal(value.upper(), it->upper());
    }

    [[nodiscard]] constexpr bool includes(const flat_interval_set& other) const {
        auto a = begin();
        for (const auto& b : other) {
            while (a != end() && less_equal(a->upper(), b.lower())) ++a;
            if (a == end() || less(b.lower(), a->lower()) || less(a->upper(), b.upper()))
                return false;
        }
        return true;
    }

    [[nodiscard]] constexpr bool overlaps(const interval_type& value) const {
        if (value.empty()) return false;
        const auto it = find_at_or_after(value.lower());
        return it != end() && less(it->lower(), value.upper());
    }

    [[nodiscard]] constexpr bool overlaps(const flat_interval_set& other) const {
        auto a = begin();
        auto b = other.begin();
        while (a != end() && b != other.end()) {
            if (less_equal(a->upper(), b->lower()))
                ++a;
            else if (less_equal(b->upper(), a->lower()))
                ++b;
            else
                return true;
        }
        return false;
    }

    // stored intervals that strictly overlap value(touching doesn't count)
    [[nodiscard]] constexpr std::pair<const_iterator, const_iterator> overlap_range(
        const interval_type& value) const {
        if (value.empty()) return {end(), end()};
        const auto first = find_at_or_after(value.lower());  // upper_bound skips left-touching
        const auto last = std::ranges::lower_bound(  // lower_bound stops before right-touching
            first, end(), value.upper(), less, &interval_type::lower);
        return {first, last};
    }

    constexpr const_iterator insert(const interval_type& value) {
        return insert_one(value);
    }

    constexpr const_iterator insert(interval_type&& value) {
        return insert_one(std::move(value));
    }

    // sort only the incoming batch and merge it into intervals_
    template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
        requires std::convertible_to<std::iter_reference_t<InputIt>, interval_type>
    constexpr void insert(InputIt first, Sentinel last) {
        // move from rvalue/move iterators, copy from lvalue iterators;
        // passing *first directly into append keeps any temporary proxy alive through the call
        using input_reference = std::iter_reference_t<InputIt>;
        using segment_reference =
            std::conditional_t<std::is_convertible_v<input_reference, interval_type&&>,
                               interval_type&&, const interval_type&>;
        container_type incoming(get_allocator());
        const auto append = [&incoming](segment_reference value) {
            if (!value.empty()) incoming.push_back(std::forward<segment_reference>(value));
        };
        for (; first != last; ++first) append(*first);
        if (incoming.empty()) return;

        sort_and_coalesce(incoming);
        if (empty())
            intervals_.swap(incoming);
        else {
            auto result = union_of(intervals_, incoming, get_allocator());
            swap(result);
        }
    }

    constexpr void insert(std::initializer_list<interval_type> init) {
        insert(init.begin(), init.end());
    }

    template <std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_reference_t<R>, interval_type>
    constexpr void insert_range(R&& intervals) {
        if constexpr (std::same_as<std::remove_cvref_t<R>, flat_interval_set>) {
            // another set is already sorted and coalesced
            if (this == std::addressof(intervals) || intervals.empty()) return;
            if constexpr (std::same_as<R, flat_interval_set>) {
                // non-const rvalue set: steal its buffer in O(1) when empty and allocators match
                if (empty() && get_allocator() == intervals.get_allocator()) {
                    // keep our allocator instance since equal allocators can hold different state
                    flat_interval_set transferred(std::move(intervals), get_allocator());
                    swap(transferred);
                    return;
                }
            }
            auto result = set_union(intervals);
            swap(result);
        } else
            insert(std::ranges::begin(intervals), std::ranges::end(intervals));
    }

    // removes coverage of value, trimming or splitting stored intervals if needed
    constexpr void erase(const interval_type& value) {
        const auto [first, last] = overlap_range(value);
        if (first == last) return;

        const T& first_lower = first->lower();
        const T& last_upper = std::prev(last)->upper();
        const bool keep_left = less(first_lower, value.lower());
        const bool keep_right = less(value.upper(), last_upper);
        if (keep_left && keep_right) {
            std::array pieces{interval_type{first_lower, value.lower()},
                              interval_type{value.upper(), last_upper}};
            replace_segments(first, last, pieces);
        } else if (keep_left || keep_right) {
            interval_type piece{keep_left ? first_lower : value.upper(),
                                keep_left ? value.lower() : last_upper};
            replace_segments(first, last, {std::addressof(piece), 1});
        } else
            erase(first, last);
    }

    constexpr void erase(const flat_interval_set& other) {
        if (this == std::addressof(other)) {
            clear();
            return;
        }
        if (empty() || other.empty()) return;
        auto result = set_difference(other);
        if (result.empty())
            clear();  // keep capacity when result is empty
        else
            swap(result);
    }

    constexpr const_iterator erase(const_iterator pos) {
        assert(pos != end() && "cannot erase end() iterator");
        return erase(pos, std::next(pos));
    }

    constexpr const_iterator erase(const_iterator first, const_iterator last) {
        assert(first <= last && "reversed erase range");
        if (first == last) return first;
        if (first == begin() && last == end()) {
            // avoids allocating a temporary vector on the !nothrow_shift path
            clear();
            return end();
        }
        return replace_segments(first, last, {});
    }

    constexpr void clear() noexcept {
        intervals_.clear();
    }

    // same precondition as vector::swap: allocators must match unless swap propagates them
    constexpr void swap(flat_interval_set& other) noexcept {
        if constexpr (!alloc_traits::propagate_on_container_swap::value &&
                      !alloc_traits::is_always_equal::value)
            assert(get_allocator() == other.get_allocator());
        intervals_.swap(other.intervals_);
    }
    friend constexpr void swap(flat_interval_set& a, flat_interval_set& b) noexcept {
        a.swap(b);
    }

    constexpr void intersect_with(const flat_interval_set& other) {
        if (empty() || this == std::addressof(other)) return;
        if (other.empty()) {
            clear();
            return;
        }
        auto result = set_intersection(other);
        if (result.empty())
            clear();
        else
            swap(result);
    }

    constexpr void intersect_with(const interval_type& bounds) {
        if (empty()) return;
        if (bounds.empty()) {
            clear();
            return;
        }
        // since intervals are sorted, checking front and back is enough
        if (less_equal(bounds.lower(), intervals_.front().lower()) &&
            less_equal(intervals_.back().upper(), bounds.upper()))
            return;

        auto result = set_intersection(bounds);
        if (result.empty())
            clear();
        else
            swap(result);
    }

    [[nodiscard]] constexpr flat_interval_set set_union(const flat_interval_set& other) const {
        return set_union(other, get_allocator());
    }

    [[nodiscard]] constexpr flat_interval_set set_union(const flat_interval_set& other,
                                                        const allocator_type& alloc) const {
        if (this == std::addressof(other) || other.empty()) return flat_interval_set(*this, alloc);
        if (empty()) return flat_interval_set(other, alloc);
        return union_of(intervals_, other.intervals_, alloc);
    }

    [[nodiscard]] constexpr flat_interval_set set_intersection(
        const flat_interval_set& other) const {
        return set_intersection(other, get_allocator());
    }

    [[nodiscard]] constexpr flat_interval_set set_intersection(const flat_interval_set& other,
                                                               const allocator_type& alloc) const {
        if (this == std::addressof(other)) return flat_interval_set(*this, alloc);
        flat_interval_set result(alloc);
        auto a = begin();
        auto b = other.begin();
        while (a != end() && b != other.end()) {
            const T& lo = std::max(a->lower(), b->lower(), less);
            const bool a_ends_first = less(a->upper(), b->upper());
            const T& hi = a_ends_first ? a->upper() : b->upper();
            if (less(lo, hi)) result.intervals_.emplace_back(lo, hi);
            if (a_ends_first)
                ++a;
            else
                ++b;
        }
        return result;
    }

    // O(log N + K) where K is the number of stored intervals overlapping bounds
    [[nodiscard]] constexpr flat_interval_set set_intersection(const interval_type& bounds) const {
        return set_intersection(bounds, get_allocator());
    }

    [[nodiscard]] constexpr flat_interval_set set_intersection(const interval_type& bounds,
                                                               const allocator_type& alloc) const {
        flat_interval_set result(alloc);
        const auto [first, last] = overlap_range(bounds);
        result.intervals_.reserve(static_cast<size_type>(last - first));
        for (auto it = first; it != last; ++it) {
            result.intervals_.emplace_back(std::max(it->lower(), bounds.lower(), less),
                                           std::min(it->upper(), bounds.upper(), less));
        }
        return result;
    }

    [[nodiscard]] constexpr flat_interval_set set_difference(const flat_interval_set& other) const {
        return set_difference(other, get_allocator());
    }

    [[nodiscard]] constexpr flat_interval_set set_difference(const flat_interval_set& other,
                                                             const allocator_type& alloc) const {
        if (empty() || this == std::addressof(other)) return flat_interval_set(alloc);
        if (other.empty()) return flat_interval_set(*this, alloc);
        return difference_of(intervals_, other.intervals_, alloc);
    }

    // returns the uncovered gaps inside bounds in O(log N + K)
    [[nodiscard]] constexpr flat_interval_set gaps(const interval_type& bounds) const {
        return gaps(bounds, get_allocator());
    }

    [[nodiscard]] constexpr flat_interval_set gaps(const interval_type& bounds,
                                                   const allocator_type& alloc) const {
        if (bounds.empty()) return flat_interval_set(alloc);
        const auto first = find_at_or_after(bounds.lower());
        return difference_of({std::addressof(bounds), 1}, {first, end()}, alloc);
    }

    friend constexpr bool operator==(const flat_interval_set&, const flat_interval_set&) = default;
    friend constexpr auto operator<=>(const flat_interval_set&, const flat_interval_set&) = default;
};

// requires makes sure iterators over unrelated types that also have
// :;value_type(like std::string) don't match
template <std::input_iterator I, std::sentinel_for<I> S,
          typename T = typename std::iter_value_t<I>::value_type,
          typename A = std::allocator<interval<T>>>
    requires std::same_as<std::iter_value_t<I>, interval<T>>
flat_interval_set(I, S, const A& = A()) -> flat_interval_set<T, A>;

#if defined(__cpp_lib_ranges_to_container) || defined(__cpp_lib_containers_ranges)
template <std::ranges::input_range R,
          typename T = typename std::ranges::range_value_t<R>::value_type,
          typename A = std::allocator<interval<T>>>
    requires std::same_as<std::ranges::range_value_t<R>, interval<T>>
flat_interval_set(std::from_range_t, R&&, const A& = A()) -> flat_interval_set<T, A>;
#endif
