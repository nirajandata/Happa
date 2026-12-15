#pragma once

#include "Happa/Error.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace happa {

enum class ExtrapolationPolicy {
    Throw,
    Clamp,
    Linear
};

namespace interpolation_detail {

template <std::floating_point T>
void validate_data(
    const std::vector<T>& x,
    const std::vector<T>& y) {
    if (x.size() != y.size())
        throw DimensionMismatchError("Interpolation coordinate and value counts must match.");
    if (x.size() < 2)
        throw DimensionMismatchError("Interpolation requires at least two samples.");
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]))
            throw NonFiniteError("Interpolation samples must be finite.");
        if (i != 0 && !(x[i] > x[i - 1]))
            throw HappaError("Interpolation coordinates must be strictly increasing.");
        if (i != 0 && !std::isfinite(x[i] - x[i - 1]))
            throw NonFiniteError("Interpolation interval width is not finite.");
    }
}

template <std::floating_point T>
std::size_t interval(const std::vector<T>& x, T value) {
    const auto upper = std::upper_bound(x.begin(), x.end(), value);
    if (upper == x.begin())
        return 0;
    if (upper == x.end())
        return x.size() - 2;
    return static_cast<std::size_t>(upper - x.begin() - 1);
}

template <std::floating_point T>
T checked_query(T value) {
    if (!std::isfinite(value))
        throw NonFiniteError("Interpolation query must be finite.");
    return value;
}

template <std::floating_point T>
T checked_result(T value) {
    if (!std::isfinite(value))
        throw NumericalBreakdownError("Interpolation produced a non-finite result.");
    return value;
}

}

template <std::floating_point T>
class CubicSpline {
public:
    explicit CubicSpline(
        std::vector<T> x,
        std::vector<T> y,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::Throw)
        : x_(std::move(x)), y_(std::move(y)), extrapolation_(extrapolation) {
        interpolation_detail::validate_data(x_, y_);
        second_derivatives_.assign(x_.size(), T{0});
        if (x_.size() == 2)
            return;

        const auto interior_count = x_.size() - 2;
        std::vector<T> diagonal(interior_count);
        std::vector<T> upper(interior_count);
        std::vector<T> rhs(interior_count);
        for (std::size_t row = 0; row < interior_count; ++row) {
            const auto i = row + 1;
            const auto previous_width = x_[i] - x_[i - 1];
            const auto next_width = x_[i + 1] - x_[i];
            const auto previous_slope = (y_[i] - y_[i - 1]) / previous_width;
            const auto next_slope = (y_[i + 1] - y_[i]) / next_width;
            diagonal[row] = T{2} * (previous_width + next_width);
            rhs[row] = T{6} * (next_slope - previous_slope);
            if (row + 1 < interior_count)
                upper[row] = next_width;
            if (row != 0)
                diagonal[row] -= previous_width * upper[row - 1] / diagonal[row - 1];
            if (row != 0)
                rhs[row] -= previous_width * rhs[row - 1] / diagonal[row - 1];
            if (!std::isfinite(diagonal[row]) || diagonal[row] <= T{0}
                || !std::isfinite(rhs[row]))
                throw NumericalBreakdownError("Cubic spline system is numerically unstable.");
        }

        second_derivatives_[x_.size() - 2] =
            rhs.back() / diagonal.back();
        for (std::size_t row = interior_count - 1; row-- > 0;) {
            second_derivatives_[row + 1] =
                (rhs[row] - upper[row] * second_derivatives_[row + 2])
                / diagonal[row];
        }
        for (const auto value : second_derivatives_) {
            if (!std::isfinite(value))
                throw NumericalBreakdownError("Cubic spline coefficients are not finite.");
        }
    }

    [[nodiscard]] T operator()(T value) const {
        value = interpolation_detail::checked_query(value);
        if (value < x_.front() || value > x_.back()) {
            if (extrapolation_ == ExtrapolationPolicy::Throw)
                throw HappaError("Interpolation query is outside the sample range.");
            if (extrapolation_ == ExtrapolationPolicy::Clamp)
                return value < x_.front() ? y_.front() : y_.back();
            const auto endpoint = value < x_.front() ? x_.front() : x_.back();
            const auto endpoint_value = value < x_.front() ? y_.front() : y_.back();
            return interpolation_detail::checked_result(
                endpoint_value + derivative(endpoint) * (value - endpoint));
        }

        const auto i = interpolation_detail::interval(x_, value);
        const auto width = x_[i + 1] - x_[i];
        const auto a = (x_[i + 1] - value) / width;
        const auto b = (value - x_[i]) / width;
        return interpolation_detail::checked_result(a * y_[i] + b * y_[i + 1]
            + ((a * a * a - a) * second_derivatives_[i]
               + (b * b * b - b) * second_derivatives_[i + 1])
                  * width * width / T{6});
    }

    [[nodiscard]] T derivative(T value) const {
        value = interpolation_detail::checked_query(value);
        if (value < x_.front() || value > x_.back()) {
            if (extrapolation_ == ExtrapolationPolicy::Throw)
                throw HappaError("Interpolation query is outside the sample range.");
            if (extrapolation_ == ExtrapolationPolicy::Clamp)
                return T{0};
            value = std::clamp(value, x_.front(), x_.back());
        }
        const auto i = interpolation_detail::interval(x_, value);
        const auto width = x_[i + 1] - x_[i];
        const auto a = (x_[i + 1] - value) / width;
        const auto b = (value - x_[i]) / width;
        return interpolation_detail::checked_result((y_[i + 1] - y_[i]) / width
            + width * ((T{1} - T{3} * a * a) * second_derivatives_[i]
                       + (T{3} * b * b - T{1})
                             * second_derivatives_[i + 1]) / T{6});
    }

    [[nodiscard]] const std::vector<T>& knots() const noexcept {
        return x_;
    }

private:
    std::vector<T> x_;
    std::vector<T> y_;
    std::vector<T> second_derivatives_;
    ExtrapolationPolicy extrapolation_;
};

template <std::floating_point T>
class PchipInterpolator {
public:
    explicit PchipInterpolator(
        std::vector<T> x,
        std::vector<T> y,
        ExtrapolationPolicy extrapolation = ExtrapolationPolicy::Throw)
        : x_(std::move(x)), y_(std::move(y)), extrapolation_(extrapolation) {
        interpolation_detail::validate_data(x_, y_);
        const auto count = x_.size();
        slopes_.resize(count);
        std::vector<T> widths(count - 1);
        std::vector<T> secants(count - 1);
        for (std::size_t i = 0; i + 1 < count; ++i) {
            widths[i] = x_[i + 1] - x_[i];
            secants[i] = (y_[i + 1] - y_[i]) / widths[i];
            if (!std::isfinite(secants[i]))
                throw NumericalBreakdownError("PCHIP secant slope is not finite.");
        }

        if (count == 2) {
            slopes_[0] = slopes_[1] = secants[0];
            return;
        }
        slopes_.front() = endpoint_slope(widths[0], widths[1], secants[0], secants[1]);
        slopes_.back() = endpoint_slope(
            widths[count - 2], widths[count - 3],
            secants[count - 2], secants[count - 3]);
        for (std::size_t i = 1; i + 1 < count; ++i) {
            const auto previous = secants[i - 1];
            const auto next = secants[i];
            if (previous == T{0} || next == T{0}
                || std::signbit(previous) != std::signbit(next)) {
                slopes_[i] = T{0};
                continue;
            }
            const auto weight_previous = T{2} * widths[i] + widths[i - 1];
            const auto weight_next = widths[i] + T{2} * widths[i - 1];
            slopes_[i] = (weight_previous + weight_next)
                / (weight_previous / previous + weight_next / next);
        }
        for (const auto slope : slopes_) {
            if (!std::isfinite(slope))
                throw NumericalBreakdownError("PCHIP coefficients are not finite.");
        }
    }

    [[nodiscard]] T operator()(T value) const {
        value = interpolation_detail::checked_query(value);
        if (value < x_.front() || value > x_.back()) {
            if (extrapolation_ == ExtrapolationPolicy::Throw)
                throw HappaError("Interpolation query is outside the sample range.");
            if (extrapolation_ == ExtrapolationPolicy::Clamp)
                return value < x_.front() ? y_.front() : y_.back();
            const auto endpoint = value < x_.front() ? x_.front() : x_.back();
            const auto endpoint_value = value < x_.front() ? y_.front() : y_.back();
            return interpolation_detail::checked_result(
                endpoint_value + derivative(endpoint) * (value - endpoint));
        }

        const auto i = interpolation_detail::interval(x_, value);
        const auto width = x_[i + 1] - x_[i];
        const auto t = (value - x_[i]) / width;
        const auto t2 = t * t;
        const auto t3 = t2 * t;
        return interpolation_detail::checked_result(
            (T{2} * t3 - T{3} * t2 + T{1}) * y_[i]
            + (t3 - T{2} * t2 + t) * width * slopes_[i]
            + (-T{2} * t3 + T{3} * t2) * y_[i + 1]
            + (t3 - t2) * width * slopes_[i + 1]);
    }

    [[nodiscard]] T derivative(T value) const {
        value = interpolation_detail::checked_query(value);
        if (value < x_.front() || value > x_.back()) {
            if (extrapolation_ == ExtrapolationPolicy::Throw)
                throw HappaError("Interpolation query is outside the sample range.");
            if (extrapolation_ == ExtrapolationPolicy::Clamp)
                return T{0};
            value = std::clamp(value, x_.front(), x_.back());
        }
        const auto i = interpolation_detail::interval(x_, value);
        const auto width = x_[i + 1] - x_[i];
        const auto t = (value - x_[i]) / width;
        const auto t2 = t * t;
        return interpolation_detail::checked_result(
            (T{6} * t2 - T{6} * t) * y_[i] / width
            + (T{3} * t2 - T{4} * t + T{1}) * slopes_[i]
            + (-T{6} * t2 + T{6} * t) * y_[i + 1] / width
            + (T{3} * t2 - T{2} * t) * slopes_[i + 1]);
    }

    [[nodiscard]] const std::vector<T>& knots() const noexcept {
        return x_;
    }

private:
    static T endpoint_slope(
        T first_width,
        T second_width,
        T first_secant,
        T second_secant) {
        auto slope = ((T{2} * first_width + second_width) * first_secant
                      - first_width * second_secant)
            / (first_width + second_width);
        if (slope == T{0}
            || std::signbit(slope) != std::signbit(first_secant))
            return T{0};
        if (std::signbit(first_secant) != std::signbit(second_secant)
            && std::abs(slope) > T{3} * std::abs(first_secant))
            slope = T{3} * first_secant;
        return slope;
    }

    std::vector<T> x_;
    std::vector<T> y_;
    std::vector<T> slopes_;
    ExtrapolationPolicy extrapolation_;
};

}
