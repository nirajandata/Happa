#pragma once

#include "Happa/Error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <type_traits>
#include <utility>
#include <vector>

namespace happa {

template <std::floating_point T>
struct QuadratureOptions {
    T absolute_tolerance{static_cast<T>(1e-10)};
    T relative_tolerance{static_cast<T>(1e-10)};
    std::size_t maximum_intervals{1024};
};

template <std::floating_point T>
struct QuadratureResult {
    T value{};
    T error_estimate{};
    std::size_t evaluations{};
    std::size_t intervals{};
    bool converged{false};
};

namespace quadrature_detail {

template <std::floating_point T>
struct IntervalResult {
    T lower{};
    T upper{};
    T value{};
    T error{};
};

template <std::floating_point T>
struct LargerError {
    bool operator()(
        const IntervalResult<T>& lhs,
        const IntervalResult<T>& rhs) const noexcept {
        return lhs.error < rhs.error;
    }
};

template <std::floating_point T, class Function>
IntervalResult<T> evaluate_interval(
    Function& function,
    T lower,
    T upper,
    std::size_t& evaluations) {
    constexpr std::array<T, 8> nodes{
        static_cast<T>(0.991455371120812639206854697526329),
        static_cast<T>(0.949107912342758524526189684047851),
        static_cast<T>(0.864864423359769072789712788640926),
        static_cast<T>(0.741531185599394439863864773280788),
        static_cast<T>(0.586087235467691130294144838258730),
        static_cast<T>(0.405845151377397166906606412076961),
        static_cast<T>(0.207784955007898467600689403773245),
        T{0}
    };
    constexpr std::array<T, 8> kronrod_weights{
        static_cast<T>(0.022935322010529224963732008058970),
        static_cast<T>(0.063092092629978553290700663189204),
        static_cast<T>(0.104790010322250183839876322541518),
        static_cast<T>(0.140653259715525918745189590510238),
        static_cast<T>(0.169004726639267902826583426598550),
        static_cast<T>(0.190350578064785409913256402421014),
        static_cast<T>(0.204432940075298892414161999234649),
        static_cast<T>(0.209482141084727828012999174891714)
    };
    constexpr std::array<T, 4> gauss_weights{
        static_cast<T>(0.129484966168869693270611432679082),
        static_cast<T>(0.279705391489276667901467771423780),
        static_cast<T>(0.381830050505118944950369775488975),
        static_cast<T>(0.417959183673469387755102040816327)
    };

    const auto midpoint = std::midpoint(lower, upper);
    const auto half_width = (upper - lower) / T{2};
    const auto center_value = static_cast<T>(std::invoke(function, midpoint));
    ++evaluations;
    if (!std::isfinite(center_value))
        throw NonFiniteError("Quadrature integrand returned a non-finite value.");

    auto kronrod_sum = kronrod_weights[7] * center_value;
    auto gauss_sum = gauss_weights[3] * center_value;
    auto absolute_sum = kronrod_weights[7] * std::abs(center_value);
    std::array<T, 7> left_values{};
    std::array<T, 7> right_values{};
    for (std::size_t i = 0; i < 7; ++i) {
        const auto displacement = half_width * nodes[i];
        left_values[i] = static_cast<T>(
            std::invoke(function, midpoint - displacement));
        right_values[i] = static_cast<T>(
            std::invoke(function, midpoint + displacement));
        evaluations += 2;
        if (!std::isfinite(left_values[i]) || !std::isfinite(right_values[i]))
            throw NonFiniteError("Quadrature integrand returned a non-finite value.");
        const auto pair_sum = left_values[i] + right_values[i];
        kronrod_sum += kronrod_weights[i] * pair_sum;
        absolute_sum += kronrod_weights[i]
            * (std::abs(left_values[i]) + std::abs(right_values[i]));
        if (i == 1)
            gauss_sum += gauss_weights[0] * pair_sum;
        else if (i == 3)
            gauss_sum += gauss_weights[1] * pair_sum;
        else if (i == 5)
            gauss_sum += gauss_weights[2] * pair_sum;
    }

    const auto mean_value = kronrod_sum / T{2};
    auto ascendant_sum = kronrod_weights[7] * std::abs(center_value - mean_value);
    for (std::size_t i = 0; i < 7; ++i) {
        ascendant_sum += kronrod_weights[i]
            * (std::abs(left_values[i] - mean_value)
               + std::abs(right_values[i] - mean_value));
    }

    const auto absolute_half_width = std::abs(half_width);
    const auto value = kronrod_sum * half_width;
    const auto absolute_integral = absolute_sum * absolute_half_width;
    const auto ascendant_integral = ascendant_sum * absolute_half_width;
    auto error = std::abs((kronrod_sum - gauss_sum) * half_width);
    if (ascendant_integral != T{0} && error != T{0}) {
        const auto scale = std::pow(
            std::min(T{1}, T{200} * error / ascendant_integral),
            static_cast<T>(1.5));
        error = ascendant_integral * scale;
    }
    error = std::max(
        error,
        T{50} * std::numeric_limits<T>::epsilon() * absolute_integral);
    if (!std::isfinite(value) || !std::isfinite(error))
        throw NumericalBreakdownError("Quadrature produced a non-finite estimate.");
    return {lower, upper, value, error};
}

}

template <class Function, std::floating_point T>
    requires std::invocable<Function&, T>
          && std::convertible_to<std::invoke_result_t<Function&, T>, T>
QuadratureResult<T> integrate_gauss_kronrod(
    Function&& function,
    T lower,
    T upper,
    QuadratureOptions<T> options = {}) {
    if (!std::isfinite(lower) || !std::isfinite(upper))
        throw NonFiniteError("Quadrature bounds must be finite.");
    if (!std::isfinite(options.absolute_tolerance)
        || !std::isfinite(options.relative_tolerance)
        || options.absolute_tolerance < T{0}
        || options.relative_tolerance < T{0}
        || (options.absolute_tolerance == T{0}
            && options.relative_tolerance == T{0}))
        throw HappaError("Quadrature tolerances must be finite, nonnegative, and not both zero.");
    if (options.maximum_intervals == 0)
        throw HappaError("Quadrature maximum interval count must be positive.");
    if (!std::isfinite(upper - lower))
        throw NonFiniteError("Quadrature interval width is not finite.");

    QuadratureResult<T> result;
    if (lower == upper) {
        result.converged = true;
        return result;
    }
    auto orientation = T{1};
    if (upper < lower) {
        std::swap(lower, upper);
        orientation = T{-1};
    }

    auto& callable = function;
    using Interval = quadrature_detail::IntervalResult<T>;
    std::priority_queue<
        Interval, std::vector<Interval>, quadrature_detail::LargerError<T>> intervals;
    auto initial = quadrature_detail::evaluate_interval(
        callable, lower, upper, result.evaluations);
    result.value = initial.value;
    result.error_estimate = initial.error;
    result.intervals = 1;
    intervals.push(initial);

    const auto target = [&] {
        return options.absolute_tolerance
            + options.relative_tolerance * std::abs(result.value);
    };
    while (result.error_estimate > target()
           && result.intervals < options.maximum_intervals) {
        const auto worst = intervals.top();
        intervals.pop();
        const auto midpoint = std::midpoint(worst.lower, worst.upper);
        if (midpoint == worst.lower || midpoint == worst.upper)
            break;
        const auto left = quadrature_detail::evaluate_interval(
            callable, worst.lower, midpoint, result.evaluations);
        const auto right = quadrature_detail::evaluate_interval(
            callable, midpoint, worst.upper, result.evaluations);
        result.value += left.value + right.value - worst.value;
        result.error_estimate = std::max(
            T{0}, result.error_estimate - worst.error + left.error + right.error);
        if (!std::isfinite(result.value)
            || !std::isfinite(result.error_estimate))
            throw NumericalBreakdownError("Adaptive quadrature accumulation is not finite.");
        intervals.push(left);
        intervals.push(right);
        ++result.intervals;
    }
    result.value *= orientation;
    result.converged = result.error_estimate
        <= options.absolute_tolerance
            + options.relative_tolerance * std::abs(result.value);
    return result;
}

}
