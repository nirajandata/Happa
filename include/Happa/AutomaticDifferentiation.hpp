#pragma once

#include "Happa/Error.hpp"
#include "Happa/Matrix.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace happa {

template <std::floating_point T>
struct Dual {
    T value{};
    std::vector<T> derivatives;

    constexpr Dual() = default;
    constexpr Dual(T value_) : value(value_) {}

    static Dual variable(T value, std::size_t index, std::size_t dimension) {
        if (index >= dimension)
            throw DimensionMismatchError("Automatic-differentiation variable index is out of range.");
        Dual result(value);
        result.derivatives.assign(dimension, T{0});
        result.derivatives[index] = T{1};
        return result;
    }

    Dual& operator+=(const Dual& rhs) {
        *this = *this + rhs;
        return *this;
    }

    Dual& operator-=(const Dual& rhs) {
        *this = *this - rhs;
        return *this;
    }

    Dual& operator*=(const Dual& rhs) {
        *this = *this * rhs;
        return *this;
    }

    Dual& operator/=(const Dual& rhs) {
        *this = *this / rhs;
        return *this;
    }
};

namespace autodiff_detail {

template <std::floating_point T>
std::size_t derivative_dimension(const Dual<T>& lhs, const Dual<T>& rhs) {
    if (!lhs.derivatives.empty() && !rhs.derivatives.empty()
        && lhs.derivatives.size() != rhs.derivatives.size())
        throw DimensionMismatchError("Automatic-differentiation dimensions do not match.");
    return std::max(lhs.derivatives.size(), rhs.derivatives.size());
}

template <std::floating_point T, typename Operation>
Dual<T> combine(
    const Dual<T>& lhs,
    const Dual<T>& rhs,
    T value,
    Operation&& derivative) {
    const auto dimension = derivative_dimension(lhs, rhs);
    Dual<T> result(value);
    result.derivatives.resize(dimension);
    for (std::size_t i = 0; i < dimension; ++i) {
        const auto lhs_derivative = lhs.derivatives.empty() ? T{0} : lhs.derivatives[i];
        const auto rhs_derivative = rhs.derivatives.empty() ? T{0} : rhs.derivatives[i];
        result.derivatives[i] =
            std::invoke(derivative, lhs.value, rhs.value,
                        lhs_derivative, rhs_derivative);
    }
    return result;
}

template <std::floating_point T>
void validate_result(const Dual<T>& result) {
    if (!std::isfinite(result.value))
        throw NonFiniteError("Automatic differentiation produced a non-finite value.");
    for (const auto derivative : result.derivatives) {
        if (!std::isfinite(derivative))
            throw NumericalBreakdownError(
                "Automatic differentiation produced a non-finite derivative.");
    }
}

}

template <std::floating_point T>
Dual<T> operator+(const Dual<T>& lhs, const Dual<T>& rhs) {
    return autodiff_detail::combine(
        lhs, rhs, lhs.value + rhs.value,
        [](T, T, T lhs_derivative, T rhs_derivative) {
            return lhs_derivative + rhs_derivative;
        });
}

template <std::floating_point T>
Dual<T> operator-(const Dual<T>& lhs, const Dual<T>& rhs) {
    return autodiff_detail::combine(
        lhs, rhs, lhs.value - rhs.value,
        [](T, T, T lhs_derivative, T rhs_derivative) {
            return lhs_derivative - rhs_derivative;
        });
}

template <std::floating_point T>
Dual<T> operator*(const Dual<T>& lhs, const Dual<T>& rhs) {
    return autodiff_detail::combine(
        lhs, rhs, lhs.value * rhs.value,
        [](T lhs_value, T rhs_value, T lhs_derivative, T rhs_derivative) {
            return lhs_derivative * rhs_value + lhs_value * rhs_derivative;
        });
}

template <std::floating_point T>
Dual<T> operator/(const Dual<T>& lhs, const Dual<T>& rhs) {
    if (rhs.value == T{0})
        throw NumericalBreakdownError("Automatic-differentiation division by zero.");
    const auto denominator_value = rhs.value;
    const auto denominator = rhs.value * rhs.value;
    return autodiff_detail::combine(
        lhs, rhs, lhs.value / rhs.value,
        [denominator, denominator_value](T lhs_value, T,
                      T lhs_derivative, T rhs_derivative) {
            return (lhs_derivative * denominator_value
                    - lhs_value * rhs_derivative) / denominator;
        });
}

template <std::floating_point T>
Dual<T> operator-(const Dual<T>& value) {
    Dual<T> result(-value.value);
    result.derivatives.reserve(value.derivatives.size());
    for (const auto derivative : value.derivatives)
        result.derivatives.push_back(-derivative);
    return result;
}

template <std::floating_point T>
Dual<T> operator+(const Dual<T>& value) {
    return value;
}

template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator+(const Dual<T>& lhs, U rhs) {
    return lhs + Dual<T>(static_cast<T>(rhs));
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator+(U lhs, const Dual<T>& rhs) {
    return Dual<T>(static_cast<T>(lhs)) + rhs;
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator-(const Dual<T>& lhs, U rhs) {
    return lhs - Dual<T>(static_cast<T>(rhs));
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator-(U lhs, const Dual<T>& rhs) {
    return Dual<T>(static_cast<T>(lhs)) - rhs;
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator*(const Dual<T>& lhs, U rhs) {
    return lhs * Dual<T>(static_cast<T>(rhs));
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator*(U lhs, const Dual<T>& rhs) {
    return Dual<T>(static_cast<T>(lhs)) * rhs;
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator/(const Dual<T>& lhs, U rhs) {
    return lhs / Dual<T>(static_cast<T>(rhs));
}
template <std::floating_point T, typename U>
    requires std::convertible_to<U, T>
Dual<T> operator/(U lhs, const Dual<T>& rhs) {
    return Dual<T>(static_cast<T>(lhs)) / rhs;
}

template <std::floating_point T>
Dual<T> exp(const Dual<T>& input) {
    const auto value = std::exp(input.value);
    Dual<T> result(value);
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(value * derivative);
    return result;
}

template <std::floating_point T>
Dual<T> log(const Dual<T>& input) {
    if (input.value <= T{0})
        throw NumericalBreakdownError("Automatic-differentiation logarithm requires a positive value.");
    Dual<T> result(std::log(input.value));
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(derivative / input.value);
    return result;
}

template <std::floating_point T>
Dual<T> sqrt(const Dual<T>& input) {
    if (input.value < T{0})
        throw NumericalBreakdownError("Automatic-differentiation square root requires a non-negative value.");
    const auto value = std::sqrt(input.value);
    if (value == T{0}) {
        for (const auto derivative : input.derivatives) {
            if (derivative != T{0})
                throw NumericalBreakdownError(
                    "Square-root derivative is undefined at zero.");
        }
        return Dual<T>{};
    }
    Dual<T> result(value);
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(derivative / (T{2} * value));
    return result;
}

template <std::floating_point T>
Dual<T> sin(const Dual<T>& input) {
    Dual<T> result(std::sin(input.value));
    const auto scale = std::cos(input.value);
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(scale * derivative);
    return result;
}

template <std::floating_point T>
Dual<T> cos(const Dual<T>& input) {
    Dual<T> result(std::cos(input.value));
    const auto scale = -std::sin(input.value);
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(scale * derivative);
    return result;
}

template <std::floating_point T>
Dual<T> tanh(const Dual<T>& input) {
    const auto value = std::tanh(input.value);
    const auto scale = T{1} - value * value;
    Dual<T> result(value);
    result.derivatives.reserve(input.derivatives.size());
    for (const auto derivative : input.derivatives)
        result.derivatives.push_back(scale * derivative);
    return result;
}

template <std::floating_point T>
Dual<T> pow(const Dual<T>& base, T exponent) {
    if (base.value < T{0} && std::floor(exponent) != exponent)
        throw NumericalBreakdownError("Non-integer power of a negative dual value.");
    const auto value = std::pow(base.value, exponent);
    const auto scale = exponent == T{0}
        ? T{0}
        : exponent * std::pow(base.value, exponent - T{1});
    Dual<T> result(value);
    result.derivatives.reserve(base.derivatives.size());
    for (const auto derivative : base.derivatives)
        result.derivatives.push_back(scale * derivative);
    return result;
}

template <std::floating_point T>
Dual<T> abs(const Dual<T>& input) {
    if (input.value == T{0}) {
        for (const auto derivative : input.derivatives) {
            if (derivative != T{0})
                throw NumericalBreakdownError(
                    "Absolute-value derivative is undefined at zero.");
        }
        return Dual<T>{};
    }
    return input.value < T{0} ? -input : input;
}

template <typename Function, std::floating_point T>
std::pair<T, std::vector<T>> autodiff_value_and_gradient(
    Function&& function,
    const std::vector<T>& inputs) {
    if (inputs.empty())
        throw DimensionMismatchError(
            "Automatic differentiation requires at least one input.");
    for (const auto value : inputs) {
        if (!std::isfinite(value))
            throw NonFiniteError("Automatic-differentiation input is non-finite.");
    }

    std::vector<Dual<T>> variables;
    variables.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        variables.push_back(Dual<T>::variable(inputs[i], i, inputs.size()));

    auto result = std::invoke(std::forward<Function>(function), variables);
    if constexpr (std::convertible_to<decltype(result), T>) {
        return {static_cast<T>(result), std::vector<T>(inputs.size(), T{0})};
    } else {
        static_assert(std::same_as<std::remove_cvref_t<decltype(result)>, Dual<T>>,
                      "Automatic-differentiation scalar functions must return a Dual or a scalar constant.");
        autodiff_detail::validate_result(result);
        if (!result.derivatives.empty()
            && result.derivatives.size() != inputs.size())
            throw DimensionMismatchError(
                "Automatic-differentiation result has an unexpected derivative dimension.");
        if (result.derivatives.empty())
            return {result.value, std::vector<T>(inputs.size(), T{0})};
        return {result.value, std::move(result.derivatives)};
    }
}

template <typename Function, std::floating_point T>
std::vector<T> autodiff_gradient(
    Function&& function,
    const std::vector<T>& inputs) {
    return autodiff_value_and_gradient(
        std::forward<Function>(function), inputs).second;
}

template <typename Function, std::floating_point T>
Matrix<T> autodiff_jacobian(
    Function&& function,
    const std::vector<T>& inputs) {
    if (inputs.empty())
        throw DimensionMismatchError(
            "Automatic differentiation requires at least one input.");
    for (const auto value : inputs) {
        if (!std::isfinite(value))
            throw NonFiniteError("Automatic-differentiation input is non-finite.");
    }

    std::vector<Dual<T>> variables;
    variables.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
        variables.push_back(Dual<T>::variable(inputs[i], i, inputs.size()));

    auto results = std::invoke(std::forward<Function>(function), variables);
    if (results.empty())
        throw DimensionMismatchError(
            "Automatic-differentiation function must return at least one output.");
    Matrix<T> jacobian(results.size(), inputs.size());
    for (std::size_t row = 0; row < results.size(); ++row) {
        autodiff_detail::validate_result(results[row]);
        if (results[row].derivatives.empty())
            continue;
        if (results[row].derivatives.size() != inputs.size())
            throw DimensionMismatchError(
                "Automatic-differentiation result has an unexpected derivative dimension.");
        for (std::size_t column = 0; column < inputs.size(); ++column)
            jacobian(row, column) = results[row].derivatives[column];
    }
    return jacobian;
}

}
