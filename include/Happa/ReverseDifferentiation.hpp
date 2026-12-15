#pragma once

#include "Happa/Error.hpp"
#include "Happa/Matrix.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace happa {

template <std::floating_point T>
class Reverse;

template <std::floating_point T>
class ReverseTape;

namespace reverse_detail {

template <std::floating_point T>
struct Access;

template <std::floating_point T>
Reverse<T> binary(
    const Reverse<T>& lhs,
    const Reverse<T>& rhs,
    T value,
    T lhs_derivative,
    T rhs_derivative);

template <std::floating_point T>
Reverse<T> unary(
    const Reverse<T>& input,
    T value,
    T derivative);

template <std::floating_point T>
void validate_number(T value) {
    if (!std::isfinite(value))
        throw NonFiniteError("Reverse-mode automatic differentiation produced a non-finite value.");
}

}

template <std::floating_point T>
class Reverse {
public:
    Reverse() = default;

    Reverse(T value) : value_(value) {
        reverse_detail::validate_number(value_);
    }

    [[nodiscard]] T value() const noexcept {
        return value_;
    }

    [[nodiscard]] bool tracked() const noexcept {
        return tape_ != nullptr;
    }

    Reverse& operator+=(const Reverse& rhs);
    Reverse& operator-=(const Reverse& rhs);
    Reverse& operator*=(const Reverse& rhs);
    Reverse& operator/=(const Reverse& rhs);

private:
    Reverse(T value, ReverseTape<T>* tape, std::size_t node)
        : value_(value), tape_(tape), node_(node) {}

    T value_{};
    ReverseTape<T>* tape_{};
    std::size_t node_{};

    friend class ReverseTape<T>;
    friend struct reverse_detail::Access<T>;
};

template <std::floating_point T>
class ReverseTape {
public:
    ReverseTape() = default;
    ReverseTape(const ReverseTape&) = delete;
    ReverseTape& operator=(const ReverseTape&) = delete;
    ReverseTape(ReverseTape&&) = delete;
    ReverseTape& operator=(ReverseTape&&) = delete;

    [[nodiscard]] Reverse<T> variable(T value) {
        reverse_detail::validate_number(value);
        const auto node = append(value, false, 0, T{0}, false, 0, T{0});
        return Reverse<T>(value, this, node);
    }

    [[nodiscard]] std::vector<T> gradient(
        const Reverse<T>& output,
        const std::vector<Reverse<T>>& variables) const {
        if (output.tape_ != nullptr && output.tape_ != this)
            throw HappaError("Reverse-mode output belongs to a different tape.");
        std::vector<T> adjoints(nodes_.size(), T{0});
        if (output.tape_ == this)
            adjoints[output.node_] = T{1};

        for (std::size_t i = nodes_.size(); i-- > 0;) {
            const auto& node = nodes_[i];
            if (node.has_first_parent)
                adjoints[node.first_parent] +=
                    adjoints[i] * node.first_derivative;
            if (node.has_second_parent)
                adjoints[node.second_parent] +=
                    adjoints[i] * node.second_derivative;
        }
        for (const auto adjoint : adjoints)
            reverse_detail::validate_number(adjoint);

        std::vector<T> result;
        result.reserve(variables.size());
        for (const auto& variable : variables) {
            if (variable.tape_ != this)
                throw HappaError("Reverse-mode variable belongs to a different tape.");
            result.push_back(adjoints[variable.node_]);
        }
        for (const auto derivative : result)
            reverse_detail::validate_number(derivative);
        return result;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return nodes_.size();
    }

private:
    struct Node {
        std::size_t first_parent{};
        std::size_t second_parent{};
        T first_derivative{};
        T second_derivative{};
        bool has_first_parent{false};
        bool has_second_parent{false};
    };

    std::size_t append(
        T value,
        bool has_first_parent,
        std::size_t first_parent,
        T first_derivative,
        bool has_second_parent,
        std::size_t second_parent,
        T second_derivative) {
        reverse_detail::validate_number(value);
        if (has_first_parent)
            reverse_detail::validate_number(first_derivative);
        if (has_second_parent)
            reverse_detail::validate_number(second_derivative);
        nodes_.push_back(Node{
            first_parent,
            second_parent,
            first_derivative,
            second_derivative,
            has_first_parent,
            has_second_parent
        });
        return nodes_.size() - 1;
    }

    std::vector<Node> nodes_;

    friend struct reverse_detail::Access<T>;
};

namespace reverse_detail {

template <std::floating_point T>
struct Access {
    static ReverseTape<T>* tape(const Reverse<T>& value) noexcept {
        return value.tape_;
    }

    static std::size_t node(const Reverse<T>& value) noexcept {
        return value.node_;
    }

    static Reverse<T> make(
        T value, ReverseTape<T>* tape, std::size_t node) {
        return Reverse<T>(value, tape, node);
    }

    static Reverse<T> record(
        ReverseTape<T>* tape,
        T value,
        bool has_first_parent,
        std::size_t first_parent,
        T first_derivative,
        bool has_second_parent,
        std::size_t second_parent,
        T second_derivative) {
        const auto node = tape->append(
            value,
            has_first_parent,
            first_parent,
            first_derivative,
            has_second_parent,
            second_parent,
            second_derivative);
        return make(value, tape, node);
    }
};

template <std::floating_point T>
Reverse<T> binary(
    const Reverse<T>& lhs,
    const Reverse<T>& rhs,
    T value,
    T lhs_derivative,
    T rhs_derivative) {
    auto* lhs_tape = Access<T>::tape(lhs);
    auto* rhs_tape = Access<T>::tape(rhs);
    if (lhs_tape != nullptr && rhs_tape != nullptr && lhs_tape != rhs_tape)
        throw HappaError("Reverse-mode operands belong to different tapes.");
    auto* tape = lhs_tape == nullptr ? rhs_tape : lhs_tape;
    if (tape == nullptr)
        return Reverse<T>(value);
    return Access<T>::record(
        tape,
        value,
        lhs_tape != nullptr,
        Access<T>::node(lhs),
        lhs_derivative,
        rhs_tape != nullptr,
        Access<T>::node(rhs),
        rhs_derivative);
}

template <std::floating_point T>
Reverse<T> unary(
    const Reverse<T>& input,
    T value,
    T derivative) {
    auto* tape = Access<T>::tape(input);
    if (tape == nullptr)
        return Reverse<T>(value);
    return Access<T>::record(
        tape,
        value,
        true,
        Access<T>::node(input),
        derivative,
        false,
        0,
        T{0});
}

}

template <std::floating_point T>
Reverse<T> operator+(const Reverse<T>& lhs, const Reverse<T>& rhs) {
    return reverse_detail::binary(
        lhs, rhs, lhs.value() + rhs.value(), T{1}, T{1});
}

template <std::floating_point T>
Reverse<T> operator-(const Reverse<T>& lhs, const Reverse<T>& rhs) {
    return reverse_detail::binary(
        lhs, rhs, lhs.value() - rhs.value(), T{1}, T{-1});
}

template <std::floating_point T>
Reverse<T> operator*(const Reverse<T>& lhs, const Reverse<T>& rhs) {
    return reverse_detail::binary(
        lhs, rhs, lhs.value() * rhs.value(), rhs.value(), lhs.value());
}

template <std::floating_point T>
Reverse<T> operator/(const Reverse<T>& lhs, const Reverse<T>& rhs) {
    if (rhs.value() == T{0})
        throw NumericalBreakdownError("Reverse-mode division by zero.");
    const auto value = lhs.value() / rhs.value();
    return reverse_detail::binary(
        lhs, rhs, value, T{1} / rhs.value(), -value / rhs.value());
}

template <std::floating_point T>
Reverse<T> operator-(const Reverse<T>& value) {
    return reverse_detail::unary(value, -value.value(), T{-1});
}

template <std::floating_point T>
Reverse<T> operator+(const Reverse<T>& value) {
    return value;
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator+(const Reverse<T>& lhs, U rhs) {
    return lhs + Reverse<T>(static_cast<T>(rhs));
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator+(U lhs, const Reverse<T>& rhs) {
    return Reverse<T>(static_cast<T>(lhs)) + rhs;
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator-(const Reverse<T>& lhs, U rhs) {
    return lhs - Reverse<T>(static_cast<T>(rhs));
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator-(U lhs, const Reverse<T>& rhs) {
    return Reverse<T>(static_cast<T>(lhs)) - rhs;
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator*(const Reverse<T>& lhs, U rhs) {
    return lhs * Reverse<T>(static_cast<T>(rhs));
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator*(U lhs, const Reverse<T>& rhs) {
    return Reverse<T>(static_cast<T>(lhs)) * rhs;
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator/(const Reverse<T>& lhs, U rhs) {
    return lhs / Reverse<T>(static_cast<T>(rhs));
}

template <std::floating_point T, class U>
    requires std::convertible_to<U, T>
Reverse<T> operator/(U lhs, const Reverse<T>& rhs) {
    return Reverse<T>(static_cast<T>(lhs)) / rhs;
}

template <std::floating_point T>
Reverse<T>& Reverse<T>::operator+=(const Reverse<T>& rhs) {
    *this = *this + rhs;
    return *this;
}

template <std::floating_point T>
Reverse<T>& Reverse<T>::operator-=(const Reverse<T>& rhs) {
    *this = *this - rhs;
    return *this;
}

template <std::floating_point T>
Reverse<T>& Reverse<T>::operator*=(const Reverse<T>& rhs) {
    *this = *this * rhs;
    return *this;
}

template <std::floating_point T>
Reverse<T>& Reverse<T>::operator/=(const Reverse<T>& rhs) {
    *this = *this / rhs;
    return *this;
}

template <std::floating_point T>
Reverse<T> exp(const Reverse<T>& input) {
    const auto value = std::exp(input.value());
    return reverse_detail::unary(input, value, value);
}

template <std::floating_point T>
Reverse<T> log(const Reverse<T>& input) {
    if (input.value() <= T{0})
        throw NumericalBreakdownError("Reverse-mode logarithm requires a positive value.");
    return reverse_detail::unary(
        input, std::log(input.value()), T{1} / input.value());
}

template <std::floating_point T>
Reverse<T> sqrt(const Reverse<T>& input) {
    if (input.value() < T{0})
        throw NumericalBreakdownError("Reverse-mode square root requires a non-negative value.");
    const auto value = std::sqrt(input.value());
    if (value == T{0} && input.tracked())
        throw NumericalBreakdownError(
            "Reverse-mode square-root derivative is undefined at zero.");
    return reverse_detail::unary(
        input, value, value == T{0} ? T{0} : T{1} / (T{2} * value));
}

template <std::floating_point T>
Reverse<T> sin(const Reverse<T>& input) {
    return reverse_detail::unary(
        input, std::sin(input.value()), std::cos(input.value()));
}

template <std::floating_point T>
Reverse<T> cos(const Reverse<T>& input) {
    return reverse_detail::unary(
        input, std::cos(input.value()), -std::sin(input.value()));
}

template <std::floating_point T>
Reverse<T> tanh(const Reverse<T>& input) {
    const auto value = std::tanh(input.value());
    return reverse_detail::unary(
        input, value, T{1} - value * value);
}

template <std::floating_point T>
Reverse<T> pow(const Reverse<T>& base, T exponent) {
    if (base.value() < T{0} && std::floor(exponent) != exponent)
        throw NumericalBreakdownError("Non-integer power of a negative reverse-mode value.");
    const auto value = std::pow(base.value(), exponent);
    const auto derivative = exponent == T{0}
        ? T{0}
        : exponent * std::pow(base.value(), exponent - T{1});
    return reverse_detail::unary(base, value, derivative);
}

template <std::floating_point T>
Reverse<T> abs(const Reverse<T>& input) {
    if (input.value() == T{0} && input.tracked())
        throw NumericalBreakdownError(
            "Reverse-mode absolute-value derivative is undefined at zero.");
    return input.value() < T{0} ? -input : input;
}

template <class Function, std::floating_point T>
std::pair<T, std::vector<T>> reverse_value_and_gradient(
    Function&& function,
    const std::vector<T>& inputs) {
    if (inputs.empty())
        throw DimensionMismatchError(
            "Reverse-mode automatic differentiation requires at least one input.");
    for (const auto value : inputs) {
        if (!std::isfinite(value))
            throw NonFiniteError("Reverse-mode automatic-differentiation input is non-finite.");
    }

    ReverseTape<T> tape;
    std::vector<Reverse<T>> variables;
    variables.reserve(inputs.size());
    for (const auto value : inputs)
        variables.push_back(tape.variable(value));

    auto output = std::invoke(std::forward<Function>(function), variables);
    if constexpr (std::same_as<std::remove_cvref_t<decltype(output)>, Reverse<T>>) {
        return {output.value(), tape.gradient(output, variables)};
    } else {
        static_assert(std::convertible_to<decltype(output), T>,
                      "Reverse-mode scalar functions must return Reverse<T> or a scalar constant.");
        const auto value = static_cast<T>(output);
        reverse_detail::validate_number(value);
        return {value, std::vector<T>(inputs.size(), T{0})};
    }
}

template <class Function, std::floating_point T>
std::vector<T> reverse_gradient(
    Function&& function,
    const std::vector<T>& inputs) {
    return reverse_value_and_gradient(
        std::forward<Function>(function), inputs).second;
}

template <class Function, std::floating_point T>
auto reverse_jacobian(
    Function&& function,
    const std::vector<T>& inputs) {
    if (inputs.empty())
        throw DimensionMismatchError(
            "Reverse-mode automatic differentiation requires at least one input.");
    for (const auto value : inputs) {
        if (!std::isfinite(value))
            throw NonFiniteError("Reverse-mode automatic-differentiation input is non-finite.");
    }

    ReverseTape<T> tape;
    std::vector<Reverse<T>> variables;
    variables.reserve(inputs.size());
    for (const auto value : inputs)
        variables.push_back(tape.variable(value));
    auto outputs = std::invoke(std::forward<Function>(function), variables);
    if (outputs.empty())
        throw DimensionMismatchError(
            "Reverse-mode function must return at least one output.");
    Matrix<T> jacobian(outputs.size(), inputs.size());
    for (std::size_t row = 0; row < outputs.size(); ++row) {
        const auto derivatives = tape.gradient(outputs[row], variables);
        for (std::size_t column = 0; column < inputs.size(); ++column)
            jacobian(row, column) = derivatives[column];
    }
    return jacobian;
}

}
