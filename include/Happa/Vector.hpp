//
// Created by nirakira on 4/24/26.
//

#pragma once
#ifndef HAPPA_MODULE_INTERFACE
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <ranges>
#include <format>
#include <stdexcept>
#include <concepts>
#include <functional>
#include <cstddef>
#include <type_traits>
#include <utility>
#include "Happa/Simd.hpp"
#endif

namespace happa {

template <typename T, template <typename...> class Z>
struct is_specialization_of : std::false_type {};

template <typename... Args, template <typename...> class Z>
struct is_specialization_of<Z<Args...>, Z> : std::true_type {};

template <typename T, template <typename...> class Z>
concept specialization_of = is_specialization_of<std::remove_cvref_t<T>, Z>::value;

template <typename T, template <auto...> class Z>
struct is_specialization_of_nttp : std::false_type {};

template <auto... Args, template <auto...> class Z>
struct is_specialization_of_nttp<Z<Args...>, Z> : std::true_type {};

template <typename T, template <auto...> class Z>
concept specialization_of_nttp =
    is_specialization_of_nttp<std::remove_cvref_t<T>, Z>::value;

template<typename T>
concept VectorElement = requires(T a, T b) {
    { a + b } -> std::convertible_to<T>;
    { a - b } -> std::convertible_to<T>;
    { a * b } -> std::convertible_to<T>;
    { a / b } -> std::convertible_to<T>;
    { a += b } -> std::same_as<T&>;
    { a -= b } -> std::same_as<T&>;
    { a *= b } -> std::same_as<T&>;
    { a /= b } -> std::same_as<T&>;
    { T{0} };
    { T{1} };
    { std::abs(a) };
};

template<std::size_t Index, typename Arg, typename... Args>
constexpr decltype(auto) pack_at(Arg&& arg, Args&&... rest) {
    if constexpr (Index == 0) {
        return std::forward<Arg>(arg);
    } else {
        static_assert(Index <= sizeof...(Args), "Parameter index out of range");
        return pack_at<Index - 1>(std::forward<Args>(rest)...);
    }
}

template<typename T>
struct chain;

template<std::size_t Index>
struct indexed_parameter {
    constexpr decltype(auto) evaluate(auto&&... args) const {
        return pack_at<Index>(std::forward<decltype(args)>(args)...);
    }
};

constexpr indexed_parameter<0> param_1;
constexpr indexed_parameter<1> param_2;
constexpr indexed_parameter<2> param_3;

template<typename L, typename R, typename Op>
class binary_expr {
    L lhs;
    R rhs;

public:
    constexpr binary_expr(L lhs, R rhs) : lhs(std::move(lhs)), rhs(std::move(rhs)) {}

    constexpr auto& get_left_most() const {
        if constexpr (specialization_of<L, binary_expr>) {
            return lhs.get_left_most();
        } else {
            return lhs;
        }
    }

    constexpr auto& get_right_most() const {
        if constexpr (specialization_of<R, binary_expr>) {
            return rhs.get_right_most();
        } else {
            return rhs;
        }
    }

    template<typename T>
    constexpr auto& maybe_unwrap(const chain<T>& value) const {
        return value.wrapped_value;
    }

    template<typename T>
    constexpr auto& maybe_unwrap(const T& value) const {
        return value;
    }

    constexpr decltype(auto) evaluate(auto&&... args) const {
        if constexpr (requires { lhs.evaluate(args...); } && requires { rhs.evaluate(args...); }) {
            return Op{}(lhs.evaluate(args...), rhs.evaluate(args...));
        } else if constexpr (requires { lhs.evaluate(args...); }) {
            return Op{}(lhs.evaluate(args...), rhs);
        } else if constexpr (requires { rhs.evaluate(args...); }) {
            return Op{}(lhs, rhs.evaluate(args...));
        } else {
            return Op{}(lhs, rhs);
        }
    }

    constexpr operator bool() const {
        auto& left = maybe_unwrap(this->lhs);
        auto& right = maybe_unwrap(this->rhs);
        if constexpr (specialization_of<L, binary_expr> &&
                      specialization_of<R, binary_expr>) {
            return left && Op{}(left.get_right_most(), right.get_left_most()) && right;
        } else if constexpr (!specialization_of<L, binary_expr> &&
                             specialization_of<R, binary_expr>) {
            return Op{}(left, right.get_left_most()) && right;
        } else if constexpr (specialization_of<L, binary_expr> &&
                             !specialization_of<R, binary_expr>) {
            return left && Op{}(left.get_right_most(), right);
        } else {
            return Op{}(left, right);
        }
    }
};

template<typename L, typename R>
using add = binary_expr<L, R, std::plus<void>>;
template<typename L, typename R>
using mul = binary_expr<L, R, std::multiplies<void>>;
template<typename L, typename R>
using equal_to = binary_expr<L, R, std::equal_to<void>>;
template<typename L, typename R>
using not_equal_to = binary_expr<L, R, std::not_equal_to<void>>;
template<typename L, typename R>
using greater = binary_expr<L, R, std::greater<void>>;
template<typename L, typename R>
using less = binary_expr<L, R, std::less<void>>;
template<typename L, typename R>
using greater_equal = binary_expr<L, R, std::greater_equal<void>>;
template<typename L, typename R>
using less_equal = binary_expr<L, R, std::less_equal<void>>;

template<typename T>
struct chain {
    T wrapped_value;

    constexpr explicit chain(T value) : wrapped_value(std::move(value)) {}
};

template<typename T>
chain(T) -> chain<T>;

template<typename T>
concept indexed_parameter_type =
    specialization_of_nttp<T, indexed_parameter>;

template<typename T>
concept arithmetic_expr =
    indexed_parameter_type<T> || specialization_of<T, binary_expr>;

template<typename T>
concept chainable =
    specialization_of<T, binary_expr> || specialization_of<T, chain>;

template<typename L, typename R>
concept can_chain = chainable<L> || chainable<R>;

template<arithmetic_expr L, arithmetic_expr R>
constexpr auto operator+(L lhs, R rhs) {
    return add<L, R>(lhs, rhs);
}

template<arithmetic_expr L, arithmetic_expr R>
constexpr auto operator*(L lhs, R rhs) {
    return mul<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator==(L lhs, R rhs) {
    return equal_to<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator!=(L lhs, R rhs) {
    return not_equal_to<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator>(L lhs, R rhs) {
    return greater<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator<(L lhs, R rhs) {
    return less<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator>=(L lhs, R rhs) {
    return greater_equal<L, R>(lhs, rhs);
}

template<typename L, typename R> requires(can_chain<L, R>)
constexpr auto operator<=(L lhs, R rhs) {
    return less_equal<L, R>(lhs, rhs);
}

constexpr auto operator""_chain(unsigned long long value) {
    return chain(static_cast<int>(value));
}

template<typename L, typename R, typename Op>
class VectorExpression {
    L lhs;
    R rhs;

    template<typename Operand>
    static constexpr decltype(auto) operand_at(const Operand& operand, std::size_t index) {
        if constexpr (requires { operand[index]; }) {
            return operand[index];
        } else {
            return (operand);
        }
    }

public:
    constexpr VectorExpression(L lhs, R rhs)
        : lhs(std::forward<L>(lhs)), rhs(std::forward<R>(rhs)) {}

    [[nodiscard]] constexpr std::size_t size() const {
        if constexpr (requires { lhs.size(); }) {
            return lhs.size();
        } else if constexpr (requires { rhs.size(); }) {
            return rhs.size();
        } else {
            return 0;
        }
    }

    [[nodiscard]] constexpr decltype(auto) operator[](std::size_t index) const {
        auto&& left = operand_at(lhs, index);
        auto&& right = operand_at(rhs, index);
        return Op{}(left, right);
    }
};

template<typename T>
concept VectorExpressionType =
    specialization_of<T, VectorExpression>;

template<typename T>
concept VectorLike =
    VectorExpressionType<T> || requires(T value, std::size_t index) {
        value.size();
        value[index];
    };

template<typename T>
using expression_capture_t =
    std::conditional_t<std::is_lvalue_reference_v<T>, T, std::remove_cvref_t<T>>;

template<typename Op, typename L, typename R>
constexpr auto make_vector_expression(L&& lhs, R&& rhs) {
    using Left = expression_capture_t<L&&>;
    using Right = expression_capture_t<R&&>;
    if constexpr (requires { lhs.size(); } && requires { rhs.size(); }) {
        if (lhs.size() != rhs.size()) throw std::invalid_argument("Vector sizes differ");
    }
    return VectorExpression<Left, Right, Op>(
        std::forward<L>(lhs),
        std::forward<R>(rhs)
    );
}

template<VectorElement T>
class Vector {
public:
    using value_type = T;
    using iterator = typename std::vector<T>::iterator;
    using const_iterator = typename std::vector<T>::const_iterator;

    constexpr Vector() = default;
    explicit constexpr Vector(size_t n) : data_(n, T{0}) {}
    constexpr Vector(std::initializer_list<T> list) : data_(list) {}
    template<typename Expr>
    requires VectorExpressionType<Expr>
    constexpr Vector(const Expr& expression) : data_(expression.size()) {
        for (size_t i = 0; i < size(); ++i) data_[i] = static_cast<T>(expression[i]);
    }
    template<typename Expr>
    requires VectorExpressionType<Expr>
    constexpr Vector& operator=(const Expr& expression) {
        if (size() != expression.size()) throw std::invalid_argument("Vector sizes differ");
        for (size_t i = 0; i < size(); ++i) data_[i] = static_cast<T>(expression[i]);
        return *this;
    }

    [[nodiscard]] constexpr size_t size() const noexcept { return data_.size(); }
    [[nodiscard]] constexpr T& operator[](size_t i) { return data_[i]; }
    [[nodiscard]] constexpr const T& operator[](size_t i) const { return data_[i]; }

    constexpr iterator begin() noexcept { return data_.begin(); }
    constexpr const_iterator begin() const noexcept { return data_.begin(); }
    constexpr iterator end() noexcept { return data_.end(); }
    constexpr const_iterator end() const noexcept { return data_.end(); }

    constexpr Vector& operator+=(const T& scalar) {
        for (auto& x : data_) x += scalar;
        return *this;
    }
    constexpr Vector& operator-=(const T& scalar) {
        for (auto& x : data_) x -= scalar;
        return *this;
    }
    constexpr Vector& operator*=(const T& scalar) {
        for (auto& x : data_) x *= scalar;
        return *this;
    }
    constexpr Vector& operator/=(const T& scalar) {
        for (auto& x : data_) x /= scalar;
        return *this;
    }

    constexpr Vector& operator+=(const Vector& other) {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        std::ranges::transform(data_, other.data_, data_.begin(), std::plus<T>());
        return *this;
    }
    constexpr Vector& operator-=(const Vector& other) {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        std::ranges::transform(data_, other.data_, data_.begin(), std::minus<T>());
        return *this;
    }
    constexpr Vector& operator*=(const Vector& other) { // Hadamard product
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        std::ranges::transform(data_, other.data_, data_.begin(), std::multiplies<T>());
        return *this;
    }
    constexpr Vector& operator/=(const Vector& other) {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        std::ranges::transform(data_, other.data_, data_.begin(), std::divides<T>());
        return *this;
    }

    [[nodiscard]] constexpr T norm_l2() const {
        return std::sqrt(dot(*this));
    }
    [[nodiscard]] constexpr T norm_l1() const {
        return std::ranges::fold_left(data_ | std::views::transform([](T x) { return std::abs(x); }), T{0}, std::plus<T>());
    }
    [[nodiscard]] constexpr T norm_linf() const {
        auto abs_view = data_ | std::views::transform([](T x) { return std::abs(x); });
        return *std::ranges::max_element(abs_view);
    }

    [[nodiscard]] constexpr T dot(const Vector& other) const {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        if constexpr (std::same_as<T, double>) {
            return static_cast<T>(simd::dot(data_.data(), other.data_.data(), data_.size()));
        } else {
            return std::inner_product(data_.begin(), data_.end(), other.data_.begin(), T{0});
        }
    }

    [[nodiscard]] constexpr Vector cross(const Vector& other) const {
        if (size() != 3 || other.size() != 3)
            throw std::invalid_argument("Cross product only defined for 3D vectors");
        return Vector{
            (*this)[1] * other[2] - (*this)[2] * other[1],
            (*this)[2] * other[0] - (*this)[0] * other[2],
            (*this)[0] * other[1] - (*this)[1] * other[0]
        };
    }

    [[nodiscard]] constexpr Vector normalized() const {
        T n = norm_l2();
        if (n == T{0}) throw std::runtime_error("Cannot normalize zero vector");
        return *this / n;
    }

    [[nodiscard]] constexpr T angle(const Vector& other) const {
        T d = dot(other);
        T denom = norm_l2() * other.norm_l2();
        if (denom == T{0}) throw std::runtime_error("Zero vector in angle calculation");
        return std::acos(d / denom);
    }

    [[nodiscard]] constexpr Vector project_onto(const Vector& other) const {
        T scalar = dot(other) / other.dot(other);
        return other * scalar;
    }

    [[nodiscard]] constexpr Vector componentwise_min(const Vector& other) const {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        Vector result(size());
        std::ranges::transform(data_, other.data_, result.data_.begin(), [](T a, T b) { return std::min(a, b); });
        return result;
    }
    [[nodiscard]] constexpr Vector componentwise_max(const Vector& other) const {
        if (size() != other.size()) throw std::invalid_argument("Vector sizes differ");
        Vector result(size());
        std::ranges::transform(data_, other.data_, result.data_.begin(), [](T a, T b) { return std::max(a, b); });
        return result;
    }

    constexpr void resize(size_t n) {
        data_.resize(n, T{0});
    }

    [[nodiscard]] constexpr std::vector<T> to_std_vector() const { return data_; }
    constexpr Vector(const std::vector<T>& vec) : data_(vec) {}

    [[nodiscard]] constexpr bool operator==(const Vector& other) const {
        return data_ == other.data_;
    }

private:
    std::vector<T> data_;
};

template<typename T>
Vector(std::initializer_list<T>) -> Vector<T>;

template<VectorLike L, VectorLike R>
constexpr auto operator+(L&& lhs, R&& rhs) {
    return make_vector_expression<std::plus<void>>(
        std::forward<L>(lhs), std::forward<R>(rhs));
}

template<VectorLike L, VectorLike R>
constexpr auto operator-(L&& lhs, R&& rhs) {
    return make_vector_expression<std::minus<void>>(
        std::forward<L>(lhs), std::forward<R>(rhs));
}

template<VectorLike L, VectorLike R>
constexpr auto operator*(L&& lhs, R&& rhs) {
    return make_vector_expression<std::multiplies<void>>(
        std::forward<L>(lhs), std::forward<R>(rhs));
}

template<VectorLike L, VectorLike R>
constexpr auto operator/(L&& lhs, R&& rhs) {
    return make_vector_expression<std::divides<void>>(
        std::forward<L>(lhs), std::forward<R>(rhs));
}

template<VectorLike L, typename Scalar>
requires (!VectorLike<Scalar>)
constexpr auto operator+(L&& lhs, Scalar rhs) {
    return make_vector_expression<std::plus<void>>(
        std::forward<L>(lhs), std::move(rhs));
}

template<VectorLike L, typename Scalar>
requires (!VectorLike<Scalar>)
constexpr auto operator-(L&& lhs, Scalar rhs) {
    return make_vector_expression<std::minus<void>>(
        std::forward<L>(lhs), std::move(rhs));
}

template<VectorLike L, typename Scalar>
requires (!VectorLike<Scalar>)
constexpr auto operator*(L&& lhs, Scalar rhs) {
    return make_vector_expression<std::multiplies<void>>(
        std::forward<L>(lhs), std::move(rhs));
}

template<VectorLike L, typename Scalar>
requires (!VectorLike<Scalar>)
constexpr auto operator/(L&& lhs, Scalar rhs) {
    return make_vector_expression<std::divides<void>>(
        std::forward<L>(lhs), std::move(rhs));
}

template<typename Scalar, VectorLike R>
requires (!VectorLike<Scalar>)
constexpr auto operator+(Scalar lhs, R&& rhs) {
    return make_vector_expression<std::plus<void>>(
        std::move(lhs), std::forward<R>(rhs));
}

template<typename Scalar, VectorLike R>
requires (!VectorLike<Scalar>)
constexpr auto operator-(Scalar lhs, R&& rhs) {
    return make_vector_expression<std::minus<void>>(
        std::move(lhs), std::forward<R>(rhs));
}

template<typename Scalar, VectorLike R>
requires (!VectorLike<Scalar>)
constexpr auto operator*(Scalar lhs, R&& rhs) {
    return make_vector_expression<std::multiplies<void>>(
        std::move(lhs), std::forward<R>(rhs));
}

template<typename Scalar, VectorLike R>
requires (!VectorLike<Scalar>)
constexpr auto operator/(Scalar lhs, R&& rhs) {
    return make_vector_expression<std::divides<void>>(
        std::move(lhs), std::forward<R>(rhs));
}

}

template<happa::VectorElement T>
struct std::formatter<happa::Vector<T>> : std::formatter<std::string> {
    auto format(const happa::Vector<T>& vec, format_context& ctx) const {
        auto out = std::format_to(ctx.out(), "[");
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) out = std::format_to(out, ", ");
            out = std::format_to(out, "{}", vec[i]);
        }
        out = std::format_to(out, "]");
        return out;
    }
};