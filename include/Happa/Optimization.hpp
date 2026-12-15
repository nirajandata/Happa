#pragma once

#include "Happa/Error.hpp"
#include "Happa/AutomaticDifferentiation.hpp"
#include "Happa/ReverseDifferentiation.hpp"
#include "Happa/Matrix.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace happa {

template <std::floating_point T>
struct OptimizationOptions {
    T gradient_tolerance{
        std::max(static_cast<T>(1e-8), std::sqrt(std::numeric_limits<T>::epsilon()))};
    T step_tolerance{
        std::max(static_cast<T>(1e-10),
                 std::cbrt(std::numeric_limits<T>::epsilon()
                           * std::numeric_limits<T>::epsilon()))};
    T function_tolerance{
        std::max(static_cast<T>(1e-12),
                 std::numeric_limits<T>::epsilon() * static_cast<T>(100))};
    T finite_difference_step{T{0}};
    T initial_damping{static_cast<T>(1e-3)};
    T line_search_contraction{static_cast<T>(0.5)};
    T armijo_constant{static_cast<T>(1e-4)};
    std::size_t maximum_iterations{500};
    std::size_t maximum_line_search_steps{40};
};

template <std::floating_point T>
struct RootOptions {
    T function_tolerance{
        std::max(static_cast<T>(1e-12),
                 std::numeric_limits<T>::epsilon() * static_cast<T>(100))};
    T interval_tolerance{
        std::max(static_cast<T>(1e-12),
                 std::numeric_limits<T>::epsilon() * static_cast<T>(100))};
    std::size_t maximum_iterations{200};
};

template <std::floating_point T>
struct OptimizationResult {
    std::vector<T> parameters;
    T objective{};
    T gradient_norm{};
    std::size_t iterations{};
    std::size_t function_evaluations{};
};

template <std::floating_point T>
struct LeastSquaresResult {
    std::vector<T> parameters;
    std::vector<T> residuals;
    T cost{};
    T residual_norm{};
    T gradient_norm{};
    std::size_t iterations{};
    std::size_t function_evaluations{};
};

template <std::floating_point T>
struct RootResult {
    std::vector<T> root;
    std::vector<T> residual;
    T residual_norm{};
    std::size_t iterations{};
    std::size_t function_evaluations{};
};

template <std::floating_point T>
struct ScalarRootResult {
    T root{};
    T value{};
    std::size_t iterations{};
    std::size_t function_evaluations{};
};

namespace optimization_detail {

template <std::floating_point T>
void validate_vector(const std::vector<T>& values, const char* message) {
    for (const auto value : values) {
        if (!std::isfinite(value))
            throw NonFiniteError(message);
    }
}

template <std::floating_point T>
T norm(const std::vector<T>& values) {
    auto result = T{0};
    for (const auto value : values)
        result = std::hypot(result, value);
    return result;
}

template <std::floating_point T>
T dot(const std::vector<T>& lhs, const std::vector<T>& rhs) {
    auto result = T{0};
    for (std::size_t i = 0; i < lhs.size(); ++i)
        result += lhs[i] * rhs[i];
    return result;
}

template <std::floating_point T>
void validate_options(const OptimizationOptions<T>& options) {
    if (!std::isfinite(options.gradient_tolerance)
        || options.gradient_tolerance <= T{0}
        || !std::isfinite(options.step_tolerance)
        || options.step_tolerance <= T{0}
        || !std::isfinite(options.function_tolerance)
        || options.function_tolerance <= T{0})
        throw HappaError("Optimization tolerances must be finite and positive.");
    if (!std::isfinite(options.finite_difference_step)
        || options.finite_difference_step < T{0}
        || !std::isfinite(options.initial_damping)
        || options.initial_damping <= T{0})
        throw HappaError("Optimization step and damping parameters are invalid.");
    if (!std::isfinite(options.line_search_contraction)
        || options.line_search_contraction <= T{0}
        || options.line_search_contraction >= T{1}
        || !std::isfinite(options.armijo_constant)
        || options.armijo_constant <= T{0}
        || options.armijo_constant >= T{1})
        throw HappaError("Line-search parameters must be in (0, 1).");
    if (options.maximum_iterations == 0
        || options.maximum_line_search_steps == 0)
        throw HappaError("Optimization iteration limits must be positive.");
}

template <std::floating_point T>
void validate_root_options(const RootOptions<T>& options) {
    if (!std::isfinite(options.function_tolerance)
        || options.function_tolerance <= T{0}
        || !std::isfinite(options.interval_tolerance)
        || options.interval_tolerance <= T{0}
        || options.maximum_iterations == 0)
        throw HappaError("Root-finding options must be positive and finite.");
}

template <std::floating_point T>
T difference_step(T value, const OptimizationOptions<T>& options) {
    const auto base_step = options.finite_difference_step > T{0}
        ? options.finite_difference_step
        : std::cbrt(std::numeric_limits<T>::epsilon());
    const auto step = base_step * std::max(T{1}, std::abs(value));
    if (!std::isfinite(step) || step <= T{0})
        throw NumericalBreakdownError("Finite-difference step is not representable.");
    return step;
}

template <typename Function, std::floating_point T>
std::vector<T> evaluate_residual(
    Function& function,
    const std::vector<T>& parameters,
    std::size_t& evaluations) {
    ++evaluations;
    auto result = std::invoke(function, parameters);
    if (result.empty())
        throw DimensionMismatchError("Residual function must return at least one value.");
    validate_vector(result, "Residual function returned a non-finite value.");
    return result;
}

template <typename Function, std::floating_point T>
T evaluate_objective(
    Function& function,
    const std::vector<T>& parameters,
    std::size_t& evaluations) {
    ++evaluations;
    const auto result = std::invoke(function, parameters);
    if (!std::isfinite(result))
        throw NonFiniteError("Objective function returned a non-finite value.");
    return result;
}

template <typename Function, std::floating_point T>
Matrix<T> numerical_jacobian(
    Function& function,
    const std::vector<T>& parameters,
    const std::vector<T>& residual,
    const OptimizationOptions<T>& options,
    std::size_t& evaluations) {
    Matrix<T> jacobian(residual.size(), parameters.size());
    for (std::size_t column = 0; column < parameters.size(); ++column) {
        const auto step = difference_step(parameters[column], options);
        auto upper_parameters = parameters;
        auto lower_parameters = parameters;
        upper_parameters[column] += step;
        lower_parameters[column] -= step;
        if (upper_parameters[column] == parameters[column]
            || lower_parameters[column] == parameters[column])
            throw NumericalBreakdownError("Finite-difference perturbation is not representable.");
        validate_vector(upper_parameters, "Finite-difference parameter is non-finite.");
        validate_vector(lower_parameters, "Finite-difference parameter is non-finite.");

        const auto upper =
            evaluate_residual(function, upper_parameters, evaluations);
        const auto lower =
            evaluate_residual(function, lower_parameters, evaluations);
        if (upper.size() != residual.size() || lower.size() != residual.size())
            throw DimensionMismatchError("Residual function changed its output size.");
        const auto denominator = upper_parameters[column] - lower_parameters[column];
        for (std::size_t row = 0; row < residual.size(); ++row) {
            jacobian(row, column) = (upper[row] - lower[row]) / denominator;
            if (!std::isfinite(jacobian(row, column)))
                throw NumericalBreakdownError("Numerical Jacobian contains a non-finite value.");
        }
    }
    return jacobian;
}

template <typename Function, std::floating_point T>
Matrix<T> jacobian(
    Function& function,
    const std::vector<T>& parameters,
    const std::vector<T>& residual,
    const OptimizationOptions<T>& options,
    std::size_t& evaluations) {
    using DualVector = std::vector<Dual<T>>;
    using ReverseVector = std::vector<Reverse<T>>;
    if constexpr (requires(Function& callable, const ReverseVector& values) {
                      { std::invoke(callable, values) }
                          -> std::same_as<ReverseVector>;
                  }) {
        ++evaluations;
        auto result = reverse_jacobian(function, parameters);
        if (result.rows != residual.size())
            throw DimensionMismatchError("Residual function changed its output size.");
        return result;
    } else if constexpr (requires(Function& callable, const DualVector& values) {
                      { std::invoke(callable, values) } -> std::same_as<DualVector>;
                  }) {
        ++evaluations;
        auto result = autodiff_jacobian(function, parameters);
        if (result.rows != residual.size())
            throw DimensionMismatchError("Residual function changed its output size.");
        return result;
    } else {
        return numerical_jacobian(
            function, parameters, residual, options, evaluations);
    }
}

template <typename Function, std::floating_point T>
std::vector<T> numerical_gradient(
    Function& function,
    const std::vector<T>& parameters,
    const OptimizationOptions<T>& options,
    std::size_t& evaluations) {
    std::vector<T> gradient(parameters.size());
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto step = difference_step(parameters[i], options);
        auto upper_parameters = parameters;
        auto lower_parameters = parameters;
        upper_parameters[i] += step;
        lower_parameters[i] -= step;
        if (upper_parameters[i] == parameters[i]
            || lower_parameters[i] == parameters[i])
            throw NumericalBreakdownError("Finite-difference perturbation is not representable.");
        validate_vector(upper_parameters, "Finite-difference parameter is non-finite.");
        validate_vector(lower_parameters, "Finite-difference parameter is non-finite.");
        const auto upper =
            evaluate_objective(function, upper_parameters, evaluations);
        const auto lower =
            evaluate_objective(function, lower_parameters, evaluations);
        gradient[i] = (upper - lower)
                    / (upper_parameters[i] - lower_parameters[i]);
    }
    validate_vector(gradient, "Numerical gradient contains a non-finite value.");
    return gradient;
}

template <typename Function, std::floating_point T>
std::vector<T> gradient(
    Function& function,
    const std::vector<T>& parameters,
    const OptimizationOptions<T>& options,
    std::size_t& evaluations) {
    using DualVector = std::vector<Dual<T>>;
    using ReverseVector = std::vector<Reverse<T>>;
    if constexpr (requires(Function& callable, const ReverseVector& values) {
                      { std::invoke(callable, values) } -> std::same_as<Reverse<T>>;
                  }) {
        ++evaluations;
        auto result = reverse_value_and_gradient(function, parameters);
        return std::move(result.second);
    } else if constexpr (requires(Function& callable, const DualVector& values) {
                      { std::invoke(callable, values) } -> std::same_as<Dual<T>>;
                  }) {
        ++evaluations;
        auto result = autodiff_value_and_gradient(function, parameters);
        return std::move(result.second);
    } else {
        return numerical_gradient(function, parameters, options, evaluations);
    }
}

template <std::floating_point T>
std::vector<T> multiply(
    const Matrix<T>& matrix, const std::vector<T>& vector) {
    if (matrix.cols != vector.size())
        throw DimensionMismatchError("Matrix-vector dimensions do not match.");
    std::vector<T> result(matrix.rows);
    for (std::size_t i = 0; i < matrix.rows; ++i)
        for (std::size_t j = 0; j < matrix.cols; ++j)
            result[i] += matrix(i, j) * vector[j];
    return result;
}

template <std::floating_point T>
std::vector<T> jacobian_transpose_multiply(
    const Matrix<T>& jacobian, const std::vector<T>& vector) {
    if (jacobian.rows != vector.size())
        throw DimensionMismatchError("Jacobian-vector dimensions do not match.");
    std::vector<T> result(jacobian.cols);
    for (std::size_t j = 0; j < jacobian.cols; ++j)
        for (std::size_t i = 0; i < jacobian.rows; ++i)
            result[j] += jacobian(i, j) * vector[i];
    return result;
}

template <std::floating_point T>
T squared_cost(const std::vector<T>& residual) {
    const auto residual_norm = norm(residual);
    const auto cost = T{0.5} * residual_norm * residual_norm;
    if (!std::isfinite(cost))
        throw NumericalBreakdownError("Least-squares cost is not finite.");
    return cost;
}

}

template <typename ResidualFunction, std::floating_point T>
LeastSquaresResult<T> nonlinear_least_squares(
    ResidualFunction&& residual_function,
    const std::vector<T>& initial_parameters,
    OptimizationOptions<T> options = {}) {
    optimization_detail::validate_options(options);
    if (initial_parameters.empty())
        throw DimensionMismatchError("Optimization parameter vector must not be empty.");
    optimization_detail::validate_vector(
        initial_parameters, "Initial parameters contain a non-finite value.");

    std::size_t evaluations = 0;
    auto&& function = residual_function;
    auto parameters = initial_parameters;
    auto residual = optimization_detail::evaluate_residual(
        function, parameters, evaluations);
    auto residual_norm = optimization_detail::norm(residual);
    auto cost = optimization_detail::squared_cost(residual);
    if (residual_norm <= options.function_tolerance)
        return {parameters, residual, cost, residual_norm, T{0}, 0, evaluations};

    auto damping = std::max(
        options.initial_damping, std::numeric_limits<T>::epsilon());
    auto damping_growth = T{2};
    for (std::size_t iteration = 0;
         iteration < options.maximum_iterations; ++iteration) {
        const auto jacobian = optimization_detail::jacobian(
            function, parameters, residual, options, evaluations);
        const auto gradient =
            optimization_detail::jacobian_transpose_multiply(jacobian, residual);
        optimization_detail::validate_vector(
            gradient, "Least-squares gradient contains a non-finite value.");
        const auto gradient_norm = optimization_detail::norm(gradient);
        if (gradient_norm <= options.gradient_tolerance)
            return {parameters, residual, cost, residual_norm, gradient_norm,
                    iteration, evaluations};

        std::vector<T> column_scales(jacobian.cols, T{1});
        for (std::size_t j = 0; j < jacobian.cols; ++j) {
            auto column_norm = T{0};
            for (std::size_t i = 0; i < jacobian.rows; ++i)
                column_norm = std::hypot(column_norm, jacobian(i, j));
            if (column_norm > T{0})
                column_scales[j] = column_norm;
        }

        Matrix<T> augmented(jacobian.rows + jacobian.cols, jacobian.cols);
        Matrix<T> right_hand_side(jacobian.rows + jacobian.cols, 1);
        for (std::size_t i = 0; i < jacobian.rows; ++i) {
            right_hand_side(i, 0) = -residual[i];
            for (std::size_t j = 0; j < jacobian.cols; ++j)
                augmented(i, j) = jacobian(i, j);
        }
        const auto damping_scale = std::sqrt(damping);
        for (std::size_t j = 0; j < jacobian.cols; ++j) {
            augmented(jacobian.rows + j, j) =
                damping_scale * column_scales[j];
            if (!std::isfinite(augmented(jacobian.rows + j, j)))
                throw NumericalBreakdownError("Levenberg-Marquardt damping is non-finite.");
        }

        const auto step_matrix = augmented.least_squares(right_hand_side);
        std::vector<T> step(jacobian.cols);
        for (std::size_t j = 0; j < step.size(); ++j)
            step[j] = step_matrix(j, 0);
        optimization_detail::validate_vector(
            step, "Levenberg-Marquardt step contains a non-finite value.");
        const auto step_norm = optimization_detail::norm(step);
        const auto parameter_norm = optimization_detail::norm(parameters);
        if (step_norm <= options.step_tolerance * (T{1} + parameter_norm))
            throw ConvergenceError("Levenberg-Marquardt stalled before convergence.");

        auto predicted_residual = optimization_detail::multiply(jacobian, step);
        for (std::size_t i = 0; i < predicted_residual.size(); ++i)
            predicted_residual[i] += residual[i];
        optimization_detail::validate_vector(
            predicted_residual, "Predicted residual contains a non-finite value.");
        const auto predicted_reduction =
            cost - optimization_detail::squared_cost(predicted_residual);
        if (!(predicted_reduction > T{0})) {
            damping *= damping_growth;
            damping_growth *= T{2};
            if (!std::isfinite(damping))
                throw ConvergenceError("Levenberg-Marquardt damping overflowed.");
            continue;
        }

        auto candidate_parameters = parameters;
        for (std::size_t i = 0; i < parameters.size(); ++i)
            candidate_parameters[i] += step[i];
        optimization_detail::validate_vector(
            candidate_parameters, "Candidate parameters are non-finite.");
        auto candidate_residual = optimization_detail::evaluate_residual(
            function, candidate_parameters, evaluations);
        if (candidate_residual.size() != residual.size())
            throw DimensionMismatchError("Residual function changed its output size.");
        const auto candidate_norm = optimization_detail::norm(candidate_residual);
        const auto candidate_cost =
            optimization_detail::squared_cost(candidate_residual);
        const auto reduction_ratio =
            (cost - candidate_cost) / predicted_reduction;
        if (!std::isfinite(reduction_ratio))
            throw NumericalBreakdownError("Levenberg-Marquardt reduction ratio is non-finite.");

        if (reduction_ratio > T{1e-4} && candidate_cost < cost) {
            parameters = std::move(candidate_parameters);
            residual = std::move(candidate_residual);
            residual_norm = candidate_norm;
            cost = candidate_cost;
            damping *= std::max(
                T{1} / T{3},
                T{1} - std::pow(T{2} * reduction_ratio - T{1}, T{3}));
            damping = std::max(damping, std::numeric_limits<T>::epsilon());
            damping_growth = T{2};

            if (residual_norm <= options.function_tolerance)
                return {parameters, residual, cost, residual_norm,
                        optimization_detail::norm(gradient), iteration + 1,
                        evaluations};
        } else {
            damping *= damping_growth;
            damping_growth *= T{2};
        }
        if (!std::isfinite(damping))
            throw ConvergenceError("Levenberg-Marquardt damping overflowed.");
    }
    throw ConvergenceError("Levenberg-Marquardt exceeded the maximum iteration count.");
}

template <typename Objective, std::floating_point T>
OptimizationResult<T> minimize_gradient_descent(
    Objective&& objective_function,
    const std::vector<T>& initial_parameters,
    OptimizationOptions<T> options = {}) {
    optimization_detail::validate_options(options);
    if (initial_parameters.empty())
        throw DimensionMismatchError("Optimization parameter vector must not be empty.");
    optimization_detail::validate_vector(
        initial_parameters, "Initial parameters contain a non-finite value.");

    std::size_t evaluations = 0;
    auto&& function = objective_function;
    auto parameters = initial_parameters;
    auto value = optimization_detail::evaluate_objective(
        function, parameters, evaluations);
    auto gradient = optimization_detail::gradient(
        function, parameters, options, evaluations);
    for (std::size_t iteration = 0;
         iteration < options.maximum_iterations; ++iteration) {
        const auto gradient_norm = optimization_detail::norm(gradient);
        if (gradient_norm <= options.gradient_tolerance)
            return {parameters, value, gradient_norm, iteration, evaluations};

        auto direction = gradient;
        for (auto& component : direction)
            component = -component;
        const auto slope = optimization_detail::dot(gradient, direction);
        auto step_length = T{1};
        bool accepted = false;
        std::vector<T> candidate_parameters;
        T candidate_value{};
        for (std::size_t search = 0;
             search < options.maximum_line_search_steps; ++search) {
            candidate_parameters = parameters;
            for (std::size_t i = 0; i < parameters.size(); ++i)
                candidate_parameters[i] += step_length * direction[i];
            optimization_detail::validate_vector(
                candidate_parameters, "Candidate parameters are non-finite.");
            candidate_value = optimization_detail::evaluate_objective(
                function, candidate_parameters, evaluations);
            if (candidate_value <= value
                    + options.armijo_constant * step_length * slope) {
                accepted = true;
                break;
            }
            step_length *= options.line_search_contraction;
        }
        if (!accepted)
            throw ConvergenceError("Gradient descent line search failed.");

        auto candidate_gradient = optimization_detail::gradient(
            function, candidate_parameters, options, evaluations);
        const auto parameter_step = [&] {
            std::vector<T> difference(parameters.size());
            for (std::size_t i = 0; i < parameters.size(); ++i)
                difference[i] = candidate_parameters[i] - parameters[i];
            return optimization_detail::norm(difference);
        }();
        parameters = std::move(candidate_parameters);
        value = candidate_value;
        gradient = std::move(candidate_gradient);

        if (parameter_step <= options.step_tolerance
                              * (T{1} + optimization_detail::norm(parameters))) {
            throw ConvergenceError("Gradient descent stalled before convergence.");
        }
    }
    throw ConvergenceError("Gradient descent exceeded the maximum iteration count.");
}

template <typename Objective, std::floating_point T>
OptimizationResult<T> minimize_bfgs(
    Objective&& objective_function,
    const std::vector<T>& initial_parameters,
    OptimizationOptions<T> options = {}) {
    optimization_detail::validate_options(options);
    if (initial_parameters.empty())
        throw DimensionMismatchError("Optimization parameter vector must not be empty.");
    optimization_detail::validate_vector(
        initial_parameters, "Initial parameters contain a non-finite value.");

    std::size_t evaluations = 0;
    auto&& function = objective_function;
    auto parameters = initial_parameters;
    auto value = optimization_detail::evaluate_objective(
        function, parameters, evaluations);
    auto gradient = optimization_detail::gradient(
        function, parameters, options, evaluations);
    const auto dimension = parameters.size();
    std::vector<std::vector<T>> inverse_hessian(
        dimension, std::vector<T>(dimension));
    for (std::size_t i = 0; i < dimension; ++i)
        inverse_hessian[i][i] = T{1};

    for (std::size_t iteration = 0;
         iteration < options.maximum_iterations; ++iteration) {
        const auto gradient_norm = optimization_detail::norm(gradient);
        if (gradient_norm <= options.gradient_tolerance)
            return {parameters, value, gradient_norm, iteration, evaluations};

        std::vector<T> direction(dimension);
        for (std::size_t i = 0; i < dimension; ++i)
            for (std::size_t j = 0; j < dimension; ++j)
                direction[i] -= inverse_hessian[i][j] * gradient[j];
        optimization_detail::validate_vector(
            direction, "BFGS search direction is non-finite.");
        auto slope = optimization_detail::dot(gradient, direction);
        if (!(slope < T{0})) {
            inverse_hessian.assign(
                dimension, std::vector<T>(dimension, T{0}));
            for (std::size_t i = 0; i < dimension; ++i)
                inverse_hessian[i][i] = T{1};
            for (std::size_t i = 0; i < dimension; ++i)
                direction[i] = -gradient[i];
            slope = -optimization_detail::dot(gradient, gradient);
        }

        auto step_length = T{1};
        bool accepted = false;
        std::vector<T> candidate_parameters;
        T candidate_value{};
        for (std::size_t search = 0;
             search < options.maximum_line_search_steps; ++search) {
            candidate_parameters = parameters;
            for (std::size_t i = 0; i < dimension; ++i)
                candidate_parameters[i] += step_length * direction[i];
            optimization_detail::validate_vector(
                candidate_parameters, "Candidate parameters are non-finite.");
            candidate_value = optimization_detail::evaluate_objective(
                function, candidate_parameters, evaluations);
            if (candidate_value <= value
                    + options.armijo_constant * step_length * slope) {
                accepted = true;
                break;
            }
            step_length *= options.line_search_contraction;
        }
        if (!accepted)
            throw ConvergenceError("BFGS line search failed.");

        auto candidate_gradient = optimization_detail::gradient(
            function, candidate_parameters, options, evaluations);
        std::vector<T> displacement(dimension);
        std::vector<T> gradient_change(dimension);
        for (std::size_t i = 0; i < dimension; ++i) {
            displacement[i] = candidate_parameters[i] - parameters[i];
            gradient_change[i] = candidate_gradient[i] - gradient[i];
        }
        const auto curvature = optimization_detail::dot(
            displacement, gradient_change);
        const auto curvature_threshold =
            std::numeric_limits<T>::epsilon()
            * optimization_detail::norm(displacement)
            * optimization_detail::norm(gradient_change);
        if (curvature > curvature_threshold) {
            std::vector<T> hessian_gradient(dimension);
            for (std::size_t i = 0; i < dimension; ++i)
                for (std::size_t j = 0; j < dimension; ++j)
                    hessian_gradient[i] +=
                        inverse_hessian[i][j] * gradient_change[j];
            const auto update_scale =
                (T{1} + optimization_detail::dot(gradient_change, hessian_gradient)
                    / curvature) / curvature;
            for (std::size_t i = 0; i < dimension; ++i) {
                for (std::size_t j = 0; j < dimension; ++j) {
                    inverse_hessian[i][j] +=
                        update_scale * displacement[i] * displacement[j]
                        - (displacement[i] * hessian_gradient[j]
                           + hessian_gradient[i] * displacement[j]) / curvature;
                }
            }
        }

        const auto step_norm = optimization_detail::norm(displacement);
        parameters = std::move(candidate_parameters);
        value = candidate_value;
        gradient = std::move(candidate_gradient);
        const auto updated_gradient_norm = optimization_detail::norm(gradient);
        if (updated_gradient_norm <= options.gradient_tolerance)
            return {parameters, value, updated_gradient_norm,
                    iteration + 1, evaluations};
        if (step_norm <= options.step_tolerance
                            * (T{1} + optimization_detail::norm(parameters))) {
            throw ConvergenceError("BFGS stalled before convergence.");
        }
    }
    throw ConvergenceError("BFGS exceeded the maximum iteration count.");
}

template <typename ResidualFunction, std::floating_point T>
RootResult<T> solve_root(
    ResidualFunction&& residual_function,
    const std::vector<T>& initial_guess,
    OptimizationOptions<T> options = {}) {
    optimization_detail::validate_options(options);
    if (initial_guess.empty())
        throw DimensionMismatchError("Root-finding guess must not be empty.");
    optimization_detail::validate_vector(
        initial_guess, "Root-finding guess contains a non-finite value.");

    std::size_t evaluations = 0;
    auto&& function = residual_function;
    auto root = initial_guess;
    auto residual = optimization_detail::evaluate_residual(
        function, root, evaluations);
    if (residual.size() != root.size())
        throw DimensionMismatchError("Newton root solving requires a square system.");
    auto residual_norm = optimization_detail::norm(residual);
    if (residual_norm <= options.function_tolerance)
        return {root, residual, residual_norm, 0, evaluations};

    for (std::size_t iteration = 0;
         iteration < options.maximum_iterations; ++iteration) {
        const auto jacobian = optimization_detail::jacobian(
            function, root, residual, options, evaluations);
        Matrix<T> right_hand_side(root.size(), 1);
        for (std::size_t i = 0; i < root.size(); ++i)
            right_hand_side(i, 0) = -residual[i];
        const auto newton_step = jacobian.solve(right_hand_side);
        std::vector<T> direction(root.size());
        for (std::size_t i = 0; i < root.size(); ++i)
            direction[i] = newton_step(i, 0);
        optimization_detail::validate_vector(
            direction, "Newton step contains a non-finite value.");

        const auto current_cost = optimization_detail::squared_cost(residual);
        const auto slope = -T{2} * current_cost;
        auto step_length = T{1};
        bool accepted = false;
        std::vector<T> candidate_root;
        std::vector<T> candidate_residual;
        T candidate_norm{};
        for (std::size_t search = 0;
             search < options.maximum_line_search_steps; ++search) {
            candidate_root = root;
            for (std::size_t i = 0; i < root.size(); ++i)
                candidate_root[i] += step_length * direction[i];
            optimization_detail::validate_vector(
                candidate_root, "Candidate root is non-finite.");
            candidate_residual = optimization_detail::evaluate_residual(
                function, candidate_root, evaluations);
            if (candidate_residual.size() != residual.size())
                throw DimensionMismatchError("Root function changed its output size.");
            candidate_norm = optimization_detail::norm(candidate_residual);
            const auto candidate_cost =
                optimization_detail::squared_cost(candidate_residual);
            if (candidate_cost <= current_cost
                    + options.armijo_constant * step_length * slope) {
                accepted = true;
                break;
            }
            step_length *= options.line_search_contraction;
        }
        if (!accepted)
            throw ConvergenceError("Newton root-finding line search failed.");

        root = std::move(candidate_root);
        residual = std::move(candidate_residual);
        residual_norm = candidate_norm;
        if (residual_norm <= options.function_tolerance)
            return {root, residual, residual_norm, iteration + 1, evaluations};
        if (step_length * optimization_detail::norm(direction)
            <= options.step_tolerance
                * (T{1} + optimization_detail::norm(root)))
            throw ConvergenceError("Newton root finding stalled before convergence.");
    }
    throw ConvergenceError("Newton root finding exceeded the maximum iteration count.");
}

template <typename Function, std::floating_point T>
ScalarRootResult<T> bisect_root(
    Function&& function,
    T lower,
    T upper,
    RootOptions<T> options = {}) {
    optimization_detail::validate_root_options(options);
    if (!std::isfinite(lower) || !std::isfinite(upper))
        throw NonFiniteError("Root-finding interval must be finite.");
    if (!(lower < upper))
        throw HappaError("Bisection interval must have increasing endpoints.");

    auto&& callable = function;
    std::size_t evaluations = 0;
    const auto evaluate = [&](T x) {
        ++evaluations;
        const auto value = std::invoke(callable, x);
        if (!std::isfinite(value))
            throw NonFiniteError("Root function returned a non-finite value.");
        return value;
    };

    auto lower_value = evaluate(lower);
    if (std::abs(lower_value) <= options.function_tolerance)
        return {lower, lower_value, 0, evaluations};
    auto upper_value = evaluate(upper);
    if (std::abs(upper_value) <= options.function_tolerance)
        return {upper, upper_value, 0, evaluations};
    if ((lower_value < T{0} && upper_value < T{0})
        || (lower_value > T{0} && upper_value > T{0}))
        throw HappaError("Bisection interval does not bracket a root.");

    for (std::size_t iteration = 0;
         iteration < options.maximum_iterations; ++iteration) {
        const auto midpoint = std::midpoint(lower, upper);
        if (midpoint == lower || midpoint == upper) {
            const auto root = std::abs(lower_value) < std::abs(upper_value)
                ? lower : upper;
            const auto value = std::abs(lower_value) < std::abs(upper_value)
                ? lower_value : upper_value;
            return {root, value, iteration, evaluations};
        }
        const auto midpoint_value = evaluate(midpoint);
        if (std::abs(midpoint_value) <= options.function_tolerance)
            return {midpoint, midpoint_value, iteration + 1, evaluations};
        if (std::abs(upper - lower)
            <= options.interval_tolerance * std::max(T{1}, std::abs(midpoint)))
            return {midpoint, midpoint_value, iteration + 1, evaluations};

        if ((lower_value < T{0} && midpoint_value > T{0})
            || (lower_value > T{0} && midpoint_value < T{0})) {
            upper = midpoint;
            upper_value = midpoint_value;
        } else {
            lower = midpoint;
            lower_value = midpoint_value;
        }
    }
    throw ConvergenceError("Bisection exceeded the maximum iteration count.");
}

}
