#pragma once

#include "Happa/Optimization.hpp"

#include <cassert>
#include <cmath>
#include <vector>

namespace happa::test {

inline void test_optimization() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-7) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    OptimizationOptions<double> options;
    options.gradient_tolerance = 1e-9;
    options.function_tolerance = 1e-10;
    const auto nonlinear_fit = nonlinear_least_squares(
        [](const std::vector<double>& parameters) {
            return std::vector<double>{parameters[0] * parameters[0] - 2.0};
        },
        std::vector<double>{1.0}, options);
    assert(near(nonlinear_fit.parameters[0], std::sqrt(2.0)));
    assert(nonlinear_fit.residual_norm < 1e-9);
    assert(nonlinear_fit.function_evaluations > nonlinear_fit.iterations);

    const auto linear_fit = nonlinear_least_squares(
        [](const std::vector<double>& parameters) {
            return std::vector<double>{
                parameters[0] - 1.0,
                parameters[0] + parameters[1] - 3.0,
                parameters[0] + 2.0 * parameters[1] - 5.0
            };
        },
        std::vector<double>{0.0, 0.0}, options);
    assert(near(linear_fit.parameters[0], 1.0));
    assert(near(linear_fit.parameters[1], 2.0));
    assert(linear_fit.residual_norm < 1e-8);

    const auto objective = [](const std::vector<double>& parameters) {
        const auto first = parameters[0] - 3.0;
        const auto second = parameters[1] + 2.0;
        return first * first + 4.0 * second * second;
    };
    const auto bfgs = minimize_bfgs(
        objective, std::vector<double>{0.0, 0.0}, options);
    assert(near(bfgs.parameters[0], 3.0));
    assert(near(bfgs.parameters[1], -2.0));
    assert(bfgs.objective < 1e-10);

    const auto rosenbrock = minimize_bfgs(
        [](const std::vector<double>& parameters) {
            const auto first = 1.0 - parameters[0];
            const auto second = parameters[1] - parameters[0] * parameters[0];
            return first * first + 100.0 * second * second;
        },
        std::vector<double>{-1.2, 1.0});
    assert(near(rosenbrock.parameters[0], 1.0, 1e-5));
    assert(near(rosenbrock.parameters[1], 1.0, 1e-5));
    assert(rosenbrock.objective < 1e-10);

    auto gradient_options = options;
    gradient_options.maximum_iterations = 1000;
    const auto gradient_descent = minimize_gradient_descent(
        objective, std::vector<double>{0.0, 0.0}, gradient_options);
    assert(near(gradient_descent.parameters[0], 3.0, 1e-5));
    assert(near(gradient_descent.parameters[1], -2.0, 1e-5));

    const auto newton_root = solve_root(
        [](const std::vector<double>& values) {
            return std::vector<double>{values[0] * values[0] - 2.0};
        },
        std::vector<double>{1.0}, options);
    assert(near(newton_root.root[0], std::sqrt(2.0)));
    assert(newton_root.residual_norm < 1e-9);

    const auto system_root = solve_root(
        [](const std::vector<double>& values) {
            return std::vector<double>{
                values[0] * values[0] + values[1] * values[1] - 1.0,
                values[0] - values[1]
            };
        },
        std::vector<double>{0.8, 0.5}, options);
    assert(near(system_root.root[0], std::sqrt(0.5)));
    assert(near(system_root.root[1], std::sqrt(0.5)));

    const auto bisected = bisect_root(
        [](double value) { return value * value - 2.0; },
        0.0, 2.0);
    assert(near(bisected.root, std::sqrt(2.0)));
    assert(std::abs(bisected.value) < 1e-12);

    const auto float_fit = nonlinear_least_squares(
        [](const std::vector<float>& parameters) {
            return std::vector<float>{parameters[0] * parameters[0] - 2.0F};
        },
        std::vector<float>{1.0F});
    assert(std::abs(float_fit.parameters[0] - std::sqrt(2.0F)) < 1e-3F);

    bool rejected_unbracketed_root = false;
    try {
        static_cast<void>(bisect_root(
            [](double value) { return value * value + 1.0; },
            0.0, 2.0));
    } catch (const HappaError&) {
        rejected_unbracketed_root = true;
    }
    assert(rejected_unbracketed_root);

    bool rejected_nonsquare_newton_system = false;
    try {
        static_cast<void>(solve_root(
            [](const std::vector<double>& values) {
                return std::vector<double>{values[0], values[0] + 1.0};
            },
            std::vector<double>{0.0}));
    } catch (const DimensionMismatchError&) {
        rejected_nonsquare_newton_system = true;
    }
    assert(rejected_nonsquare_newton_system);
}

}
