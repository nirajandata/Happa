#pragma once

#include "Happa/AutomaticDifferentiation.hpp"
#include "Happa/Optimization.hpp"

#include <cassert>
#include <cmath>
#include <numbers>
#include <vector>

namespace happa::test {

inline void test_automatic_differentiation() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-10) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    const std::vector<double> inputs{0.4, -0.7};
    const auto [value, gradient] = autodiff_value_and_gradient(
        [](const auto& x) {
            using happa::exp;
            using happa::sin;
            return sin(x[0]) * exp(x[1]) + x[0] * x[0] / 3.0;
        },
        inputs);
    const auto expected_value =
        std::sin(inputs[0]) * std::exp(inputs[1]) + inputs[0] * inputs[0] / 3.0;
    const std::vector<double> expected_gradient{
        std::cos(inputs[0]) * std::exp(inputs[1]) + 2.0 * inputs[0] / 3.0,
        std::sin(inputs[0]) * std::exp(inputs[1])
    };
    assert(near(value, expected_value));
    for (std::size_t i = 0; i < gradient.size(); ++i)
        assert(near(gradient[i], expected_gradient[i]));
    const auto [reverse_value, reverse_derivatives] =
        reverse_value_and_gradient(
            [](const auto& x) {
                using happa::exp;
                using happa::sin;
                return sin(x[0]) * exp(x[1]) + x[0] * x[0] / 3.0;
            },
            inputs);
    assert(near(reverse_value, value));
    for (std::size_t i = 0; i < reverse_derivatives.size(); ++i) {
        assert(near(reverse_derivatives[i], expected_gradient[i]));
        assert(near(reverse_derivatives[i], gradient[i]));
    }
    const auto reverse_derivatives_only = reverse_gradient(
        [](const auto& x) { return x[0] * x[1] + 3.0 * x[0]; },
        inputs);
    assert(near(reverse_derivatives_only[0], inputs[1] + 3.0));
    assert(near(reverse_derivatives_only[1], inputs[0]));
    const auto reverse_jacobian_result = reverse_jacobian(
        [](const auto& x) {
            using happa::pow;
            using happa::tanh;
            return std::vector{
                pow(x[0], 2.0) + x[1],
                tanh(x[0] * x[1])
            };
        },
        inputs);
    assert(reverse_jacobian_result.rows == 2);
    assert(reverse_jacobian_result.cols == 2);
    assert(near(reverse_jacobian_result(0, 0), 2.0 * inputs[0]));
    assert(near(reverse_jacobian_result(0, 1), 1.0));
    const auto reverse_tanh = std::tanh(inputs[0] * inputs[1]);
    assert(near(
        reverse_jacobian_result(1, 0),
        inputs[1] * (1.0 - reverse_tanh * reverse_tanh)));
    assert(near(
        reverse_jacobian_result(1, 1),
        inputs[0] * (1.0 - reverse_tanh * reverse_tanh)));

    ReverseTape<double> direct_tape;
    const auto direct_x = direct_tape.variable(3.0);
    const auto direct_y = direct_tape.variable(4.0);
    const auto direct_output = direct_x * direct_x + 3.0 * direct_y;
    const auto direct_gradient =
        direct_tape.gradient(direct_output, {direct_x, direct_y});
    assert(near(direct_output.value(), 21.0));
    assert(near(direct_gradient[0], 6.0));
    assert(near(direct_gradient[1], 3.0));

    ReverseTape<double> first_tape;
    ReverseTape<double> second_tape;
    const auto first_variable = first_tape.variable(1.0);
    const auto second_variable = second_tape.variable(2.0);
    bool rejected_cross_tape_operation = false;
    try {
        static_cast<void>(first_variable + second_variable);
    } catch (const HappaError&) {
        rejected_cross_tape_operation = true;
    }
    assert(rejected_cross_tape_operation);

    const auto product_gradient = autodiff_gradient(
        [](const auto& x) { return x[0] * x[1] + 3 * x[0]; },
        inputs);
    assert(near(product_gradient[0], inputs[1] + 3.0));
    assert(near(product_gradient[1], inputs[0]));

    auto compound = Dual<double>::variable(2.0, 0, 1);
    compound += 3;
    compound *= 2.0;
    assert(near(compound.value, 10.0));
    assert(near(compound.derivatives[0], 2.0));

    const auto jacobian = autodiff_jacobian(
        [](const auto& x) {
            using happa::cos;
            using happa::pow;
            using happa::tanh;
            return std::vector{
                pow(x[0], 2.0) + x[1],
                tanh(x[0] * x[1]),
                cos(x[0]) - x[1] / 2.0
            };
        },
        inputs);
    assert(jacobian.rows == 3 && jacobian.cols == 2);
    assert(near(jacobian(0, 0), 2.0 * inputs[0]));
    assert(near(jacobian(0, 1), 1.0));
    const auto tanh_value = std::tanh(inputs[0] * inputs[1]);
    assert(near(jacobian(1, 0),
                inputs[1] * (1.0 - tanh_value * tanh_value)));
    assert(near(jacobian(1, 1),
                inputs[0] * (1.0 - tanh_value * tanh_value)));
    assert(near(jacobian(2, 0), -std::sin(inputs[0])));
    assert(near(jacobian(2, 1), -0.5));

    const auto ad_bfgs = minimize_bfgs(
        [](const auto& x) {
            const auto first = x[0] - 3.0;
            const auto second = x[1] + 2.0;
            return first * first + 4.0 * second * second;
        },
        std::vector<double>{0.0, 0.0});
    assert(near(ad_bfgs.parameters[0], 3.0));
    assert(near(ad_bfgs.parameters[1], -2.0));
    assert(ad_bfgs.objective < 1e-12);
    const auto reverse_bfgs = minimize_bfgs(
        [](const auto& x) {
            const auto first = x[0] - 3.0;
            const auto second = x[1] + 2.0;
            return first * first + 4.0 * second * second;
        },
        std::vector<double>{0.0, 0.0});
    assert(near(reverse_bfgs.parameters[0], 3.0));
    assert(near(reverse_bfgs.parameters[1], -2.0));
    assert(reverse_bfgs.objective < 1e-12);
    const auto ad_descent = minimize_gradient_descent(
        [](const auto& x) {
            const auto first = x[0] - 3.0;
            const auto second = x[1] + 2.0;
            return first * first + 4.0 * second * second;
        },
        std::vector<double>{0.0, 0.0});
    assert(near(ad_descent.parameters[0], 3.0, 1e-5));
    assert(near(ad_descent.parameters[1], -2.0, 1e-5));

    const auto ad_fit = nonlinear_least_squares(
        [](const auto& x) {
            return std::vector{
                x[0] * x[0] - 2.0,
                x[0] + x[1] - 3.0
            };
        },
        std::vector<double>{1.0, 1.0});
    assert(near(ad_fit.parameters[0], std::sqrt(2.0), 1e-7));
    assert(near(ad_fit.parameters[1], 3.0 - std::sqrt(2.0), 1e-7));
    assert(ad_fit.residual_norm < 1e-7);
    const auto reverse_fit = nonlinear_least_squares(
        [](const auto& x) {
            return std::vector{
                x[0] * x[0] - 2.0,
                x[0] + x[1] - 3.0
            };
        },
        std::vector<double>{1.0, 1.0});
    assert(near(reverse_fit.parameters[0], std::sqrt(2.0), 1e-7));
    assert(near(reverse_fit.parameters[1], 3.0 - std::sqrt(2.0), 1e-7));
    assert(reverse_fit.residual_norm < 1e-7);

    const auto ad_root = solve_root(
        [](const auto& x) {
            return std::vector{x[0] * x[0] + x[1] * x[1] - 1.0,
                               x[0] - x[1]};
        },
        std::vector<double>{0.8, 0.5});
    assert(near(ad_root.root[0], std::sqrt(0.5), 1e-7));
    assert(near(ad_root.root[1], std::sqrt(0.5), 1e-7));
}

}
