#pragma once

#include "Happa/Ode.hpp"

#include <cassert>
#include <cmath>
#include <vector>

namespace happa::test {

inline void test_ode_solver() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-9) {
        return std::abs(lhs - rhs) <= tolerance;
    };
    const auto exponential = [](double, const OdeState<double>& state) {
        return OdeState<double>{state[0]};
    };

    OdeOptions<double> accurate_options;
    accurate_options.relative_tolerance = 1e-10;
    accurate_options.absolute_tolerance = 1e-12;
    accurate_options.initial_step = 0.1;
    const auto exponential_solution =
        integrate_rk45(exponential, 0.0, OdeState<double>{1.0}, 1.0,
                       accurate_options);
    assert(near(exponential_solution.states.back()[0], std::exp(1.0), 1e-9));
    assert(near(exponential_solution.evaluate(0.5)[0], std::exp(0.5), 1e-9));
    assert(near(exponential_solution.evaluate(1.0)[0],
                exponential_solution.states.back()[0]));

    OdeOptions<double> stiff_options;
    stiff_options.relative_tolerance = 1e-8;
    stiff_options.absolute_tolerance = 1e-10;
    stiff_options.initial_step = 0.05;
    const auto stiff_solution = integrate_rosenbrock23(
        [](double time, const OdeState<double>& state) {
            return OdeState<double>{
                -1000.0 * (state[0] - std::cos(time)) - std::sin(time)
            };
        },
        0.0, OdeState<double>{1.0}, 1.0, stiff_options);
    assert(near(stiff_solution.states.back()[0], std::cos(1.0), 2e-6));
    assert(near(stiff_solution.evaluate(0.5)[0], std::cos(0.5), 2e-5));

    const auto stiff_decay = integrate_rosenbrock23(
        [](double, const OdeState<double>& state) {
            return OdeState<double>{-1000.0 * state[0]};
        },
        0.0, OdeState<double>{1.0}, 1.0, stiff_options);
    assert(std::abs(stiff_decay.states.back()[0]) < 1e-9);
    assert(stiff_decay.times.size() < 1000);
    const auto autodiff_jacobian_decay = integrate_rosenbrock23(
        [](double, const auto& state) {
            return std::vector{-1000.0 * state[0]};
        },
        0.0, OdeState<double>{1.0}, 0.1, stiff_options);
    assert(std::abs(autodiff_jacobian_decay.states.back()[0]) < 1e-9);

    const auto time_dependent_solution = integrate_rk45(
        [](double time, const OdeState<double>&) {
            return OdeState<double>{time};
        },
        0.0, OdeState<double>{0.0}, 1.0);
    assert(near(time_dependent_solution.states.back()[0], 0.5));

    const auto constant_derivative = [](double, const OdeState<double>&) {
        return OdeState<double>{1.0};
    };
    OdeOptions<double> event_options;
    event_options.initial_step = 0.7;
    const OdeEvent<double> terminal_event{
        .function = [](double, const OdeState<double>& state) {
            return state[0] - 2.0;
        },
        .direction = 1,
        .terminal = true
    };
    const auto terminal_solution = integrate_rk45(
        constant_derivative, 0.0, OdeState<double>{0.0}, 5.0,
        event_options, {terminal_event});
    assert(terminal_solution.terminated_by_event);
    assert(terminal_solution.events.size() == 1);
    assert(terminal_solution.events.front().event_index == 0);
    assert(near(terminal_solution.events.front().time, 2.0));
    assert(near(terminal_solution.states.back()[0], 2.0));
    assert(near(terminal_solution.evaluate(1.25)[0], 1.25));
    assert(near(terminal_solution.evaluate(terminal_solution.times.back())[0], 2.0));

    const OdeEvent<double> nonterminal_event{
        .function = [](double, const OdeState<double>& state) {
            return state[0] - 1.0;
        },
        .direction = 1,
        .terminal = false
    };
    const auto continuing_solution = integrate_rk45(
        constant_derivative, 0.0, OdeState<double>{0.0}, 3.0,
        event_options, {nonterminal_event});
    assert(!continuing_solution.terminated_by_event);
    assert(continuing_solution.events.size() == 1);
    assert(near(continuing_solution.events.front().time, 1.0));
    assert(near(continuing_solution.states.back()[0], 3.0));

    const auto stiff_terminal_solution = integrate_rosenbrock23(
        constant_derivative, 0.0, OdeState<double>{0.0}, 5.0,
        event_options, {terminal_event});
    assert(stiff_terminal_solution.terminated_by_event);
    assert(stiff_terminal_solution.events.size() == 1);
    assert(near(stiff_terminal_solution.events.front().time, 2.0));
    assert(near(stiff_terminal_solution.evaluate(1.25)[0], 1.25));
    const auto stiff_backward_solution = integrate_rosenbrock23(
        constant_derivative, 1.0, OdeState<double>{1.0}, 0.0,
        event_options);
    assert(near(stiff_backward_solution.states.back()[0], 0.0));
    assert(near(stiff_backward_solution.evaluate(0.5)[0], 0.5));

    auto decreasing_event = nonterminal_event;
    decreasing_event.direction = -1;
    const auto direction_filtered_solution = integrate_rk45(
        constant_derivative, 0.0, OdeState<double>{0.0}, 3.0,
        event_options, {decreasing_event});
    assert(direction_filtered_solution.events.empty());

    const auto backward_solution = integrate_rk45(
        constant_derivative, 1.0, OdeState<double>{1.0}, 0.0,
        event_options);
    assert(near(backward_solution.states.back()[0], 0.0));
    assert(near(backward_solution.evaluate(0.5)[0], 0.5));
    auto backward_event = terminal_event;
    backward_event.function = [](double, const OdeState<double>& state) {
        return state[0] - 0.5;
    };
    backward_event.direction = -1;
    const auto backward_event_solution = integrate_rk45(
        constant_derivative, 1.0, OdeState<double>{1.0}, 0.0,
        event_options, {backward_event});
    assert(backward_event_solution.terminated_by_event);
    assert(near(backward_event_solution.events.front().time, 0.5));

    OdeOptions<float> float_options;
    float_options.relative_tolerance = 1e-5F;
    float_options.absolute_tolerance = 1e-6F;
    const auto float_solution = integrate_rk45(
        [](float, const OdeState<float>& state) {
            return OdeState<float>{state[0]};
        },
        0.0F, OdeState<float>{1.0F}, 1.0F, float_options);
    assert(std::abs(float_solution.states.back()[0] - std::exp(1.0F)) < 1e-4F);

    bool rejected_wrong_derivative_size = false;
    try {
        static_cast<void>(integrate_rk45(
            [](double, const OdeState<double>&) { return OdeState<double>{}; },
            0.0, OdeState<double>{1.0}, 1.0));
    } catch (const DimensionMismatchError&) {
        rejected_wrong_derivative_size = true;
    }
    assert(rejected_wrong_derivative_size);
    bool rejected_wrong_rosenbrock_derivative_size = false;
    try {
        static_cast<void>(integrate_rosenbrock23(
            [](double, const OdeState<double>&) { return OdeState<double>{}; },
            0.0, OdeState<double>{1.0}, 1.0));
    } catch (const DimensionMismatchError&) {
        rejected_wrong_rosenbrock_derivative_size = true;
    }
    assert(rejected_wrong_rosenbrock_derivative_size);
}

}
