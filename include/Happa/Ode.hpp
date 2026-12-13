#pragma once

#include "Happa/Error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace happa {

template <std::floating_point T>
using OdeState = std::vector<T>;

template <std::floating_point T>
struct OdeOptions {
    T relative_tolerance{static_cast<T>(1e-6)};
    T absolute_tolerance{static_cast<T>(1e-9)};
    T initial_step{0};
    T minimum_step{0};
    T maximum_step{std::numeric_limits<T>::max()};
    T safety_factor{static_cast<T>(0.9)};
    std::size_t maximum_steps{100000};
};

template <std::floating_point T>
struct OdeEvent {
    std::function<T(T, const OdeState<T>&)> function;
    int direction{0};
    bool terminal{false};
};

template <std::floating_point T>
struct OdeEventOccurrence {
    std::size_t event_index{};
    T time{};
    OdeState<T> state;
};

template <std::floating_point T>
struct OdeDenseSegment {
    T t0{};
    T t1{};
    T step{};
    OdeState<T> initial_state;
    std::vector<std::array<T, 4>> coefficients;

    OdeState<T> evaluate(T time) const {
        if (!std::isfinite(time))
            throw NonFiniteError("Dense-output time must be finite.");
        const auto lower = std::min(t0, t1);
        const auto upper = std::max(t0, t1);
        if (time < lower || time > upper)
            throw HappaError("Dense-output time is outside this integration segment.");

        const auto theta = (time - t0) / step;
        OdeState<T> state(initial_state.size());
        for (std::size_t i = 0; i < state.size(); ++i) {
            const auto& q = coefficients[i];
            state[i] = initial_state[i] + step * theta
                     * (q[0] + theta * (q[1] + theta * (q[2] + theta * q[3])));
        }
        return state;
    }
};

template <std::floating_point T>
struct OdeSolution {
    std::vector<T> times;
    std::vector<OdeState<T>> states;
    std::vector<OdeDenseSegment<T>> dense_segments;
    std::vector<OdeEventOccurrence<T>> events;
    bool terminated_by_event{false};

    OdeState<T> evaluate(T time) const {
        if (times.empty() || states.empty())
            throw HappaError("ODE solution contains no states.");
        if (!std::isfinite(time))
            throw NonFiniteError("Dense-output time must be finite.");

        const auto start = times.front();
        const auto finish = times.back();
        const auto lower = std::min(start, finish);
        const auto upper = std::max(start, finish);
        if (time < lower || time > upper)
            throw HappaError("Dense-output time is outside the solution interval.");
        if (time == start)
            return states.front();
        if (time == finish)
            return states.back();
        if (dense_segments.empty())
            throw HappaError("ODE solution has no dense-output segment for this time.");

        const bool forward = finish >= start;
        const auto segment = std::lower_bound(
            dense_segments.begin(), dense_segments.end(), time,
            [forward](const OdeDenseSegment<T>& candidate, T value) {
                return forward ? candidate.t1 < value : candidate.t1 > value;
            });
        if (segment == dense_segments.end())
            throw HappaError("Dense-output segment could not be found.");
        return segment->evaluate(time);
    }
};

namespace ode_detail {

template <std::floating_point T>
void validate_state(const OdeState<T>& state) {
    for (const auto value : state) {
        if (!std::isfinite(value))
            throw NonFiniteError("ODE state contains a non-finite value.");
    }
}

template <std::floating_point T>
void validate_options(const OdeOptions<T>& options) {
    if (!std::isfinite(options.relative_tolerance)
        || options.relative_tolerance <= T{0}
        || !std::isfinite(options.absolute_tolerance)
        || options.absolute_tolerance <= T{0})
        throw HappaError("ODE tolerances must be finite and positive.");
    if (!std::isfinite(options.initial_step) || options.initial_step < T{0}
        || !std::isfinite(options.minimum_step) || options.minimum_step < T{0}
        || !std::isfinite(options.maximum_step) || options.maximum_step <= T{0})
        throw HappaError("ODE step bounds must be finite and non-negative.");
    if (options.minimum_step > options.maximum_step)
        throw HappaError("ODE minimum step cannot exceed the maximum step.");
    if (!std::isfinite(options.safety_factor)
        || options.safety_factor <= T{0}
        || options.safety_factor > T{1})
        throw HappaError("ODE safety factor must be in (0, 1].");
    if (options.maximum_steps == 0)
        throw HappaError("ODE maximum step count must be positive.");
}

template <std::floating_point T>
T event_value(const OdeEvent<T>& event, T time, const OdeState<T>& state) {
    const auto value = event.function(time, state);
    if (!std::isfinite(value))
        throw NonFiniteError("ODE event function returned a non-finite value.");
    return value;
}

template <std::floating_point T>
OdeDenseSegment<T> make_dense_segment(
    T t0,
    T t1,
    T step,
    const OdeState<T>& initial_state,
    const std::array<OdeState<T>, 7>& stages) {
    constexpr std::array<std::array<long double, 4>, 7> dense_coefficients{{
        {1.0L, -8048581381.0L / 2820520608.0L,
         8663915743.0L / 2820520608.0L,
         -12715105075.0L / 11282082432.0L},
        {0.0L, 0.0L, 0.0L, 0.0L},
        {0.0L, 131558114200.0L / 32700410799.0L,
         -68118460800.0L / 10900136933.0L,
         87487479700.0L / 32700410799.0L},
        {0.0L, -1754552775.0L / 470086768.0L,
         14199869525.0L / 1410260304.0L,
         -10690763975.0L / 1880347072.0L},
        {0.0L, 127303824393.0L / 49829197408.0L,
         -318862633887.0L / 49829197408.0L,
         701980252875.0L / 199316789632.0L},
        {0.0L, -282668133.0L / 205662961.0L,
         2019193451.0L / 616988883.0L,
         -1453857185.0L / 822651844.0L},
        {0.0L, 40617522.0L / 29380423.0L,
         -110615467.0L / 29380423.0L,
         69997945.0L / 29380423.0L}
    }};

    OdeDenseSegment<T> segment{
        .t0 = t0,
        .t1 = t1,
        .step = step,
        .initial_state = initial_state,
        .coefficients = std::vector<std::array<T, 4>>(initial_state.size())
    };
    for (std::size_t i = 0; i < initial_state.size(); ++i) {
        for (std::size_t power = 0; power < 4; ++power) {
            for (std::size_t stage = 0; stage < stages.size(); ++stage) {
                segment.coefficients[i][power] +=
                    stages[stage][i] * static_cast<T>(dense_coefficients[stage][power]);
            }
        }
    }
    return segment;
}

template <std::floating_point T>
T find_event_theta(
    const OdeEvent<T>& event,
    T initial_value,
    const OdeDenseSegment<T>& segment) {
    T lower = T{0};
    T upper = T{1};
    auto lower_value = initial_value;
    for (std::size_t iteration = 0; iteration < 100; ++iteration) {
        const auto middle = (lower + upper) / T{2};
        const auto time = segment.t0 + middle * segment.step;
        const auto state = segment.evaluate(time);
        const auto middle_value = event_value(event, time, state);
        if (middle_value == T{0}) {
            return middle;
        }
        if ((lower_value < T{0} && middle_value > T{0})
            || (lower_value > T{0} && middle_value < T{0})) {
            upper = middle;
        } else {
            lower = middle;
            lower_value = middle_value;
        }

        const auto time_tolerance = std::numeric_limits<T>::epsilon() * T{8}
            * std::max({T{1}, std::abs(segment.t0), std::abs(segment.t1)});
        if (std::abs((upper - lower) * segment.step) <= time_tolerance)
            break;
    }
    return (lower + upper) / T{2};
}

}

template <typename Derivative, std::floating_point T>
OdeSolution<T> integrate_rk45(
    Derivative&& derivative,
    T initial_time,
    const OdeState<T>& initial_state,
    T final_time,
    OdeOptions<T> options = {},
    std::vector<OdeEvent<T>> events = {}) {
    ode_detail::validate_options(options);
    if (!std::isfinite(initial_time) || !std::isfinite(final_time))
        throw NonFiniteError("ODE integration times must be finite.");
    if (initial_state.empty())
        throw DimensionMismatchError("ODE state must contain at least one value.");
    ode_detail::validate_state(initial_state);
    if (!std::isfinite(final_time - initial_time))
        throw HappaError("ODE integration interval exceeds the supported range.");

    for (const auto& event : events) {
        if (!event.function)
            throw HappaError("ODE event function must be callable.");
        if (event.direction < -1 || event.direction > 1)
            throw HappaError("ODE event direction must be -1, 0, or 1.");
    }

    OdeSolution<T> solution;
    solution.times.push_back(initial_time);
    solution.states.push_back(initial_state);

    auto evaluate_derivative = [&](T time, const OdeState<T>& state) {
        OdeState<T> result = std::invoke(derivative, time, state);
        if (result.size() != initial_state.size())
            throw DimensionMismatchError("ODE derivative size does not match the state size.");
        ode_detail::validate_state(result);
        return result;
    };

    std::vector<T> event_values(events.size());
    std::vector<bool> event_armed(events.size(), true);
    for (std::size_t i = 0; i < events.size(); ++i) {
        event_values[i] =
            ode_detail::event_value(events[i], initial_time, initial_state);
        if (event_values[i] == T{0}) {
            solution.events.push_back({i, initial_time, initial_state});
            event_armed[i] = false;
            if (events[i].terminal)
                solution.terminated_by_event = true;
        }
    }
    if (solution.terminated_by_event)
        return solution;
    if (initial_time == final_time)
        return solution;

    const auto interval = std::abs(final_time - initial_time);
    const auto time_direction = final_time > initial_time ? T{1} : T{-1};
    const auto minimum_step_at = [&](T current_time) {
        return options.minimum_step > T{0}
            ? options.minimum_step
            : std::abs(std::nextafter(current_time, final_time) - current_time)
                * T{10};
    };
    auto next_step_size = options.initial_step > T{0}
        ? options.initial_step
        : std::max(interval * static_cast<T>(0.01), minimum_step_at(initial_time));
    next_step_size = std::min({next_step_size, interval, options.maximum_step});

    constexpr std::array<T, 7> fifth_order_weights{
        T{35} / T{384}, T{0}, T{500} / T{1113}, T{125} / T{192},
        -T{2187} / T{6784}, T{11} / T{84}, T{0}
    };
    constexpr std::array<T, 7> fourth_order_weights{
        T{5179} / T{57600}, T{0}, T{7571} / T{16695}, T{393} / T{640},
        -T{92097} / T{339200}, T{187} / T{2100}, T{1} / T{40}
    };

    T time = initial_time;
    auto state = initial_state;
    auto derivative_at_time = evaluate_derivative(time, state);
    std::size_t attempted_steps = 0;
    while (time != final_time) {
        if (attempted_steps++ >= options.maximum_steps)
            throw ConvergenceError("ODE integration exceeded the maximum step count.");

        const auto remaining = std::abs(final_time - time);
        const auto minimum_step = minimum_step_at(time);
        const auto step_size = std::min({next_step_size, remaining,
                                         options.maximum_step});
        const auto step = time_direction * step_size;
        if (time + step == time)
            throw ConvergenceError("ODE step size cannot advance the integration time.");

        std::array<OdeState<T>, 7> stages;
        for (auto& stage : stages)
            stage.assign(state.size(), T{0});
        stages[0] = derivative_at_time;

        auto make_stage_state = [&](const std::array<T, 7>& weights) {
            auto stage_state = state;
            for (std::size_t i = 0; i < state.size(); ++i) {
                auto increment = T{0};
                for (std::size_t stage = 0; stage < weights.size(); ++stage)
                    increment += weights[stage] * stages[stage][i];
                stage_state[i] += step * increment;
            }
            ode_detail::validate_state(stage_state);
            return stage_state;
        };

        stages[1] = evaluate_derivative(
            time + step * (T{1} / T{5}),
            make_stage_state({T{1} / T{5}, T{0}, T{0}, T{0}, T{0}, T{0}, T{0}}));
        stages[2] = evaluate_derivative(
            time + step * (T{3} / T{10}),
            make_stage_state({T{3} / T{40}, T{9} / T{40}, T{0}, T{0},
                              T{0}, T{0}, T{0}}));
        stages[3] = evaluate_derivative(
            time + step * (T{4} / T{5}),
            make_stage_state({T{44} / T{45}, -T{56} / T{15}, T{32} / T{9},
                              T{0}, T{0}, T{0}, T{0}}));
        stages[4] = evaluate_derivative(
            time + step * (T{8} / T{9}),
            make_stage_state({T{19372} / T{6561}, -T{25360} / T{2187},
                              T{64448} / T{6561}, -T{212} / T{729},
                              T{0}, T{0}, T{0}}));
        stages[5] = evaluate_derivative(
            time + step,
            make_stage_state({T{9017} / T{3168}, -T{355} / T{33},
                              T{46732} / T{5247}, T{49} / T{176},
                              -T{5103} / T{18656}, T{0}, T{0}}));

        auto next_state = make_stage_state(fifth_order_weights);
        stages[6] = evaluate_derivative(time + step, next_state);

        auto error_norm = T{0};
        for (std::size_t i = 0; i < state.size(); ++i) {
            auto fourth_order_value = state[i];
            for (std::size_t stage = 0; stage < stages.size(); ++stage)
                fourth_order_value += step * fourth_order_weights[stage]
                                    * stages[stage][i];
            const auto scale = options.absolute_tolerance
                + options.relative_tolerance
                    * std::max(std::abs(state[i]), std::abs(next_state[i]));
            if (!std::isfinite(scale) || scale <= T{0})
                throw NumericalBreakdownError("ODE error scale is not finite and positive.");
            const auto scaled_error =
                std::abs(next_state[i] - fourth_order_value) / scale;
            error_norm = std::hypot(error_norm, scaled_error);
        }
        error_norm /= std::sqrt(static_cast<T>(state.size()));
        if (!std::isfinite(error_norm))
            throw NumericalBreakdownError("ODE error estimate is non-finite.");

        auto factor = error_norm == T{0}
            ? T{10}
            : options.safety_factor
                * std::pow(error_norm, static_cast<T>(-0.2));
        factor = std::clamp(factor, static_cast<T>(0.2), T{10});

        if (error_norm <= T{1}) {
            const auto next_time = step_size == remaining
                ? final_time : time + step;
            auto segment = ode_detail::make_dense_segment(
                time, next_time, step, state, stages);
            std::vector<T> next_event_values(events.size());
            std::vector<bool> crossed(events.size(), false);
            struct Root {
                std::size_t event_index;
                T theta;
                T time;
                OdeState<T> state;
            };
            std::vector<Root> roots;

            for (std::size_t i = 0; i < events.size(); ++i) {
                next_event_values[i] =
                    ode_detail::event_value(events[i], next_time, next_state);
                if (!event_armed[i]) {
                    if (next_event_values[i] != T{0})
                        event_armed[i] = true;
                    continue;
                }

                const auto initial_value = event_values[i];
                const auto final_value = next_event_values[i];
                const bool sign_change =
                    (initial_value < T{0} && final_value >= T{0})
                    || (initial_value > T{0} && final_value <= T{0});
                if (!sign_change)
                    continue;

                const auto crossing_direction =
                    final_value > initial_value ? 1 : -1;
                if (events[i].direction != 0
                    && events[i].direction != crossing_direction)
                    continue;

                const auto theta = ode_detail::find_event_theta(
                    events[i], initial_value, segment);
                const auto root_time = time + theta * step;
                roots.push_back({i, theta, root_time, segment.evaluate(root_time)});
                crossed[i] = true;
            }
            std::sort(roots.begin(), roots.end(),
                      [](const Root& lhs, const Root& rhs) {
                          return lhs.theta < rhs.theta;
                      });

            auto terminal_root = roots.end();
            for (auto root = roots.begin(); root != roots.end(); ++root) {
                if (events[root->event_index].terminal) {
                    terminal_root = root;
                    break;
                }
            }

            if (terminal_root != roots.end()) {
                const auto terminal_theta = terminal_root->theta;
                segment.t1 = terminal_root->time;
                solution.dense_segments.push_back(std::move(segment));
                const auto simultaneous_tolerance =
                    std::numeric_limits<T>::epsilon() * T{16};
                for (const auto& root : roots) {
                    if (root.theta > terminal_theta + simultaneous_tolerance)
                        break;
                    solution.events.push_back(
                        {root.event_index, root.time, root.state});
                }
                solution.times.push_back(terminal_root->time);
                solution.states.push_back(terminal_root->state);
                solution.terminated_by_event = true;
                return solution;
            }

            for (const auto& root : roots)
                solution.events.push_back({root.event_index, root.time, root.state});
            solution.dense_segments.push_back(std::move(segment));
            solution.times.push_back(next_time);
            solution.states.push_back(next_state);
            for (std::size_t i = 0; i < events.size(); ++i) {
                event_values[i] = next_event_values[i];
                if (crossed[i] && next_event_values[i] == T{0})
                    event_armed[i] = false;
            }
            time = next_time;
            state = std::move(next_state);
        } else if (step_size <= minimum_step) {
            throw ConvergenceError("ODE solver cannot satisfy tolerances at the minimum step.");
        }

        if (error_norm <= T{1}) {
            derivative_at_time = std::move(stages[6]);
        }
        next_step_size = std::min(
            std::max(step_size * factor, minimum_step_at(time)),
            options.maximum_step);
    }

    return solution;
}

}
