#include "Happa/Ode.hpp"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <vector>

static void BM_RK45(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const happa::OdeState<double> initial_state(dimension, 1.0);
    const auto derivative = [](double, const happa::OdeState<double>& values) {
        auto result = values;
        for (auto& value : result)
            value *= -0.1;
        return result;
    };

    for (auto _ : state) {
        const auto solution =
            happa::integrate_rk45(derivative, 0.0, initial_state, 10.0);
        benchmark::DoNotOptimize(solution.states.back().data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_Rosenbrock23_StiffDecay(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const happa::OdeState<double> initial_state(dimension, 1.0);
    const auto derivative = [](double, const happa::OdeState<double>& values) {
        auto result = values;
        for (auto& value : result)
            value *= -1000.0;
        return result;
    };
    happa::OdeOptions<double> options;
    options.initial_step = 0.01;

    for (auto _ : state) {
        const auto solution = happa::integrate_rosenbrock23(
            derivative, 0.0, initial_state, 1.0, options);
        benchmark::DoNotOptimize(solution.states.back().data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

BENCHMARK(BM_RK45)->RangeMultiplier(4)->Range(1, 256);
BENCHMARK(BM_Rosenbrock23_StiffDecay)->RangeMultiplier(4)->Range(1, 16);
