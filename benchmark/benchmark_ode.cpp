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

BENCHMARK(BM_RK45)->RangeMultiplier(4)->Range(1, 256);
