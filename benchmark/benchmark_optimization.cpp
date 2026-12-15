#include "Happa/Optimization.hpp"

#include <benchmark/benchmark.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

static void BM_BFGS(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto objective = [](const std::vector<double>& parameters) {
        auto value = 0.0;
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto residual = parameters[i] - static_cast<double>(i + 1);
            value += residual * residual;
        }
        return value;
    };

    for (auto _ : state) {
        const auto result = happa::minimize_bfgs(objective, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_BFGS_AutoDiff(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto objective = []<class Values>(const Values& parameters)
        requires (std::same_as<typename Values::value_type, double>
                  || std::same_as<typename Values::value_type,
                                  happa::Dual<double>>) {
        using Value = typename Values::value_type;
        auto value = Value{0};
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto residual = parameters[i] - static_cast<Value>(i + 1);
            value += residual * residual;
        }
        return value;
    };

    for (auto _ : state) {
        const auto result = happa::minimize_bfgs(objective, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_BFGS_ReverseAutoDiff(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto objective = []<class Values>(const Values& parameters)
        requires (std::same_as<typename Values::value_type, double>
                  || std::same_as<typename Values::value_type,
                                  happa::Reverse<double>>) {
        using Value = typename Values::value_type;
        auto value = Value{0};
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto residual = parameters[i] - static_cast<Value>(i + 1);
            value += residual * residual;
        }
        return value;
    };

    for (auto _ : state) {
        const auto result = happa::minimize_bfgs(objective, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_LevenbergMarquardt(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto residual = [](const std::vector<double>& parameters) {
        std::vector<double> values(parameters.size());
        for (std::size_t i = 0; i < parameters.size(); ++i)
            values[i] = parameters[i] - static_cast<double>(i + 1);
        return values;
    };

    for (auto _ : state) {
        const auto result = happa::nonlinear_least_squares(residual, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_LevenbergMarquardt_AutoDiff(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto residual = []<class Values>(const Values& parameters)
        requires (std::same_as<typename Values::value_type, double>
                  || std::same_as<typename Values::value_type,
                                  happa::Dual<double>>) {
        using Value = typename Values::value_type;
        std::vector<Value> values(parameters.size());
        for (std::size_t i = 0; i < parameters.size(); ++i)
            values[i] = parameters[i] - static_cast<Value>(i + 1);
        return values;
    };

    for (auto _ : state) {
        const auto result = happa::nonlinear_least_squares(residual, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

static void BM_LevenbergMarquardt_ReverseAutoDiff(benchmark::State& state) {
    const auto dimension = static_cast<std::size_t>(state.range(0));
    const std::vector<double> initial(dimension, 0.0);
    const auto residual = []<class Values>(const Values& parameters)
        requires (std::same_as<typename Values::value_type, double>
                  || std::same_as<typename Values::value_type,
                                  happa::Reverse<double>>) {
        using Value = typename Values::value_type;
        std::vector<Value> values(parameters.size());
        for (std::size_t i = 0; i < parameters.size(); ++i)
            values[i] = parameters[i] - static_cast<Value>(i + 1);
        return values;
    };

    for (auto _ : state) {
        const auto result = happa::nonlinear_least_squares(residual, initial);
        benchmark::DoNotOptimize(result.parameters.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(dimension));
}

BENCHMARK(BM_BFGS)->RangeMultiplier(4)->Range(1, 64);
BENCHMARK(BM_BFGS_AutoDiff)->RangeMultiplier(4)->Range(1, 64);
BENCHMARK(BM_BFGS_ReverseAutoDiff)->RangeMultiplier(4)->Range(1, 64);
BENCHMARK(BM_LevenbergMarquardt)->RangeMultiplier(4)->Range(1, 64);
BENCHMARK(BM_LevenbergMarquardt_AutoDiff)->RangeMultiplier(4)->Range(1, 64);
BENCHMARK(BM_LevenbergMarquardt_ReverseAutoDiff)->RangeMultiplier(4)->Range(1, 64);
