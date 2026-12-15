#include "Happa/Statistics.hpp"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <vector>

static void BM_Statistics(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    std::vector<double> values(size);
    for (std::size_t i = 0; i < size; ++i)
        values[i] = static_cast<double>((i * 17) % 101) / 7.0;

    for (auto _ : state) {
        const auto average = happa::mean(values);
        const auto sample_variance = happa::variance(values);
        const auto middle = happa::median(values);
        benchmark::DoNotOptimize(&average);
        benchmark::DoNotOptimize(&sample_variance);
        benchmark::DoNotOptimize(&middle);
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(size));
}

static void BM_RandomSampling(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const std::vector<std::uint64_t> population(size);
    happa::RandomGenerator generator(0x5eed);

    for (auto _ : state) {
        const auto sample =
            happa::sample_with_replacement(population, size, generator);
        benchmark::DoNotOptimize(sample.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(size));
}

BENCHMARK(BM_Statistics)->RangeMultiplier(4)->Range(256, 65536);
BENCHMARK(BM_RandomSampling)->RangeMultiplier(4)->Range(256, 65536);
