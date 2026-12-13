#include "Happa/Signal.hpp"

#include <benchmark/benchmark.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

static void BM_FFT(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    std::vector<std::complex<double>> input(size);
    for (std::size_t i = 0; i < size; ++i)
        input[i] = {static_cast<double>(i % 17), static_cast<double>(i % 11)};

    for (auto _ : state) {
        const auto output = happa::fft(input);
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

static void BM_RealFFT(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    std::vector<double> input(size);
    for (std::size_t i = 0; i < size; ++i)
        input[i] = static_cast<double>(i % 17);

    for (auto _ : state) {
        const auto output = happa::rfft(input);
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

static void BM_FFT2(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    std::vector<std::vector<std::complex<double>>> input(
        size, std::vector<std::complex<double>>(size));
    for (std::size_t i = 0; i < size; ++i)
        for (std::size_t j = 0; j < size; ++j)
            input[i][j] = {static_cast<double>((i + j) % 17), 0.0};

    for (auto _ : state) {
        const auto output = happa::fft2(input);
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(
        state.iterations() * static_cast<std::int64_t>(size * size));
}

static void BM_Convolution(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const std::vector<double> input(size, 1.0);
    const std::vector<double> kernel(31, 0.5);

    for (auto _ : state) {
        const auto output = happa::convolve(input, kernel);
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

BENCHMARK(BM_FFT)->RangeMultiplier(2)->Range(256, 65536);
BENCHMARK(BM_RealFFT)->RangeMultiplier(2)->Range(256, 65536);
BENCHMARK(BM_FFT2)->RangeMultiplier(2)->Range(16, 256);
BENCHMARK(BM_Convolution)->RangeMultiplier(2)->Range(256, 65536);
