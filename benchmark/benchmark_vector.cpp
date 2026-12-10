#include <benchmark/benchmark.h>
#include "Happa/Vector.hpp"
#include <cstddef>

namespace {

using Vector = happa::Vector<double>;

Vector make_vector(std::size_t size, std::size_t offset) {
    Vector result(size);
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = static_cast<double>((i * 17 + offset) % 101) - 50.0;
    }
    return result;
}

void BM_VectorExpression(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto a = make_vector(size, 3.0);
    const auto b = make_vector(size, 11.0);
    Vector output(size);
    for (auto _ : state) {
        output = a * 1.25 + b * 0.75;
        benchmark::DoNotOptimize(output[0]);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(size * 3 * sizeof(double)));
}

void BM_VectorFusedLoop(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto a = make_vector(size, 3.0);
    const auto b = make_vector(size, 11.0);
    Vector output(size);
    for (auto _ : state) {
        for (std::size_t i = 0; i < size; ++i) {
            output[i] = a[i] * 1.25 + b[i] * 0.75;
        }
        benchmark::DoNotOptimize(output[0]);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(size * 3 * sizeof(double)));
}

void BM_VectorTwoPass(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto a = make_vector(size, 3.0);
    const auto b = make_vector(size, 11.0);
    Vector temporary(size);
    Vector output(size);
    for (auto _ : state) {
        temporary = a * 1.25;
        output = temporary + b * 0.75;
        benchmark::DoNotOptimize(output[0]);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
    state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(size * 5 * sizeof(double)));
}

void BM_VectorDot(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto a = make_vector(size, 3.0);
    const auto b = make_vector(size, 11.0);
    for (auto _ : state) {
        benchmark::DoNotOptimize(a.dot(b));
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

void BM_VectorNormalize(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto value = make_vector(size, 7.0);
    for (auto _ : state) {
        benchmark::DoNotOptimize(value.normalized());
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size));
}

BENCHMARK(BM_VectorExpression)->Arg(1024)->Arg(16384)->Arg(262144)->Arg(1048576);
BENCHMARK(BM_VectorFusedLoop)->Arg(1024)->Arg(16384)->Arg(262144)->Arg(1048576);
BENCHMARK(BM_VectorTwoPass)->Arg(1024)->Arg(16384)->Arg(262144)->Arg(1048576);
BENCHMARK(BM_VectorDot)->Arg(1024)->Arg(16384)->Arg(262144)->Arg(1048576);
BENCHMARK(BM_VectorNormalize)->Arg(1024)->Arg(16384)->Arg(262144)->Arg(1048576);

}

BENCHMARK_MAIN();
