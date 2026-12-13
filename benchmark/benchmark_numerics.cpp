#include <benchmark/benchmark.h>
#include "Happa/Matrix.hpp"
#include "Happa/SparseMatrix.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

using DenseMatrix = happa::Matrix<double>;
using SparseMatrix = happa::SparseMatrix<double>;

DenseMatrix make_dense_matrix(std::size_t size) {
    DenseMatrix matrix(size, size);
    for (std::size_t i = 0; i < size; ++i) {
        matrix(i, i) = 4.0;
        if (i + 1 < size) {
            matrix(i, i + 1) = -1.0;
            matrix(i + 1, i) = -1.0;
        }
        for (std::size_t j = i + 2; j < size; ++j) {
            const double value = static_cast<double>((i * 13 + j * 7) % 17) / 1000.0;
            matrix(i, j) = value;
            matrix(j, i) = value;
        }
    }
    return matrix;
}

SparseMatrix make_sparse_matrix(std::size_t size) {
    std::vector<SparseMatrix::Triplet> entries;
    entries.reserve(size * 3);
    for (std::size_t i = 0; i < size; ++i) {
        entries.push_back({i, i, 4.0});
        if (i > 0) entries.push_back({i, i - 1, -1.0});
        if (i + 1 < size) entries.push_back({i, i + 1, -1.0});
    }
    return SparseMatrix(size, size, std::move(entries));
}

void BM_MatrixQR(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto [q, r] = matrix.qr();
        benchmark::DoNotOptimize(q.data.data());
        benchmark::DoNotOptimize(r.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixCholesky(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto lower = matrix.cholesky();
        benchmark::DoNotOptimize(lower.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixQRParallel(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto [q, r] = matrix.qr_parallel();
        benchmark::DoNotOptimize(q.data.data());
        benchmark::DoNotOptimize(r.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixEigen(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto [values, vectors] = matrix.symmetric_eigen();
        benchmark::DoNotOptimize(values.data());
        benchmark::DoNotOptimize(vectors.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixSVD(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto [u, values, vt] = matrix.svd();
        benchmark::DoNotOptimize(u.data.data());
        benchmark::DoNotOptimize(values.data());
        benchmark::DoNotOptimize(vt.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixConditionNumber(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state)
        benchmark::DoNotOptimize(matrix.condition_number());
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixValidation(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        benchmark::DoNotOptimize(matrix.norm_frobenius());
        benchmark::DoNotOptimize(matrix.norm_1());
        benchmark::DoNotOptimize(matrix.norm_infinity());
        benchmark::DoNotOptimize(matrix.rank());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size));
}

void BM_MatrixPseudoinverse(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto pseudo = matrix.pseudoinverse();
        benchmark::DoNotOptimize(pseudo.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_MatrixExponential(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_dense_matrix(size);
    for (auto _ : state) {
        auto exponential = matrix.matrix_exponential();
        benchmark::DoNotOptimize(exponential.data.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(size * size * size));
}

void BM_SparseMatrixVector(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    const std::vector<double> vector(size, 1.0);
    for (auto _ : state) {
        auto result = matrix.multiply(vector);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

void BM_SparseMatrixMultiply(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    for (auto _ : state) {
        auto result = matrix * matrix;
        benchmark::DoNotOptimize(result.values().data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

void BM_SparseConjugateGradient(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    const std::vector<double> right_hand_side(size, 1.0);
    for (auto _ : state) {
        auto result = matrix.solve_conjugate_gradient(right_hand_side);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

void BM_SparsePreconditionedConjugateGradient(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    const std::vector<double> right_hand_side(size, 1.0);
    for (auto _ : state) {
        auto result = matrix.solve_preconditioned_conjugate_gradient(right_hand_side);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

void BM_SparseBiCGSTAB(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    const std::vector<double> right_hand_side(size, 1.0);
    for (auto _ : state) {
        auto result = matrix.solve_bicgstab(right_hand_side);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

void BM_SparseGMRES(benchmark::State& state) {
    const auto size = static_cast<std::size_t>(state.range(0));
    const auto matrix = make_sparse_matrix(size);
    const std::vector<double> right_hand_side(size, 1.0);
    for (auto _ : state) {
        auto result = matrix.solve_gmres(right_hand_side);
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(matrix.nnz()));
}

BENCHMARK(BM_MatrixQR)->Arg(16)->Arg(32)->Arg(64)->Arg(128);
BENCHMARK(BM_MatrixQRParallel)->Arg(16)->Arg(32)->Arg(64)->Arg(128);
BENCHMARK(BM_MatrixCholesky)->Arg(16)->Arg(32)->Arg(64)->Arg(128);
BENCHMARK(BM_MatrixEigen)->Arg(16)->Arg(32)->Arg(64)->Arg(128);
BENCHMARK(BM_MatrixSVD)->Arg(8)->Arg(16)->Arg(32)->Arg(64);
BENCHMARK(BM_MatrixConditionNumber)->Arg(8)->Arg(16)->Arg(32)->Arg(64);
BENCHMARK(BM_MatrixPseudoinverse)->Arg(8)->Arg(16)->Arg(32)->Arg(64);
BENCHMARK(BM_MatrixValidation)->Arg(8)->Arg(16)->Arg(32)->Arg(64);
BENCHMARK(BM_MatrixExponential)->Arg(8)->Arg(16)->Arg(32)->Arg(64);
BENCHMARK(BM_SparseMatrixVector)->Arg(1024)->Arg(16384)->Arg(262144);
BENCHMARK(BM_SparseMatrixMultiply)->Arg(1024)->Arg(16384);
BENCHMARK(BM_SparseConjugateGradient)->Arg(128)->Arg(512)->Arg(2048);
BENCHMARK(BM_SparsePreconditionedConjugateGradient)->Arg(128)->Arg(512)->Arg(2048);
BENCHMARK(BM_SparseBiCGSTAB)->Arg(128)->Arg(512)->Arg(2048);
BENCHMARK(BM_SparseGMRES)->Arg(128)->Arg(512)->Arg(2048);

}

BENCHMARK_MAIN();
