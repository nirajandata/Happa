# Happa

### Scientific Computational Library

**Happa** is a header‑only linear algebra library that puts **cache efficiency first**.  
 
- All algorithms are written in **C++26** with `constexpr` support where possible.

## Installation

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DHAPPA_BUILD_TESTS=ON \
  -DHAPPA_BUILD_BENCHMARKS=OFF \
  -DHAPPA_BUILD_EXAMPLES=ON
cmake --build build
cmake --install build --prefix /desired/prefix
```

From another CMake project:

```cmake
find_package(Happa CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE Happa::Happa)
```

See `docs/api.md` and `examples/` for API and solver usage.

### C++ named module

GCC 16 can build the experimental `.cpp` module interface after precompiling public headers:

```sh
CXX=g++ scripts/build_module.sh build-module
```

##  Quick Start

```cpp
import happa;

#include <iostream>

int main() {
    using namespace happa;
    Matrix<double> A = {{1, 2}, {3, 4}};
    Matrix<double> B = {{5, 6}, {7, 8}};

    auto C = A * B;                     // adaptive multiply
    auto D = A.transpose();
    auto x = A.solve({{5}, {11}});      // solve Ax = b

    std::cout << std::format("{}\n", C);
}
```

## Performance

Benchmarked using Google Benchmark on matrix multiplication.

### Results (512×512)

| Method      | Time (ms) | Speedup |
|------------|----------|--------|
| Standard   | 2850 ms  | 1.0×   |
| Tiled      | 2266 ms  | 1.25×  |
| Strassen   | 1866 ms  | 1.52×  |

### Summary

- Tiled multiplication improves cache locality (~25% faster)
- Strassen outperforms both for larger matrices
- For small sizes (≤128), overhead reduces Strassen’s benefit
- Dense factorizations include Householder QR (`A = Q * R`) and Cholesky (`A = L * L.transpose()` for symmetric positive-definite matrices).
- `solve_cholesky(B)` handles SPD systems; `least_squares(B)` uses QR for overdetermined systems and rejects rank-deficient inputs.
- Symmetric matrices support Jacobi eigenvalue/eigenvector decomposition; dense matrices support economy SVD with descending singular values.
- `condition_number()` estimates the 2-norm condition number from singular values.
- `pseudoinverse()` and `solve_svd(B)` provide minimum-norm SVD solutions for ill-conditioned and rank-deficient systems.
- `matrix_exponential()`, `matrix_logarithm()`, `square_root()`, and `matrix_power()` provide dense matrix function operations.
- `polar()` produces unitary and positive-semidefinite factors; `generalized_symmetric_eigen(B)` solves symmetric generalized eigenproblems; `rank_revealing()` reports numerical rank.
- Matrix norms, rank/nullity, symmetry, positive-definiteness, full-rank checks, residual matrices, relative residual estimates, and relative matrix error are available for validation.
- `multiply_parallel()` partitions dense matrix multiplication by rows; GCC benchmark builds use `-O3` and separate baseline jobs.
- `qr_parallel()` threads Householder column applications; double dot products use CPUID-selected AVX2/AVX512 kernels.
- Eigenvector assembly and SVD factor-column assembly use worker threads for matrices with at least 128 columns.
- Sparse-dense multiplication is cache-blocked across 256-column tiles.
- `SparseMatrix<T>` stores CSR data, supports transpose, addition, subtraction, sparse-sparse and sparse-dense multiplication, and solves symmetric positive-definite systems with conjugate gradient.
- `solve_preconditioned_conjugate_gradient(rhs)` adds Jacobi diagonal preconditioning to sparse conjugate gradient.
- Sparse nonsymmetric systems support BiCGSTAB and restarted GMRES.
- `factor_ilu0()` and `factor_ic0()` provide reusable CSR-backed triangular solves without dense factorization storage; `reverse_cuthill_mckee()` and `permute()` support sparse fill-reducing reordering.
- Sparse symmetric and general eigenproblems support Lanczos and Arnoldi Ritz eigenpairs with residual estimates and convergence reporting.
- `CubicSpline<T>` and shape-preserving `PchipInterpolator<T>` provide interpolation and derivatives, with explicit extrapolation policies.
- Adaptive 7/15 Gauss–Kronrod quadrature returns an error estimate, evaluation count, and convergence status.
- Signal processing includes arbitrary-length complex FFTs, rectangular 2D FFTs, real half-spectrum transforms, FFT-based linear convolution, and rectangular, Hann, Hamming, and Blackman windows.
- Adaptive Dormand–Prince RK45 and linearly implicit Rosenbrock23 integrate ODE systems with configurable tolerances, event detection, backward integration, and dense output; Rosenbrock23 targets stiff systems.
- Nonlinear least squares uses Levenberg–Marquardt damping; BFGS and gradient descent provide gradient-based minimization, with Newton and bisection root solvers.
- Forward-mode `Dual<T>` and tape-based reverse-mode `Reverse<T>` automatic differentiation provide gradients and Jacobians; optimization solvers select the compatible mode automatically.
- Seedable random generation provides uniform, normal, exponential, Bernoulli, and Poisson draws plus sampling with or without replacement; statistics include sum, min/max, mean, variance, standard deviation, median, quantiles, covariance, correlation, and RMS.

```cpp
#include <vector>

auto [eigenvalues, eigenvectors] = A.symmetric_eigen();
auto [U, singular_values, Vt] = A.svd();
double condition = A.condition_number();
auto pseudo_inverse = A.pseudoinverse();
auto svd_solution = A.solve_svd(B);
auto parallel_product = A.multiply_parallel(B);
auto spectrum = happa::rfft(std::vector<double>{0.0, 1.0, 0.0, -1.0});
auto filtered = happa::convolve(std::vector<double>{1.0, 2.0, 3.0},
                                std::vector<double>{0.25, 0.5, 0.25});
auto trajectory = happa::integrate_rk45(
    [](double, const std::vector<double>& y) { return std::vector<double>{y[0]}; },
    0.0, std::vector<double>{1.0}, 1.0);
auto midpoint = trajectory.evaluate(0.5);
auto fit = happa::nonlinear_least_squares(
    [](const auto& x) { return std::vector{x[0] * x[0] - 2.0}; },
    std::vector<double>{1.0});
happa::RandomGenerator random(12345);
auto sample = happa::sample_without_replacement(
    std::vector<int>{1, 2, 3, 4, 5}, 3, random);
double average = happa::mean(std::vector<double>{1.0, 2.0, 3.0});

happa::SparseMatrix<double> sparse(A);
auto result = sparse.solve_conjugate_gradient(rhs);
```

The eigen and SVD methods require floating-point matrix elements. Sparse conjugate gradient requires a symmetric positive-definite matrix and throws if its iteration limit is reached.

Numerical APIs validate finite inputs, reject ragged matrices and dimension mismatches, use scale-aware singularity thresholds, and expose residual/rank diagnostics. Randomized tests cover SPD solves and tall/wide SVD reconstruction.

### Benchmarks

Build the optimized x86 benchmarks with GCC:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target happa_vector_bench Happa_Benchmark Happa_Numerics_Benchmark Happa_Signal_Benchmark Happa_Ode_Benchmark Happa_Optimization_Benchmark Happa_Statistics_Benchmark
./build/happa_vector_bench --benchmark_filter='BM_Vector(Expression|FusedLoop|TwoPass)'
./build/Happa_Benchmark
./build/Happa_Numerics_Benchmark
./build/Happa_Signal_Benchmark
./build/Happa_Ode_Benchmark
./build/Happa_Optimization_Benchmark
./build/Happa_Statistics_Benchmark
```

The vector benchmark compares expression templates with fused and two-pass loops. Matrix benchmarks compare standard, tiled, Strassen, and row-parallel multiplication. The numerical benchmark covers QR, Cholesky, symmetric eigen decomposition, SVD, condition number, sparse matrix/vector multiplication, and conjugate gradient. The signal benchmark covers 1D/2D FFT, real FFT, and FFT-based convolution. The ODE benchmark measures adaptive RK45 and Rosenbrock23 on stiff systems. The optimization benchmark compares BFGS and Levenberg–Marquardt with finite differences, forward-mode AD, and reverse-mode AD. The statistics benchmark measures descriptive statistics and random sampling. To collect hardware counters on Linux:

```sh
perf stat -e cycles,instructions,branches,branch-misses,cache-misses \
  ./build/Happa_Numerics_Benchmark --benchmark_filter='BM_SparseConjugateGradient/2048$'
```
