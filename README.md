# Happa

### Scientific Computational Library

**Happa** is a header‑only linear algebra library that puts **cache efficiency first**.  
 
- All algorithms are written in **C++26** with `constexpr` support where possible.

##  Quick Start

```cpp
#include <happa/Matrix.hpp>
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
- `SparseMatrix<T>` stores CSR data, supports sparse-vector and sparse-dense multiplication, and solves symmetric positive-definite systems with conjugate gradient.

```cpp
auto [eigenvalues, eigenvectors] = A.symmetric_eigen();
auto [U, singular_values, Vt] = A.svd();

happa::SparseMatrix<double> sparse(A);
auto result = sparse.solve_conjugate_gradient(rhs);
```

The eigen and SVD methods require floating-point matrix elements. Sparse conjugate gradient requires a symmetric positive-definite matrix and throws if its iteration limit is reached.

### Vector benchmarks

Build the optimized x86 vector benchmarks with GCC:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target happa_vector_bench
./build/happa_vector_bench --benchmark_filter='BM_Vector(Expression|FusedLoop|TwoPass)'
```

The expression benchmark is compared with a fused loop and a two-pass implementation. To collect hardware counters on Linux:

```sh
perf stat -e cycles,instructions,branches,branch-misses,cache-misses \
  ./build/happa_vector_bench --benchmark_filter='BM_VectorExpression/262144$'
```