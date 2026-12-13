# Happa API

## Dense matrices

```cpp
import happa;

happa::Matrix<double> A = {{2.0, 1.0}, {1.0, 3.0}};
happa::Matrix<double> B = {{5.0}, {10.0}};
auto X = A.solve(B);
```

`Matrix<T>` provides multiplication, transpose, LU solve, inverse, determinant, QR, Cholesky, symmetric eigendecomposition, economy SVD, matrix functions, and numerical validation.

Floating-point decompositions reject non-finite input. Factorization and solver failures throw `happa::HappaError` subclasses:

- `happa::DimensionMismatchError`
- `happa::RankDeficientError`
- `happa::NotPositiveDefiniteError`
- `happa::NonFiniteError`
- `happa::ConvergenceError`
- `happa::NumericalBreakdownError`

## Sparse matrices

```cpp
import happa;

happa::SparseMatrix<double> A(dense_matrix);
auto CG = A.solve_preconditioned_conjugate_gradient(rhs);
auto BiCGSTAB = A.solve_bicgstab(rhs);
auto GMRES = A.solve_gmres(rhs);
```

CG and PCG require symmetric positive-definite matrices. BiCGSTAB and GMRES support nonsymmetric matrices. ILU0 and IC0 produce triangular sparse preconditioner solves.

## Error handling

```cpp
try {
    auto X = A.solve(B);
} catch (const happa::RankDeficientError&) {
} catch (const happa::HappaError& error) {
    std::cerr << error.what() << '\n';
}
