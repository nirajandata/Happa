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

## FFT and signal processing

```cpp
#include <vector>

import happa;

std::vector<double> samples{0.0, 1.0, 0.0, -1.0};
auto spectrum = happa::rfft(samples);
auto restored = happa::irfft(spectrum, samples.size());

auto filtered = happa::convolve(samples, std::vector<double>{0.25, 0.5, 0.25});
auto tapered = happa::apply_window(samples, happa::WindowFunction::Hann);
```

`fft` and `ifft` support complex vectors of arbitrary length; `fft2` and `ifft2`
support rectangular complex arrays. Forward transforms are unnormalized and
inverse transforms normalize by the number of transformed elements. `rfft` and
`rfft2` return the non-redundant half-spectrum, and their inverse functions
require the original output dimensions.
`convolve` and `convolve2d` compute full linear convolution. Available windows
are rectangular, Hann, Hamming, and Blackman; pass `periodic=true` for periodic
window coefficients.

## Error handling

```cpp
try {
    auto X = A.solve(B);
} catch (const happa::RankDeficientError&) {
} catch (const happa::HappaError& error) {
    std::cerr << error.what() << '\n';
}
