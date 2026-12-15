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

## Interpolation

```cpp
import happa;

const std::vector<double> x{0.0, 1.0, 2.0, 3.0};
const std::vector<double> y{0.0, 1.0, 1.5, 2.0};
happa::CubicSpline<double> smooth(x, y);
happa::PchipInterpolator<double> monotone(x, y);
const auto estimate = monotone(1.5);
const auto slope = monotone.derivative(1.5);
```

`CubicSpline<T>` builds a natural cubic spline and `PchipInterpolator<T>`
builds a shape-preserving piecewise cubic Hermite interpolator. Both expose
`operator()`, `derivative()`, and their sample `knots()`. Sample coordinates
must be finite and strictly increasing. Queries outside the sample range throw
by default; pass `ExtrapolationPolicy::Clamp` or `ExtrapolationPolicy::Linear`
to select constant or endpoint-tangent extrapolation.

## Numerical quadrature

```cpp
import happa;

auto integral = happa::integrate_gauss_kronrod(
    [](double x) { return std::exp(-x * x); },
    -2.0, 2.0,
    happa::QuadratureOptions<double>{1e-12, 1e-12, 2048});
```

`integrate_gauss_kronrod` adaptively applies the embedded 7/15 Gauss–Kronrod
rule. It returns the value, estimated absolute error, function evaluation and
interval counts, and a convergence flag. `QuadratureOptions<T>` controls
absolute and relative tolerances and the maximum number of active intervals;
check `converged` when the interval limit is reached.

## Sparse matrices

```cpp
import happa;

happa::SparseMatrix<double> A(dense_matrix);
auto CG = A.solve_preconditioned_conjugate_gradient(rhs);
auto BiCGSTAB = A.solve_bicgstab(rhs);
auto GMRES = A.solve_gmres(rhs);
```

CG and PCG require symmetric positive-definite matrices. BiCGSTAB and GMRES support nonsymmetric matrices. ILU0 and IC0 produce triangular sparse preconditioner solves.

`factor_ilu0()` and `factor_ic0()` return reusable CSR-backed factors; their
`solve(rhs)` methods apply the corresponding triangular preconditioner without
dense matrix temporaries. `lanczos_eigenpairs(A, count)` computes the smallest
algebraic Ritz eigenpairs of a symmetric sparse matrix, while
`arnoldi_eigenpairs(A, count)` computes eigenpairs of a general sparse matrix
ordered by decreasing eigenvalue magnitude. Both return eigenvectors,
residual norms, iteration counts, and a convergence flag. The optional
iteration limit, tolerance, and starting vector can be supplied as later
arguments; a nonconverged result is reported rather than silently accepted.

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

## ODE integration

```cpp
#include <vector>

import happa;

const auto derivative = [](double, const std::vector<double>& state) {
    return std::vector<double>{state[0]};
};
auto solution = happa::integrate_rk45(
    derivative, 0.0, std::vector<double>{1.0}, 1.0);
auto midpoint = solution.evaluate(0.5);
auto stiff_solution = happa::integrate_rosenbrock23(
    derivative, 0.0, std::vector<double>{1.0}, 1.0);

happa::OdeEvent<double> hit_level{
    .function = [](double, const std::vector<double>& state) {
        return state[0] - 2.0;
    },
    .direction = 1,
    .terminal = true
};
auto stopped = happa::integrate_rk45(
    derivative, 0.0, std::vector<double>{1.0}, 5.0, {}, {hit_level});
```

`integrate_rk45` uses adaptive Dormand–Prince 5(4) steps for nonstiff systems.
`integrate_rosenbrock23` uses an adaptive linearly implicit second-order
Rosenbrock method with step-doubling error control for stiff systems. Both take
`OdeOptions<T>` for tolerances and step bounds and return `OdeSolution<T>` with
accepted samples and dense output. Both support rising, falling, or either-
direction event crossings; terminal events stop at the interpolated root, and
nonterminal events are recorded in `solution.events`, including for backward
integration. Rosenbrock23 forms the state Jacobian with compatible forward-
mode or reverse-mode callables, falling back to finite differences, and uses
dense LU solves for its linearly implicit stages.

## Optimization and nonlinear solving

```cpp
#include <vector>

import happa;

auto fit = happa::nonlinear_least_squares(
    [](const auto& x) {
        return std::vector{x[0] * x[0] - 2.0};
    },
    std::vector<double>{1.0});

auto minimum = happa::minimize_bfgs(
    [](const auto& x) {
        return (x[0] - 3.0) * (x[0] - 3.0);
    },
    std::vector<double>{0.0});
auto root = happa::bisect_root(
    [](double x) { return x * x - 2.0; }, 0.0, 2.0);
```

`nonlinear_least_squares` uses adaptive Levenberg–Marquardt trust-region
damping; `minimize_bfgs` and `minimize_gradient_descent` use Armijo
backtracking. These solvers automatically use reverse mode, then forward mode,
for compatible generic callables, and finite differences otherwise.
`solve_root` applies damped Newton steps to square systems, while `bisect_root`
provides bracketed scalar root finding. Solver failures throw `HappaError`
subclasses such as `ConvergenceError`, `DimensionMismatchError`, and
`RankDeficientError`.

Generic callables that accept `happa::Dual<T>` parameters automatically use
forward-mode derivatives in least-squares fitting, BFGS, gradient descent, and
Newton solving. Callables accepting `happa::Reverse<T>` use reverse mode, which
is typically preferable for scalar objectives with many parameters.
`reverse_gradient`, `reverse_value_and_gradient`, and `reverse_jacobian`
provide direct access; each reverse-mode derivative evaluation records an
operation tape. For explicit tape control, create `ReverseTape<T>` variables
and call `tape.gradient(output, variables)`. `autodiff_gradient`,
`autodiff_value_and_gradient`, and
`autodiff_jacobian` provide forward mode. Use the `happa::sin`, `happa::cos`,
`happa::exp`, `happa::log`, `happa::sqrt`, `happa::tanh`, and `happa::pow`
overloads inside differentiable callables.

## Random numbers and statistics

```cpp
#include <vector>

import happa;

happa::RandomGenerator random(12345);
const auto draw = random.normal<double>(5.0, 2.0);
const auto sample = happa::sample_without_replacement(
    std::vector<int>{1, 2, 3, 4, 5}, 3, random);

const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
const auto average = happa::mean(values);
const auto spread = happa::standard_deviation(values);
```

`RandomGenerator` supports explicit seeding and uniform integer/real, normal,
exponential, Bernoulli, and Poisson distributions. Sampling helpers provide
with- and without-replacement selection. Statistics include compensated sum, minimum/maximum, online mean, sample or
population variance/standard deviation, median, linearly interpolated
quantiles, covariance, correlation, and root-mean-square. Sample variance,
standard deviation, covariance, and correlation use the sample convention by
default; pass `false` to `variance` or `covariance` for population estimates.

## Error handling

```cpp
try {
    auto X = A.solve(B);
} catch (const happa::RankDeficientError&) {
} catch (const happa::HappaError& error) {
    std::cerr << error.what() << '\n';
}
