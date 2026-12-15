#pragma once

#include "Happa/Quadrature.hpp"

#include <cassert>
#include <cmath>
#include <limits>

namespace happa::test {

inline void test_quadrature() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-12) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    std::size_t polynomial_evaluations = 0;
    const auto polynomial = integrate_gauss_kronrod(
        [&polynomial_evaluations](double x) {
            ++polynomial_evaluations;
            return x * x * x * x * x * x * x;
        },
        -1.0, 1.0);
    assert(polynomial.converged);
    assert(near(polynomial.value, 0.0));
    assert(polynomial.evaluations == 15);
    assert(polynomial_evaluations == polynomial.evaluations);

    const auto exponential = integrate_gauss_kronrod(
        [](double x) { return std::exp(x); }, 0.0, 1.0,
        QuadratureOptions<double>{1e-13, 1e-13, 1024});
    assert(exponential.converged);
    assert(near(exponential.value, std::exp(1.0) - 1.0, 1e-12));
    assert(exponential.error_estimate < 1e-12);
    assert(exponential.evaluations == exponential.intervals * 30 - 15);

    const auto reversed = integrate_gauss_kronrod(
        [](double x) { return x * x; }, 2.0, -1.0);
    assert(reversed.converged);
    assert(near(reversed.value, -3.0));

    const auto empty = integrate_gauss_kronrod(
        [](double) { return 1.0; }, 1.0, 1.0);
    assert(empty.converged);
    assert(empty.value == 0.0);
    assert(empty.evaluations == 0);

    const auto limited = integrate_gauss_kronrod(
        [](double x) { return std::exp(100.0 * x); }, 0.0, 1.0,
        QuadratureOptions<double>{1e-14, 0.0, 1});
    assert(!limited.converged);
    assert(limited.intervals == 1);

    bool rejected_non_finite_integrand = false;
    try {
        static_cast<void>(integrate_gauss_kronrod(
            [](double) { return std::numeric_limits<double>::infinity(); },
            0.0, 1.0));
    } catch (const NonFiniteError&) {
        rejected_non_finite_integrand = true;
    }
    assert(rejected_non_finite_integrand);

    bool rejected_invalid_options = false;
    try {
        static_cast<void>(integrate_gauss_kronrod(
            [](double x) { return x; }, 0.0, 1.0,
            QuadratureOptions<double>{0.0, 0.0, 8}));
    } catch (const HappaError&) {
        rejected_invalid_options = true;
    }
    assert(rejected_invalid_options);
}

}
