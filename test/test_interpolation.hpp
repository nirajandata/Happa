#pragma once

#include "Happa/Interpolation.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace happa::test {

inline void test_interpolation() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-12) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    const CubicSpline<double> spline(
        {0.0, 1.0, 2.0}, {0.0, 1.0, 0.0});
    assert(near(spline(0.0), 0.0));
    assert(near(spline(1.0), 1.0));
    assert(near(spline(2.0), 0.0));
    assert(near(spline(0.5), 0.6875));
    assert(near(spline.derivative(1.0), 0.0));
    assert(spline.knots().size() == 3);

    const CubicSpline<double> linear(
        {0.0, 2.0}, {1.0, 5.0}, ExtrapolationPolicy::Linear);
    assert(near(linear(1.0), 3.0));
    assert(near(linear(-1.0), -1.0));
    assert(near(linear.derivative(3.0), 2.0));
    const CubicSpline<double> clamped(
        {0.0, 1.0}, {2.0, 4.0}, ExtrapolationPolicy::Clamp);
    assert(near(clamped(-1.0), 2.0));
    assert(near(clamped(2.0), 4.0));
    assert(near(clamped.derivative(-1.0), 0.0));

    const PchipInterpolator<double> pchip(
        {0.0, 1.0, 2.0, 3.0, 4.0},
        {0.0, 1.0, 1.5, 1.5, 2.0});
    for (std::size_t interval = 0; interval < 4; ++interval) {
        for (std::size_t step = 0; step <= 20; ++step) {
            const auto x = static_cast<double>(interval)
                + static_cast<double>(step) / 20.0;
            const auto value = pchip(x);
            assert(value >= -1e-12 && value <= 2.0 + 1e-12);
            assert(pchip.derivative(x) >= -1e-12);
        }
    }
    assert(near(pchip(2.0), 1.5));
    assert(near(pchip.derivative(2.0), 0.0));

    bool rejected_out_of_range = false;
    try {
        static_cast<void>(spline(-0.1));
    } catch (const HappaError&) {
        rejected_out_of_range = true;
    }
    assert(rejected_out_of_range);

    bool rejected_unsorted_knots = false;
    try {
        static_cast<void>(CubicSpline<double>(
            {0.0, 2.0, 1.0}, {0.0, 2.0, 1.0}));
    } catch (const HappaError&) {
        rejected_unsorted_knots = true;
    }
    assert(rejected_unsorted_knots);

    bool rejected_non_finite_query = false;
    try {
        static_cast<void>(pchip(std::numeric_limits<double>::infinity()));
    } catch (const NonFiniteError&) {
        rejected_non_finite_query = true;
    }
    assert(rejected_non_finite_query);
}

}
