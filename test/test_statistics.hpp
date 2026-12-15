#pragma once

#include "Happa/Statistics.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <vector>

namespace happa::test {

inline void test_statistics() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-12) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    RandomGenerator first(0x5eed);
    RandomGenerator second(0x5eed);
    for (std::size_t i = 0; i < 32; ++i)
        assert(first() == second());
    first.seed(0x5eed);
    second.seed(0x5eed);
    assert(first.uniform_integer(-10, 10) == second.uniform_integer(-10, 10));
    assert(first.uniform_real(-2.0, 3.0) == second.uniform_real(-2.0, 3.0));
    assert(first.normal<double>() == second.normal<double>());
    assert(first.exponential<double>(2.0) == second.exponential<double>(2.0));
    assert(first.bernoulli(0.0) == false);
    assert(first.bernoulli(1.0));
    assert(first.normal<double>(3.0, 0.0) == 3.0);
    assert(first.poisson<std::uint64_t>(0.0) == 0);

    const auto poisson = first.poisson<std::uint64_t>(4.0);
    static_cast<void>(poisson);
    const auto generated = sample_with_replacement(
        std::vector<int>{2, 4, 8}, 100, first);
    assert(generated.size() == 100);
    for (const auto value : generated)
        assert(value == 2 || value == 4 || value == 8);

    const auto selected = sample_without_replacement(
        std::vector<int>{1, 2, 3, 4, 5, 6}, 4, first);
    assert(selected.size() == 4);
    const std::set<int> unique(selected.begin(), selected.end());
    assert(unique.size() == selected.size());
    const auto empty_sample =
        sample_with_replacement(std::vector<int>{}, 0, first);
    assert(empty_sample.empty());

    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    assert(near(sum(values), 10.0));
    assert(near(minimum(values), 1.0));
    assert(near(maximum(values), 4.0));
    assert(near(mean(values), 2.5));
    assert(near(variance(values), 5.0 / 3.0));
    assert(near(variance(values, false), 1.25));
    assert(near(standard_deviation(values), std::sqrt(5.0 / 3.0)));
    assert(near(median(values), 2.5));
    assert(near(quantile(values, 0.0), 1.0));
    assert(near(quantile(values, 0.25), 1.75));
    assert(near(quantile(values, 0.5), 2.5));
    assert(near(quantile(values, 1.0), 4.0));
    assert(near(root_mean_square(values), std::sqrt(7.5)));

    const std::vector<double> x{1.0, 2.0, 3.0};
    const std::vector<double> y{2.0, 4.0, 6.0};
    assert(near(covariance(x, y), 2.0));
    assert(near(covariance(x, y, false), 4.0 / 3.0));
    assert(near(correlation(x, y), 1.0));

    const std::vector<double> large{1e300, 1e300};
    assert(mean(large) == 1e300);
    assert(near(root_mean_square(std::vector<double>{1e300, 1e300}) / 1e300, 1.0));

    bool rejected_oversized_sample = false;
    try {
        static_cast<void>(sample_without_replacement(
            std::vector<int>{1}, 2, first));
    } catch (const DimensionMismatchError&) {
        rejected_oversized_sample = true;
    }
    assert(rejected_oversized_sample);

    bool rejected_singleton_sample_variance = false;
    try {
        static_cast<void>(variance(std::vector<double>{1.0}));
    } catch (const DimensionMismatchError&) {
        rejected_singleton_sample_variance = true;
    }
    assert(rejected_singleton_sample_variance);

    bool rejected_invalid_quantile = false;
    try {
        static_cast<void>(quantile(values, 1.1));
    } catch (const HappaError&) {
        rejected_invalid_quantile = true;
    }
    assert(rejected_invalid_quantile);

    bool rejected_non_finite_samples = false;
    try {
        static_cast<void>(mean(std::vector<double>{
            std::numeric_limits<double>::infinity()
        }));
    } catch (const NonFiniteError&) {
        rejected_non_finite_samples = true;
    }
    assert(rejected_non_finite_samples);
}

}
