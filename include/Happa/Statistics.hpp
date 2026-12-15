#pragma once

#include "Happa/Error.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <random>
#include <vector>

namespace happa {

class RandomGenerator {
public:
    using result_type = std::mt19937_64::result_type;

    RandomGenerator() : engine_(make_seeded_engine()) {}

    explicit RandomGenerator(std::uint64_t seed) : engine_(seed) {}

    void seed(std::uint64_t value) {
        engine_.seed(value);
    }

    result_type operator()() {
        return engine_();
    }

    static constexpr result_type min() {
        return std::mt19937_64::min();
    }

    static constexpr result_type max() {
        return std::mt19937_64::max();
    }

    template <std::integral T>
    T uniform_integer(T lower, T upper) {
        if (lower > upper)
            throw HappaError("Uniform integer lower bound exceeds upper bound.");
        return std::uniform_int_distribution<T>(lower, upper)(engine_);
    }

    template <std::floating_point T>
    T uniform_real(T lower = T{0}, T upper = T{1}) {
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper)
            throw HappaError("Uniform real bounds must be finite and ordered.");
        return std::uniform_real_distribution<T>(lower, upper)(engine_);
    }

    template <std::floating_point T>
    T normal(T mean = T{0}, T standard_deviation = T{1}) {
        if (!std::isfinite(mean) || !std::isfinite(standard_deviation)
            || standard_deviation < T{0})
            throw HappaError("Normal distribution parameters are invalid.");
        if (standard_deviation == T{0})
            return mean;
        return std::normal_distribution<T>(mean, standard_deviation)(engine_);
    }

    template <std::floating_point T>
    T exponential(T rate = T{1}) {
        if (!std::isfinite(rate) || rate <= T{0})
            throw HappaError("Exponential distribution rate must be finite and positive.");
        return std::exponential_distribution<T>(rate)(engine_);
    }

    bool bernoulli(double probability = 0.5) {
        if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0)
            throw HappaError("Bernoulli probability must be in [0, 1].");
        return std::bernoulli_distribution(probability)(engine_);
    }

    template <std::integral T = std::uint64_t>
    T poisson(double mean) {
        if (!std::isfinite(mean) || mean < 0.0)
            throw HappaError("Poisson mean must be finite and non-negative.");
        if (mean == 0.0)
            return T{0};
        return std::poisson_distribution<T>(mean)(engine_);
    }

private:
    static std::mt19937_64 make_seeded_engine() {
        std::random_device source;
        std::seed_seq seed_values{
            source(), source(), source(), source(),
            source(), source(), source(), source()
        };
        return std::mt19937_64(seed_values);
    }

    std::mt19937_64 engine_;
};

template <typename T>
    requires std::copy_constructible<T>
std::vector<T> sample_with_replacement(
    const std::vector<T>& population,
    std::size_t count,
    RandomGenerator& generator) {
    if (count != 0 && population.empty())
        throw DimensionMismatchError("Cannot sample from an empty population.");
    std::vector<T> sample;
    sample.reserve(count);
    if (population.empty())
        return sample;

    std::uniform_int_distribution<std::size_t> index(0, population.size() - 1);
    for (std::size_t i = 0; i < count; ++i)
        sample.push_back(population[index(generator)]);
    return sample;
}

template <typename T>
    requires std::copy_constructible<T>
std::vector<T> sample_without_replacement(
    const std::vector<T>& population,
    std::size_t count,
    RandomGenerator& generator) {
    if (count > population.size())
        throw DimensionMismatchError("Sample size exceeds population size.");
    std::vector<T> sample;
    sample.reserve(count);
    std::sample(population.begin(), population.end(),
                std::back_inserter(sample), count, generator);
    return sample;
}

namespace statistics_detail {

template <std::floating_point T>
void validate_samples(const std::vector<T>& values) {
    if (values.empty())
        throw DimensionMismatchError("Statistics require at least one sample.");
    for (const auto value : values) {
        if (!std::isfinite(value))
            throw NonFiniteError("Statistical input contains a non-finite value.");
    }
}

}

template <std::floating_point T>
T sum(const std::vector<T>& values) {
    statistics_detail::validate_samples(values);
    auto total = T{0};
    auto compensation = T{0};
    for (const auto value : values) {
        const auto adjusted = value - compensation;
        const auto next = total + adjusted;
        compensation = (next - total) - adjusted;
        total = next;
    }
    if (!std::isfinite(total))
        throw NumericalBreakdownError("Sum is not finite.");
    return total;
}

template <std::floating_point T>
T minimum(const std::vector<T>& values) {
    statistics_detail::validate_samples(values);
    return *std::min_element(values.begin(), values.end());
}

template <std::floating_point T>
T maximum(const std::vector<T>& values) {
    statistics_detail::validate_samples(values);
    return *std::max_element(values.begin(), values.end());
}

template <std::floating_point T>
T mean(const std::vector<T>& values) {
    statistics_detail::validate_samples(values);
    auto average = T{0};
    std::size_t count = 0;
    for (const auto value : values) {
        ++count;
        average += (value - average) / static_cast<T>(count);
    }
    if (!std::isfinite(average))
        throw NumericalBreakdownError("Mean is not finite.");
    return average;
}

template <std::floating_point T>
T variance(const std::vector<T>& values, bool sample = true) {
    statistics_detail::validate_samples(values);
    if (sample && values.size() < 2)
        throw DimensionMismatchError("Sample variance requires at least two values.");

    auto average = T{0};
    auto sum_squared_deviations = T{0};
    std::size_t count = 0;
    for (const auto value : values) {
        ++count;
        const auto delta = value - average;
        average += delta / static_cast<T>(count);
        sum_squared_deviations += delta * (value - average);
    }
    const auto divisor = static_cast<T>(sample ? values.size() - 1 : values.size());
    const auto result = sum_squared_deviations / divisor;
    if (!std::isfinite(result))
        throw NumericalBreakdownError("Variance is not finite.");
    return std::max(result, T{0});
}

template <std::floating_point T>
T standard_deviation(const std::vector<T>& values, bool sample = true) {
    return std::sqrt(variance(values, sample));
}

template <std::floating_point T>
T median(std::vector<T> values) {
    statistics_detail::validate_samples(values);
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 != 0)
        return *middle;
    const auto lower = *std::max_element(values.begin(), middle);
    return std::midpoint(lower, *middle);
}

template <std::floating_point T>
T quantile(std::vector<T> values, T probability) {
    statistics_detail::validate_samples(values);
    if (!std::isfinite(probability) || probability < T{0} || probability > T{1})
        throw HappaError("Quantile probability must be in [0, 1].");
    std::sort(values.begin(), values.end());
    const auto position = probability * static_cast<T>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    const auto upper = std::min(lower + 1, values.size() - 1);
    return std::lerp(values[lower], values[upper],
                     position - static_cast<T>(lower));
}

template <std::floating_point T>
T covariance(
    const std::vector<T>& lhs,
    const std::vector<T>& rhs,
    bool sample = true) {
    statistics_detail::validate_samples(lhs);
    statistics_detail::validate_samples(rhs);
    if (lhs.size() != rhs.size())
        throw DimensionMismatchError("Covariance inputs must have equal lengths.");
    if (sample && lhs.size() < 2)
        throw DimensionMismatchError("Sample covariance requires at least two pairs.");

    auto mean_lhs = T{0};
    auto mean_rhs = T{0};
    auto co_moment = T{0};
    std::size_t count = 0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        ++count;
        const auto delta_lhs = lhs[i] - mean_lhs;
        mean_lhs += delta_lhs / static_cast<T>(count);
        const auto delta_rhs = rhs[i] - mean_rhs;
        mean_rhs += delta_rhs / static_cast<T>(count);
        co_moment += delta_lhs * (rhs[i] - mean_rhs);
    }

    const auto divisor = static_cast<T>(sample ? lhs.size() - 1 : lhs.size());
    const auto result = co_moment / divisor;
    if (!std::isfinite(result))
        throw NumericalBreakdownError("Covariance is not finite.");
    return result;
}

template <std::floating_point T>
T correlation(const std::vector<T>& lhs, const std::vector<T>& rhs) {
    const auto cov = covariance(lhs, rhs);
    const auto lhs_deviation = standard_deviation(lhs);
    const auto rhs_deviation = standard_deviation(rhs);
    if (lhs_deviation == T{0} || rhs_deviation == T{0})
        throw NumericalBreakdownError(
            "Correlation is undefined for a constant input.");
    const auto result = (cov / lhs_deviation) / rhs_deviation;
    if (!std::isfinite(result))
        throw NumericalBreakdownError("Correlation is not finite.");
    return std::clamp(result, T{-1}, T{1});
}

template <std::floating_point T>
T root_mean_square(const std::vector<T>& values) {
    statistics_detail::validate_samples(values);
    auto scale = T{0};
    auto scaled_sum = T{1};
    for (const auto value : values) {
        const auto magnitude = std::abs(value);
        if (magnitude == T{0})
            continue;
        if (scale < magnitude) {
            const auto ratio = scale / magnitude;
            scaled_sum = T{1} + scaled_sum * ratio * ratio;
            scale = magnitude;
        } else {
            const auto ratio = magnitude / scale;
            scaled_sum += ratio * ratio;
        }
    }
    return scale == T{0}
        ? T{0}
        : scale * std::sqrt(scaled_sum / static_cast<T>(values.size()));
}

}
