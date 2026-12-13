#pragma once

#include "Happa/Error.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

namespace happa {

enum class FftDirection {
    Forward,
    Inverse
};

enum class WindowFunction {
    Rectangular,
    Hann,
    Hamming,
    Blackman
};

namespace signal_detail {

template <std::floating_point T>
void validate_finite(const std::vector<std::complex<T>>& values) {
    for (const auto& value : values) {
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            throw NonFiniteError("FFT input contains a non-finite value.");
    }
}

template <typename T>
std::pair<std::size_t, std::size_t> matrix_shape(
    const std::vector<std::vector<T>>& matrix) {
    if (matrix.empty())
        return {0, 0};

    const auto columns = matrix.front().size();
    for (const auto& row : matrix) {
        if (row.size() != columns)
            throw DimensionMismatchError("Signal matrix rows must have equal lengths.");
    }
    return {matrix.size(), columns};
}

inline std::size_t next_power_of_two(std::size_t required) {
    if (required <= 1)
        return 1;

    auto result = std::size_t{1};
    while (result < required) {
        if (result > std::numeric_limits<std::size_t>::max() / 2)
            throw HappaError("FFT size exceeds the supported range.");
        result *= 2;
    }
    return result;
}

template <std::floating_point T>
void radix2_transform(std::vector<std::complex<T>>& values, FftDirection direction) {
    const auto size = values.size();
    for (std::size_t i = 1, reversed = 0; i < size; ++i) {
        auto bit = size >> 1;
        while ((reversed & bit) != 0) {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if (i < reversed)
            std::swap(values[i], values[reversed]);
    }

    const auto sign = direction == FftDirection::Forward ? T{-1} : T{1};
    for (std::size_t length = 2; length <= size;) {
        const auto angle = sign * T{2} * std::numbers::pi_v<T> / static_cast<T>(length);
        const std::complex<T> step{std::cos(angle), std::sin(angle)};
        const auto half = length / 2;
        for (std::size_t block = 0; block < size; block += length) {
            auto twiddle = std::complex<T>{1, 0};
            for (std::size_t i = 0; i < half; ++i) {
                const auto even = values[block + i];
                const auto odd = values[block + i + half] * twiddle;
                values[block + i] = even + odd;
                values[block + i + half] = even - odd;
                twiddle *= step;
            }
        }
        if (length == size)
            break;
        length *= 2;
    }

    if (direction == FftDirection::Inverse) {
        const auto scale = static_cast<T>(size);
        for (auto& value : values)
            value /= scale;
    }
}

template <std::floating_point T>
std::vector<std::complex<T>> transform(
    const std::vector<std::complex<T>>& input, FftDirection direction) {
    if (direction != FftDirection::Forward && direction != FftDirection::Inverse)
        throw HappaError("Unknown FFT direction.");
    const auto size = input.size();
    if (size == 0)
        return {};
    if (size == 1)
        return input;

    if ((size & (size - 1)) == 0) {
        auto output = input;
        radix2_transform(output, direction);
        return output;
    }

    if (size > std::numeric_limits<std::size_t>::max() / 2 + 1)
        throw HappaError("FFT size exceeds the supported range.");
    const auto padded_size = next_power_of_two(size + (size - 1));
    std::vector<std::complex<T>> left(padded_size);
    std::vector<std::complex<T>> right(padded_size);
    const auto sign = direction == FftDirection::Forward ? T{-1} : T{1};
    const auto period = static_cast<long double>(size) * 2.0L;

    for (std::size_t i = 0; i < size; ++i) {
        const auto square = std::fmod(static_cast<long double>(i) * i, period);
        const auto angle = sign * std::numbers::pi_v<T>
                         * static_cast<T>(square / static_cast<long double>(size));
        const std::complex<T> chirp{std::cos(angle), std::sin(angle)};
        const auto inverse_chirp = std::conj(chirp);
        left[i] = input[i] * chirp;
        right[i] = inverse_chirp;
        if (i != 0)
            right[padded_size - i] = inverse_chirp;
    }

    radix2_transform(left, FftDirection::Forward);
    radix2_transform(right, FftDirection::Forward);
    for (std::size_t i = 0; i < padded_size; ++i)
        left[i] *= right[i];
    radix2_transform(left, FftDirection::Inverse);

    std::vector<std::complex<T>> output(size);
    const auto inverse_scale = direction == FftDirection::Inverse
                             ? static_cast<T>(size) : T{1};
    for (std::size_t i = 0; i < size; ++i) {
        const auto square = std::fmod(static_cast<long double>(i) * i, period);
        const auto angle = sign * std::numbers::pi_v<T>
                         * static_cast<T>(square / static_cast<long double>(size));
        const std::complex<T> chirp{std::cos(angle), std::sin(angle)};
        output[i] = left[i] * chirp / inverse_scale;
    }
    return output;
}

template <std::floating_point T>
std::vector<std::vector<std::complex<T>>> transform_2d(
    const std::vector<std::vector<std::complex<T>>>& input,
    FftDirection direction) {
    const auto [rows, columns] = matrix_shape(input);
    auto output = input;
    if (rows == 0 || columns == 0)
        return output;

    for (auto& row : output)
        row = transform(row, direction);

    std::vector<std::complex<T>> column(rows);
    for (std::size_t j = 0; j < columns; ++j) {
        for (std::size_t i = 0; i < rows; ++i)
            column[i] = output[i][j];
        column = transform(column, direction);
        for (std::size_t i = 0; i < rows; ++i)
            output[i][j] = column[i];
    }
    return output;
}

template <std::floating_point T>
T edge_tolerance(const std::vector<std::complex<T>>& values, std::size_t size) {
    auto scale = T{1};
    for (const auto& value : values)
        scale = std::max(scale, std::abs(value));
    return std::numeric_limits<T>::epsilon() * T{64}
         * scale * static_cast<T>(std::max(size, std::size_t{1}));
}

}

template <std::floating_point T>
std::vector<std::complex<T>> fft(
    const std::vector<std::complex<T>>& input,
    FftDirection direction = FftDirection::Forward) {
    signal_detail::validate_finite(input);
    return signal_detail::transform(input, direction);
}

template <std::floating_point T>
std::vector<std::complex<T>> ifft(const std::vector<std::complex<T>>& input) {
    return fft(input, FftDirection::Inverse);
}

template <std::floating_point T>
std::vector<std::vector<std::complex<T>>> fft2(
    const std::vector<std::vector<std::complex<T>>>& input,
    FftDirection direction = FftDirection::Forward) {
    for (const auto& row : input)
        signal_detail::validate_finite(row);
    return signal_detail::transform_2d(input, direction);
}

template <std::floating_point T>
std::vector<std::vector<std::complex<T>>> ifft2(
    const std::vector<std::vector<std::complex<T>>>& input) {
    return fft2(input, FftDirection::Inverse);
}

template <std::floating_point T>
std::vector<std::complex<T>> rfft(const std::vector<T>& input) {
    std::vector<std::complex<T>> complex_input;
    complex_input.reserve(input.size());
    for (const auto value : input) {
        if (!std::isfinite(value))
            throw NonFiniteError("FFT input contains a non-finite value.");
        complex_input.emplace_back(value, T{0});
    }

    auto spectrum = fft(complex_input);
    spectrum.resize(input.empty() ? 0 : input.size() / 2 + 1);
    return spectrum;
}

template <std::floating_point T>
std::vector<T> irfft(const std::vector<std::complex<T>>& spectrum,
                     std::size_t output_size) {
    if (output_size == 0) {
        if (!spectrum.empty())
            throw DimensionMismatchError("An empty inverse real FFT requires an empty spectrum.");
        return {};
    }
    if (spectrum.size() != output_size / 2 + 1)
        throw DimensionMismatchError("Real FFT spectrum size does not match the output size.");
    signal_detail::validate_finite(spectrum);

    const auto tolerance = signal_detail::edge_tolerance(spectrum, output_size);
    if (std::abs(spectrum.front().imag()) > tolerance
        || (output_size % 2 == 0
            && std::abs(spectrum.back().imag()) > tolerance))
        throw NumericalBreakdownError("Real FFT endpoint bins must be real-valued.");

    std::vector<std::complex<T>> full_spectrum(output_size);
    std::copy(spectrum.begin(), spectrum.end(), full_spectrum.begin());
    for (std::size_t i = 1; i <= (output_size - 1) / 2; ++i)
        full_spectrum[output_size - i] = std::conj(spectrum[i]);

    const auto transformed = ifft(full_spectrum);
    std::vector<T> output(output_size);
    for (std::size_t i = 0; i < output_size; ++i) {
        if (std::abs(transformed[i].imag()) > tolerance)
            throw NumericalBreakdownError("Inverse real FFT produced a non-real result.");
        output[i] = transformed[i].real();
    }
    return output;
}

template <std::floating_point T>
std::vector<std::vector<std::complex<T>>> rfft2(
    const std::vector<std::vector<T>>& input) {
    const auto [rows, columns] = signal_detail::matrix_shape(input);
    std::vector<std::vector<std::complex<T>>> complex_input(
        rows, std::vector<std::complex<T>>(columns));
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < columns; ++j) {
            if (!std::isfinite(input[i][j]))
                throw NonFiniteError("FFT input contains a non-finite value.");
            complex_input[i][j] = {input[i][j], T{0}};
        }
    }

    auto spectrum = fft2(complex_input);
    if (columns == 0)
        return spectrum;
    const auto retained_columns = columns / 2 + 1;
    for (auto& row : spectrum)
        row.resize(retained_columns);
    return spectrum;
}

template <std::floating_point T>
std::vector<std::vector<T>> irfft2(
    const std::vector<std::vector<std::complex<T>>>& spectrum,
    std::size_t output_rows,
    std::size_t output_columns) {
    const auto [spectrum_rows, spectrum_columns] =
        signal_detail::matrix_shape(spectrum);
    if (output_rows == 0) {
        if (spectrum_rows != 0)
            throw DimensionMismatchError("Real 2D FFT spectrum size does not match the output shape.");
        return {};
    }
    if (output_columns == 0) {
        if (spectrum_rows != output_rows || spectrum_columns != 0)
            throw DimensionMismatchError("Real 2D FFT spectrum size does not match the output shape.");
        return std::vector<std::vector<T>>(output_rows,
                                           std::vector<T>(output_columns));
    }
    if (spectrum_rows != output_rows
        || spectrum_columns != output_columns / 2 + 1)
        throw DimensionMismatchError("Real 2D FFT spectrum size does not match the output shape.");
    for (const auto& row : spectrum)
        signal_detail::validate_finite(row);

    std::vector<std::vector<std::complex<T>>> full_spectrum(
        output_rows, std::vector<std::complex<T>>(output_columns));
    const auto retained_columns = output_columns / 2 + 1;
    for (std::size_t i = 0; i < output_rows; ++i) {
        std::copy(spectrum[i].begin(), spectrum[i].end(), full_spectrum[i].begin());
        for (std::size_t j = retained_columns; j < output_columns; ++j) {
            const auto source_row = (output_rows - i) % output_rows;
            full_spectrum[i][j] =
                std::conj(spectrum[source_row][output_columns - j]);
        }
    }

    auto transformed = ifft2(full_spectrum);
    auto scale = T{1};
    for (const auto& row : spectrum)
        for (const auto& value : row)
            scale = std::max(scale, std::abs(value));
    const auto tolerance = std::numeric_limits<T>::epsilon() * T{128} * scale
                         * static_cast<T>(std::max(output_rows, output_columns));

    std::vector<std::vector<T>> output(
        output_rows, std::vector<T>(output_columns));
    for (std::size_t i = 0; i < output_rows; ++i) {
        for (std::size_t j = 0; j < output_columns; ++j) {
            if (std::abs(transformed[i][j].imag()) > tolerance)
                throw NumericalBreakdownError("Inverse real 2D FFT produced a non-real result.");
            output[i][j] = transformed[i][j].real();
        }
    }
    return output;
}

template <std::floating_point T>
std::vector<T> convolve(const std::vector<T>& lhs, const std::vector<T>& rhs) {
    if (lhs.empty() || rhs.empty())
        return {};
    if (lhs.size() > std::numeric_limits<std::size_t>::max() - rhs.size() + 1)
        throw HappaError("Convolution size exceeds the supported range.");

    const auto output_size = lhs.size() + rhs.size() - 1;
    const auto transform_size = signal_detail::next_power_of_two(output_size);
    std::vector<std::complex<T>> left(transform_size);
    std::vector<std::complex<T>> right(transform_size);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (!std::isfinite(lhs[i]))
            throw NonFiniteError("Convolution input contains a non-finite value.");
        left[i] = {lhs[i], T{0}};
    }
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        if (!std::isfinite(rhs[i]))
            throw NonFiniteError("Convolution input contains a non-finite value.");
        right[i] = {rhs[i], T{0}};
    }

    left = fft(left);
    right = fft(right);
    for (std::size_t i = 0; i < transform_size; ++i)
        left[i] *= right[i];
    left = ifft(left);

    std::vector<T> output(output_size);
    for (std::size_t i = 0; i < output_size; ++i)
        output[i] = left[i].real();
    return output;
}

template <std::floating_point T>
std::vector<std::vector<T>> convolve2d(
    const std::vector<std::vector<T>>& lhs,
    const std::vector<std::vector<T>>& rhs) {
    const auto [lhs_rows, lhs_columns] = signal_detail::matrix_shape(lhs);
    const auto [rhs_rows, rhs_columns] = signal_detail::matrix_shape(rhs);
    if (lhs_rows == 0 || lhs_columns == 0 || rhs_rows == 0 || rhs_columns == 0)
        return {};
    if (lhs_rows > std::numeric_limits<std::size_t>::max() - rhs_rows + 1
        || lhs_columns > std::numeric_limits<std::size_t>::max() - rhs_columns + 1)
        throw HappaError("Convolution size exceeds the supported range.");

    const auto output_rows = lhs_rows + rhs_rows - 1;
    const auto output_columns = lhs_columns + rhs_columns - 1;
    const auto transform_rows = signal_detail::next_power_of_two(output_rows);
    const auto transform_columns = signal_detail::next_power_of_two(output_columns);
    std::vector<std::vector<std::complex<T>>> left(
        transform_rows, std::vector<std::complex<T>>(transform_columns));
    std::vector<std::vector<std::complex<T>>> right(
        transform_rows, std::vector<std::complex<T>>(transform_columns));

    for (std::size_t i = 0; i < lhs_rows; ++i) {
        for (std::size_t j = 0; j < lhs_columns; ++j) {
            if (!std::isfinite(lhs[i][j]))
                throw NonFiniteError("Convolution input contains a non-finite value.");
            left[i][j] = {lhs[i][j], T{0}};
        }
    }
    for (std::size_t i = 0; i < rhs_rows; ++i) {
        for (std::size_t j = 0; j < rhs_columns; ++j) {
            if (!std::isfinite(rhs[i][j]))
                throw NonFiniteError("Convolution input contains a non-finite value.");
            right[i][j] = {rhs[i][j], T{0}};
        }
    }

    left = fft2(left);
    right = fft2(right);
    for (std::size_t i = 0; i < transform_rows; ++i)
        for (std::size_t j = 0; j < transform_columns; ++j)
            left[i][j] *= right[i][j];
    left = ifft2(left);

    std::vector<std::vector<T>> output(
        output_rows, std::vector<T>(output_columns));
    for (std::size_t i = 0; i < output_rows; ++i)
        for (std::size_t j = 0; j < output_columns; ++j)
            output[i][j] = left[i][j].real();
    return output;
}

template <std::floating_point T>
std::vector<T> window_coefficients(
    WindowFunction function, std::size_t size, bool periodic = false) {
    if (function != WindowFunction::Rectangular
        && function != WindowFunction::Hann
        && function != WindowFunction::Hamming
        && function != WindowFunction::Blackman)
        throw HappaError("Unknown window function.");
    std::vector<T> output(size, T{1});
    if (size <= 1 || function == WindowFunction::Rectangular)
        return output;

    const auto denominator = static_cast<T>(periodic ? size : size - 1);
    const auto two_pi = T{2} * std::numbers::pi_v<T>;
    for (std::size_t i = 0; i < size; ++i) {
        const auto phase = two_pi * static_cast<T>(i) / denominator;
        switch (function) {
        case WindowFunction::Rectangular:
            output[i] = T{1};
            break;
        case WindowFunction::Hann:
            output[i] = T{0.5} * (T{1} - std::cos(phase));
            break;
        case WindowFunction::Hamming:
            output[i] = T{0.54} - T{0.46} * std::cos(phase);
            break;
        case WindowFunction::Blackman:
            output[i] = T{0.42} - T{0.5} * std::cos(phase)
                      + T{0.08} * std::cos(T{2} * phase);
            break;
        default:
            throw HappaError("Unknown window function.");
        }
    }
    return output;
}

template <std::floating_point T>
std::vector<T> apply_window(
    const std::vector<T>& input,
    WindowFunction function,
    bool periodic = false) {
    const auto coefficients = window_coefficients<T>(function, input.size(), periodic);
    auto output = input;
    for (std::size_t i = 0; i < output.size(); ++i)
        output[i] *= coefficients[i];
    return output;
}

template <std::floating_point T>
std::vector<std::complex<T>> apply_window(
    const std::vector<std::complex<T>>& input,
    WindowFunction function,
    bool periodic = false) {
    const auto coefficients = window_coefficients<T>(function, input.size(), periodic);
    auto output = input;
    for (std::size_t i = 0; i < output.size(); ++i)
        output[i] *= coefficients[i];
    return output;
}

}
