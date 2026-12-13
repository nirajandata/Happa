#pragma once

#include "Happa/Signal.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <vector>

namespace happa::test {

inline void test_signal_processing() {
    const auto near = [](double lhs, double rhs, double tolerance = 1e-9) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    const std::vector<std::complex<double>> impulse{
        {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}
    };
    const auto impulse_spectrum = fft(impulse);
    for (const auto& value : impulse_spectrum)
        assert(near(value.real(), 1.0) && near(value.imag(), 0.0));

    for (const auto size : {std::size_t{1}, std::size_t{5}, std::size_t{6},
                            std::size_t{8}, std::size_t{17}}) {
        std::vector<std::complex<double>> input(size);
        for (std::size_t i = 0; i < size; ++i)
            input[i] = {std::sin(static_cast<double>(i) * 0.37),
                        std::cos(static_cast<double>(i) * 0.21)};
        const auto output = ifft(fft(input));
        for (std::size_t i = 0; i < size; ++i) {
            assert(near(output[i].real(), input[i].real(), 1e-8));
            assert(near(output[i].imag(), input[i].imag(), 1e-8));
        }
        if (size == 5 || size == 6) {
            const auto spectrum = fft(input);
            for (std::size_t k = 0; k < size; ++k) {
                std::complex<double> expected{0.0, 0.0};
                for (std::size_t j = 0; j < size; ++j) {
                    const auto angle = -2.0 * std::numbers::pi
                                     * static_cast<double>(j * k)
                                     / static_cast<double>(size);
                    expected += input[j] * std::complex<double>{
                        std::cos(angle), std::sin(angle)
                    };
                }
                assert(near(spectrum[k].real(), expected.real(), 1e-8));
                assert(near(spectrum[k].imag(), expected.imag(), 1e-8));
            }
        }
    }

    const std::vector<std::vector<std::complex<double>>> image{
        {{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}},
        {{4.0, 0.0}, {5.0, 0.0}, {6.0, 0.0}}
    };
    const auto restored_image = ifft2(fft2(image));
    for (std::size_t i = 0; i < image.size(); ++i)
        for (std::size_t j = 0; j < image[i].size(); ++j)
            assert(near(restored_image[i][j].real(), image[i][j].real(), 1e-8));

    for (const std::size_t size : {std::size_t{5}, std::size_t{6}}) {
        std::vector<double> input(size);
        for (std::size_t i = 0; i < size; ++i)
            input[i] = std::sin(static_cast<double>(i) * 0.4) + 0.25 * i;
        const auto spectrum = rfft(input);
        assert(spectrum.size() == size / 2 + 1);
        const auto output = irfft(spectrum, size);
        for (std::size_t i = 0; i < size; ++i)
            assert(near(output[i], input[i], 1e-8));
    }

    const std::vector<std::vector<double>> real_image{
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    };
    const auto real_spectrum = rfft2(real_image);
    assert(real_spectrum.size() == 2 && real_spectrum.front().size() == 2);
    const auto restored_real_image = irfft2(real_spectrum, 2, 3);
    for (std::size_t i = 0; i < real_image.size(); ++i)
        for (std::size_t j = 0; j < real_image[i].size(); ++j)
            assert(near(restored_real_image[i][j], real_image[i][j], 1e-8));

    const std::vector<std::vector<double>> even_real_image{
        {1.0, -2.0, 3.0, 0.5},
        {4.0, 1.0, -1.0, 2.0},
        {0.0, 3.0, 2.0, -4.0}
    };
    const auto restored_even_real_image =
        irfft2(rfft2(even_real_image), 3, 4);
    for (std::size_t i = 0; i < even_real_image.size(); ++i)
        for (std::size_t j = 0; j < even_real_image[i].size(); ++j)
            assert(near(restored_even_real_image[i][j],
                        even_real_image[i][j], 1e-8));

    const auto convolution = convolve(std::vector<double>{1, 2, 3},
                                      std::vector<double>{4, 5});
    const std::vector<double> expected_convolution{4, 13, 22, 15};
    for (std::size_t i = 0; i < expected_convolution.size(); ++i)
        assert(near(convolution[i], expected_convolution[i]));
    const auto convolution_2d =
        convolve2d(std::vector<std::vector<double>>{{1, 2}, {3, 4}},
                   std::vector<std::vector<double>>{{1, 1}});
    const std::vector<std::vector<double>> expected_convolution_2d{
        {1, 3, 2}, {3, 7, 4}
    };
    for (std::size_t i = 0; i < expected_convolution_2d.size(); ++i)
        for (std::size_t j = 0; j < expected_convolution_2d[i].size(); ++j)
            assert(near(convolution_2d[i][j], expected_convolution_2d[i][j]));
    assert(convolve(std::vector<double>{}, std::vector<double>{1}).empty());

    const auto hann = window_coefficients<double>(WindowFunction::Hann, 5);
    assert(near(hann.front(), 0.0));
    assert(near(hann[2], 1.0));
    assert(near(hann.back(), 0.0));
    const auto periodic_hann =
        window_coefficients<double>(WindowFunction::Hann, 4, true);
    assert(near(periodic_hann[1], 0.5));
    const auto weighted = apply_window(
        std::vector<double>{1.0, 1.0, 1.0}, WindowFunction::Hamming);
    assert(near(weighted.front(), 0.08));
    assert(near(weighted[1], 1.0));
    assert(near(weighted.back(), 0.08));

    bool rejected_ragged_input = false;
    try {
        static_cast<void>(fft2(std::vector<std::vector<std::complex<double>>>{
            {{1.0, 0.0}}, {{1.0, 0.0}, {2.0, 0.0}}
        }));
    } catch (const DimensionMismatchError&) {
        rejected_ragged_input = true;
    }
    assert(rejected_ragged_input);

    bool rejected_non_finite_input = false;
    try {
        static_cast<void>(rfft(std::vector<double>{
            std::numeric_limits<double>::infinity()
        }));
    } catch (const NonFiniteError&) {
        rejected_non_finite_input = true;
    }
    assert(rejected_non_finite_input);
}

}
