#pragma once

#include "Happa/SparseMatrix.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <ranges>
#include <vector>

namespace happa {

template <std::floating_point T>
struct LanczosResult {
    std::vector<T> eigenvalues;
    Matrix<T> eigenvectors{0, 0};
    std::vector<T> residual_norms;
    std::size_t iterations{};
    bool converged{false};
};

template <std::floating_point T>
struct ArnoldiResult {
    std::vector<std::complex<T>> eigenvalues;
    std::vector<std::vector<std::complex<T>>> eigenvectors;
    std::vector<T> residual_norms;
    std::size_t iterations{};
    bool converged{false};
};

namespace iterative_eigen_detail {

template <std::floating_point T>
T dot(const std::vector<T>& lhs, const std::vector<T>& rhs) {
    auto result = T{0};
    for (std::size_t i = 0; i < lhs.size(); ++i)
        result += lhs[i] * rhs[i];
    return result;
}

template <std::floating_point T>
T norm(const std::vector<T>& vector) {
    auto result = T{0};
    for (const auto value : vector)
        result = std::hypot(result, value);
    return result;
}

template <std::floating_point T>
std::vector<T> initial_vector(
    std::size_t size, const std::vector<T>& supplied) {
    std::vector<T> vector(size);
    if (!supplied.empty()) {
        if (supplied.size() != size)
            throw DimensionMismatchError("Initial eigenvector size does not match the matrix.");
        vector = supplied;
    } else {
        for (std::size_t i = 0; i < size; ++i) {
            const auto index = static_cast<T>(i + 1);
            vector[i] = std::sin(index * static_cast<T>(1.23456789))
                      + std::cos(index * static_cast<T>(0.31415927));
        }
    }

    auto length = norm(vector);
    if (!std::isfinite(length) || length == T{0})
        throw HappaError("Initial eigenvector must be finite and nonzero.");
    for (auto& value : vector) {
        if (!std::isfinite(value))
            throw NonFiniteError("Initial eigenvector contains a non-finite value.");
        value /= length;
    }
    return vector;
}

template <std::floating_point T>
void validate_matrix(const SparseMatrix<T>& matrix) {
    if (matrix.rows != matrix.cols)
        throw DimensionMismatchError("Eigenvalue iteration requires a square matrix.");
    for (const auto value : matrix.values()) {
        if (!std::isfinite(value))
            throw NonFiniteError("Eigenvalue iteration requires finite matrix values.");
    }
}

template <std::floating_point T>
void validate_symmetric(const SparseMatrix<T>& matrix) {
    validate_matrix(matrix);
    T scale{};
    for (const auto value : matrix.values())
        scale = std::max(scale, std::abs(value));
    const auto tolerance = std::numeric_limits<T>::epsilon()
        * scale * static_cast<T>(std::max(std::size_t{1}, matrix.rows)) * T{8};
    for (std::size_t i = 0; i < matrix.rows; ++i) {
        for (std::size_t index = matrix.row_offsets()[i];
             index < matrix.row_offsets()[i + 1]; ++index) {
            const auto j = matrix.column_indices()[index];
            if (std::abs(matrix.values()[index] - matrix(j, i)) > tolerance)
                throw HappaError("Lanczos iteration requires a symmetric matrix.");
        }
    }
}

inline std::size_t default_iteration_limit(
    std::size_t dimension, std::size_t count) {
    const auto desired = count > (std::numeric_limits<std::size_t>::max() - 32) / 4
        ? std::numeric_limits<std::size_t>::max()
        : std::max(std::size_t{40}, count * 4 + 32);
    return std::min(dimension, desired);
}

template <std::floating_point T>
using Complex = std::complex<T>;

template <std::floating_point T>
using ComplexMatrix = std::vector<std::vector<Complex<T>>>;

template <std::floating_point T>
struct SmallEigenSystem {
    std::vector<Complex<T>> values;
    ComplexMatrix<T> vectors;
    bool converged{false};
};

template <std::floating_point T>
Complex<T> inner_product(
    const std::vector<Complex<T>>& lhs,
    const std::vector<Complex<T>>& rhs) {
    auto result = Complex<T>{0, 0};
    for (std::size_t i = 0; i < lhs.size(); ++i)
        result += std::conj(lhs[i]) * rhs[i];
    return result;
}

template <std::floating_point T>
T complex_norm(const std::vector<Complex<T>>& vector) {
    auto result = T{0};
    for (const auto value : vector)
        result = std::hypot(result, std::abs(value));
    return result;
}

template <std::floating_point T>
SmallEigenSystem<T> complex_qr_eigensystem(ComplexMatrix<T> matrix) {
    const auto size = matrix.size();
    ComplexMatrix<T> accumulated(
        size, std::vector<Complex<T>>(size, Complex<T>{0, 0}));
    for (std::size_t i = 0; i < size; ++i)
        accumulated[i][i] = Complex<T>{1, 0};
    if (size == 0)
        return {};

    const auto epsilon = std::numeric_limits<T>::epsilon();
    auto converged = size == 1;
    auto max_iterations = std::size_t{2000};
    if (size <= std::numeric_limits<std::size_t>::max() / 2000)
        max_iterations *= size;

    for (std::size_t iteration = 0;
         iteration < max_iterations && !converged; ++iteration) {
        converged = true;
        for (std::size_t i = 1; i < size; ++i) {
            const auto scale = std::max(
                T{1}, std::abs(matrix[i][i]) + std::abs(matrix[i - 1][i - 1]));
            if (std::abs(matrix[i][i - 1]) <= epsilon * T{32} * scale)
                matrix[i][i - 1] = Complex<T>{0, 0};
            else
                converged = false;
        }
        if (converged)
            break;

        const auto a = matrix[size - 2][size - 2];
        const auto b = matrix[size - 2][size - 1];
        const auto c = matrix[size - 1][size - 2];
        const auto d = matrix[size - 1][size - 1];
        const auto half_difference = (a - d) / T{2};
        const auto root = std::sqrt(
            half_difference * half_difference + b * c);
        const auto shift_a = (a + d) / T{2} + root;
        const auto shift_b = (a + d) / T{2} - root;
        const auto shift = std::abs(shift_a - d) < std::abs(shift_b - d)
            ? shift_a : shift_b;

        ComplexMatrix<T> q(size, std::vector<Complex<T>>(size));
        ComplexMatrix<T> r(size, std::vector<Complex<T>>(size));
        for (std::size_t column = 0; column < size; ++column) {
            std::vector<Complex<T>> vector(size);
            for (std::size_t row = 0; row < size; ++row) {
                vector[row] = matrix[row][column];
                if (row == column)
                    vector[row] -= shift;
            }

            for (std::size_t prior = 0; prior < column; ++prior) {
                std::vector<Complex<T>> basis(size);
                for (std::size_t row = 0; row < size; ++row)
                    basis[row] = q[row][prior];
                const auto projection = inner_product(basis, vector);
                r[prior][column] += projection;
                for (std::size_t row = 0; row < size; ++row)
                    vector[row] -= projection * basis[row];
            }
            for (std::size_t prior = 0; prior < column; ++prior) {
                std::vector<Complex<T>> basis(size);
                for (std::size_t row = 0; row < size; ++row)
                    basis[row] = q[row][prior];
                const auto correction = inner_product(basis, vector);
                r[prior][column] += correction;
                for (std::size_t row = 0; row < size; ++row)
                    vector[row] -= correction * basis[row];
            }

            auto length = complex_norm(vector);
            const auto diagonal_length = length;
            if (length <= epsilon * T{16}) {
                bool found = false;
                for (std::size_t candidate = 0; candidate < size && !found; ++candidate) {
                    std::ranges::fill(vector, Complex<T>{0, 0});
                    vector[candidate] = Complex<T>{1, 0};
                    for (std::size_t prior = 0; prior < column; ++prior) {
                        std::vector<Complex<T>> basis(size);
                        for (std::size_t row = 0; row < size; ++row)
                            basis[row] = q[row][prior];
                        const auto projection = inner_product(basis, vector);
                        for (std::size_t row = 0; row < size; ++row)
                            vector[row] -= projection * basis[row];
                    }
                    length = complex_norm(vector);
                    found = length > epsilon * T{16};
                }
            }
            if (length <= epsilon * T{16})
                return {{}, {}, false};
            r[column][column] = Complex<T>{diagonal_length, 0};
            for (std::size_t row = 0; row < size; ++row)
                q[row][column] = vector[row] / length;
        }

        ComplexMatrix<T> next(size, std::vector<Complex<T>>(size));
        ComplexMatrix<T> next_accumulated(size, std::vector<Complex<T>>(size));
        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t k = 0; k < size; ++k) {
                for (std::size_t j = 0; j < size; ++j) {
                    next[i][j] += r[i][k] * q[k][j];
                    next_accumulated[i][j] += accumulated[i][k] * q[k][j];
                }
            }
            next[i][i] += shift;
        }
        matrix = std::move(next);
        accumulated = std::move(next_accumulated);
    }

    SmallEigenSystem<T> result;
    result.converged = converged;
    result.values.resize(size);
    result.vectors.assign(size, std::vector<Complex<T>>(size, Complex<T>{0, 0}));
    for (std::size_t index = 0; index < size; ++index) {
        const auto eigenvalue = matrix[index][index];
        result.values[index] = eigenvalue;
        std::vector<Complex<T>> schur_vector(size, Complex<T>{0, 0});
        schur_vector[index] = Complex<T>{1, 0};
        for (std::size_t row = index; row-- > 0;) {
            auto value = Complex<T>{0, 0};
            for (std::size_t column = row + 1; column <= index; ++column)
                value += matrix[row][column] * schur_vector[column];
            auto denominator = matrix[row][row] - eigenvalue;
            if (std::abs(denominator) <= epsilon * T{32})
                denominator = Complex<T>{epsilon * T{32}, 0};
            schur_vector[row] = -value / denominator;
        }

        std::vector<Complex<T>> eigenvector(size, Complex<T>{0, 0});
        for (std::size_t row = 0; row < size; ++row)
            for (std::size_t column = 0; column < size; ++column)
                eigenvector[row] += accumulated[row][column] * schur_vector[column];
        const auto length = complex_norm(eigenvector);
        if (length == T{0} || !std::isfinite(length))
            return {{}, {}, false};
        for (std::size_t row = 0; row < size; ++row)
            result.vectors[row][index] = eigenvector[row] / length;
    }
    return result;
}

}

template <std::floating_point T>
LanczosResult<T> lanczos_eigenpairs(
    const SparseMatrix<T>& matrix,
    std::size_t eigenpair_count,
    std::size_t max_iterations = 0,
    T tolerance = static_cast<T>(1e-10),
    const std::vector<T>& starting_vector = {}) {
    iterative_eigen_detail::validate_symmetric(matrix);
    if (eigenpair_count == 0 || eigenpair_count > matrix.rows)
        throw DimensionMismatchError("Lanczos eigenpair count must be between one and matrix size.");
    if (!std::isfinite(tolerance) || tolerance <= T{0})
        throw HappaError("Lanczos tolerance must be finite and positive.");
    if (matrix.rows == 0)
        throw DimensionMismatchError("Lanczos iteration requires a non-empty matrix.");

    if (max_iterations == 0)
        max_iterations = iterative_eigen_detail::default_iteration_limit(
            matrix.rows, eigenpair_count);
    max_iterations = std::min(max_iterations, matrix.rows);
    if (max_iterations == 0)
        throw HappaError("Lanczos iteration limit must be positive.");

    std::vector<std::vector<T>> basis;
    basis.reserve(max_iterations);
    basis.push_back(iterative_eigen_detail::initial_vector(
        matrix.rows, starting_vector));
    std::vector<T> diagonal;
    std::vector<T> off_diagonal;
    auto previous = std::vector<T>(matrix.rows, T{0});
    auto previous_beta = T{0};
    LanczosResult<T> result;

    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
        const auto& current = basis.back();
        auto residual = matrix.multiply(current);
        for (std::size_t i = 0; i < matrix.rows; ++i)
            residual[i] -= previous_beta * previous[i];
        const auto alpha = iterative_eigen_detail::dot(current, residual);
        diagonal.push_back(alpha);
        for (std::size_t i = 0; i < matrix.rows; ++i)
            residual[i] -= alpha * current[i];

        for (std::size_t pass = 0; pass < 2; ++pass) {
            for (const auto& vector : basis) {
                const auto projection =
                    iterative_eigen_detail::dot(vector, residual);
                for (std::size_t i = 0; i < matrix.rows; ++i)
                    residual[i] -= projection * vector[i];
            }
        }

        const auto beta = iterative_eigen_detail::norm(residual);
        if (!std::isfinite(alpha) || !std::isfinite(beta))
            throw NumericalBreakdownError("Lanczos iteration produced non-finite values.");
        result.iterations = iteration + 1;

        Matrix<T> projected(result.iterations, result.iterations);
        for (std::size_t i = 0; i < result.iterations; ++i) {
            projected(i, i) = diagonal[i];
            if (i + 1 < result.iterations) {
                projected(i, i + 1) = off_diagonal[i];
                projected(i + 1, i) = off_diagonal[i];
            }
        }
        auto [ritz_values, ritz_vectors] = projected.symmetric_eigen();
        const auto returned = std::min(eigenpair_count, result.iterations);
        result.eigenvalues.assign(ritz_values.begin(),
                                  ritz_values.begin()
                                      + static_cast<std::ptrdiff_t>(returned));
        result.residual_norms.resize(returned);
        result.eigenvectors = Matrix<T>(matrix.rows, returned);

        auto all_converged = result.iterations >= eigenpair_count;
        for (std::size_t pair = 0; pair < returned; ++pair) {
            auto last_component = ritz_vectors(result.iterations - 1, pair);
            auto estimate = beta * std::abs(last_component);
            if (beta <= std::numeric_limits<T>::epsilon()
                             * std::max(T{1}, std::abs(alpha))
                             * static_cast<T>(matrix.rows))
                estimate = T{0};
            result.residual_norms[pair] = estimate;
            if (estimate > tolerance * std::max(T{1}, std::abs(ritz_values[pair])))
                all_converged = false;
            for (std::size_t basis_index = 0;
                 basis_index < result.iterations; ++basis_index) {
                const auto weight = ritz_vectors(basis_index, pair);
                for (std::size_t row = 0; row < matrix.rows; ++row)
                    result.eigenvectors(row, pair) +=
                        basis[basis_index][row] * weight;
            }
        }
        if (all_converged || beta == T{0}) {
            result.converged = all_converged || returned == eigenpair_count;
            if (beta == T{0})
                result.residual_norms.assign(returned, T{0});
            return result;
        }
        if (iteration + 1 == max_iterations)
            break;

        off_diagonal.push_back(beta);
        previous = current;
        previous_beta = beta;
        for (auto& value : residual)
            value /= beta;
        basis.push_back(std::move(residual));
    }
    result.converged = false;
    return result;
}

template <std::floating_point T>
ArnoldiResult<T> arnoldi_eigenpairs(
    const SparseMatrix<T>& matrix,
    std::size_t eigenpair_count,
    std::size_t max_iterations = 0,
    T tolerance = static_cast<T>(1e-10),
    const std::vector<T>& starting_vector = {}) {
    iterative_eigen_detail::validate_matrix(matrix);
    if (eigenpair_count == 0 || eigenpair_count > matrix.rows)
        throw DimensionMismatchError("Arnoldi eigenpair count must be between one and matrix size.");
    if (!std::isfinite(tolerance) || tolerance <= T{0})
        throw HappaError("Arnoldi tolerance must be finite and positive.");
    if (matrix.rows == 0)
        throw DimensionMismatchError("Arnoldi iteration requires a non-empty matrix.");

    if (max_iterations == 0)
        max_iterations = iterative_eigen_detail::default_iteration_limit(
            matrix.rows, eigenpair_count);
    max_iterations = std::min(max_iterations, matrix.rows);
    if (max_iterations == 0)
        throw HappaError("Arnoldi iteration limit must be positive.");

    std::vector<std::vector<T>> basis;
    basis.reserve(max_iterations + 1);
    basis.push_back(iterative_eigen_detail::initial_vector(
        matrix.rows, starting_vector));
    Matrix<T> hessenberg(max_iterations + 1, max_iterations);
    ArnoldiResult<T> result;

    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
        auto residual = matrix.multiply(basis[iteration]);
        for (std::size_t pass = 0; pass < 2; ++pass) {
            for (std::size_t prior = 0; prior <= iteration; ++prior) {
                const auto projection = iterative_eigen_detail::dot(
                    basis[prior], residual);
                hessenberg(prior, iteration) += projection;
                for (std::size_t i = 0; i < matrix.rows; ++i)
                    residual[i] -= projection * basis[prior][i];
            }
        }
        const auto beta = iterative_eigen_detail::norm(residual);
        if (!std::isfinite(beta))
            throw NumericalBreakdownError("Arnoldi iteration produced a non-finite residual.");
        hessenberg(iteration + 1, iteration) = beta;
        result.iterations = iteration + 1;

        iterative_eigen_detail::ComplexMatrix<T> projected(
            result.iterations,
            std::vector<std::complex<T>>(result.iterations));
        for (std::size_t i = 0; i < result.iterations; ++i)
            for (std::size_t j = 0; j < result.iterations; ++j)
                projected[i][j] = {hessenberg(i, j), T{0}};

        auto small = iterative_eigen_detail::complex_qr_eigensystem(
            std::move(projected));
        if (!small.converged) {
            result.converged = false;
            return result;
        }

        std::vector<std::size_t> order(result.iterations);
        std::iota(order.begin(), order.end(), 0);
        std::ranges::sort(order, [&](std::size_t lhs, std::size_t rhs) {
            return std::abs(small.values[lhs]) > std::abs(small.values[rhs]);
        });
        const auto returned = std::min(eigenpair_count, result.iterations);
        result.eigenvalues.resize(returned);
        result.eigenvectors.assign(
            returned, std::vector<std::complex<T>>(matrix.rows));
        result.residual_norms.resize(returned);
        auto all_converged = result.iterations >= eigenpair_count;

        for (std::size_t pair = 0; pair < returned; ++pair) {
            const auto small_index = order[pair];
            const auto eigenvalue = small.values[small_index];
            result.eigenvalues[pair] = eigenvalue;
            auto& eigenvector = result.eigenvectors[pair];
            for (std::size_t k = 0; k < result.iterations; ++k) {
                const auto coefficient = small.vectors[k][small_index];
                for (std::size_t row = 0; row < matrix.rows; ++row)
                    eigenvector[row] += basis[k][row] * coefficient;
            }
            const auto vector_norm =
                iterative_eigen_detail::complex_norm(eigenvector);
            if (vector_norm == T{0} || !std::isfinite(vector_norm))
                throw NumericalBreakdownError("Arnoldi Ritz vector is not finite.");
            for (auto& value : eigenvector)
                value /= vector_norm;

            std::vector<T> real_part(matrix.rows);
            std::vector<T> imaginary_part(matrix.rows);
            for (std::size_t row = 0; row < matrix.rows; ++row) {
                real_part[row] = eigenvector[row].real();
                imaginary_part[row] = eigenvector[row].imag();
            }
            const auto product_real = matrix.multiply(real_part);
            const auto product_imaginary = matrix.multiply(imaginary_part);
            auto residual_norm = T{0};
            for (std::size_t row = 0; row < matrix.rows; ++row) {
                const auto real_residual = product_real[row]
                    - eigenvalue.real() * real_part[row]
                    + eigenvalue.imag() * imaginary_part[row];
                const auto imaginary_residual = product_imaginary[row]
                    - eigenvalue.real() * imaginary_part[row]
                    - eigenvalue.imag() * real_part[row];
                residual_norm = std::hypot(
                    residual_norm, std::hypot(real_residual, imaginary_residual));
            }
            result.residual_norms[pair] = residual_norm;
            if (residual_norm > tolerance
                    * std::max(T{1}, std::abs(eigenvalue)))
                all_converged = false;
        }
        if (all_converged) {
            result.converged = true;
            return result;
        }
        if (beta <= std::numeric_limits<T>::epsilon()
                        * static_cast<T>(matrix.rows)
                        * std::max(T{1}, iterative_eigen_detail::norm(
                            matrix.multiply(basis[iteration])))) {
            break;
        }
        if (iteration + 1 < max_iterations) {
            for (auto& value : residual)
                value /= beta;
            basis.push_back(std::move(residual));
        }
    }
    result.converged = result.eigenvalues.size() == eigenpair_count;
    for (std::size_t pair = 0; pair < result.residual_norms.size(); ++pair) {
        if (result.residual_norms[pair]
            > tolerance * std::max(T{1}, std::abs(result.eigenvalues[pair]))) {
            result.converged = false;
            break;
        }
    }
    return result;
}

}
