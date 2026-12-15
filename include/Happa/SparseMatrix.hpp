#pragma once

#ifndef HAPPA_MODULE_INTERFACE
#include "Happa/Matrix.hpp"
#include "Happa/Error.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
#endif

namespace happa {

template<MatrixElement T>
class SparseMatrix {
public:
    struct Triplet {
        std::size_t row;
        std::size_t column;
        T value;
    };

    struct ILU0Factorization {
        std::size_t size{};
        std::vector<std::size_t> row_offsets;
        std::vector<std::size_t> column_indices;
        std::vector<std::size_t> diagonal_positions;
        std::vector<T> factors;

        [[nodiscard]] std::vector<T> solve(
            std::span<const T> right_hand_side) const
            requires std::floating_point<T> {
            if (right_hand_side.size() != size)
                throw DimensionMismatchError("ILU0 right-hand side size mismatch.");
            for (const auto value : right_hand_side) {
                if (!std::isfinite(value))
                    throw NonFiniteError("ILU0 right-hand side must be finite.");
            }

            std::vector<T> solution(right_hand_side.begin(), right_hand_side.end());
            for (std::size_t i = 0; i < size; ++i) {
                for (std::size_t index = row_offsets[i];
                     index < diagonal_positions[i]; ++index)
                    solution[i] -= factors[index] * solution[column_indices[index]];
            }
            for (std::size_t i = size; i-- > 0;) {
                for (std::size_t index = diagonal_positions[i] + 1;
                     index < row_offsets[i + 1]; ++index)
                    solution[i] -= factors[index] * solution[column_indices[index]];
                solution[i] /= factors[diagonal_positions[i]];
            }
            return solution;
        }
    };

    struct IC0Factorization {
        std::size_t size{};
        std::vector<std::size_t> row_offsets;
        std::vector<std::size_t> column_indices;
        std::vector<std::size_t> diagonal_positions;
        std::vector<T> factors;
        std::vector<std::size_t> transpose_offsets;
        std::vector<std::size_t> transpose_rows;
        std::vector<T> transpose_values;

        [[nodiscard]] std::vector<T> solve(
            std::span<const T> right_hand_side) const
            requires std::floating_point<T> {
            if (right_hand_side.size() != size)
                throw DimensionMismatchError("IC0 right-hand side size mismatch.");
            for (const auto value : right_hand_side) {
                if (!std::isfinite(value))
                    throw NonFiniteError("IC0 right-hand side must be finite.");
            }

            std::vector<T> intermediate(size, T{0});
            for (std::size_t i = 0; i < size; ++i) {
                auto value = right_hand_side[i];
                for (std::size_t index = row_offsets[i];
                     index < diagonal_positions[i]; ++index)
                    value -= factors[index] * intermediate[column_indices[index]];
                intermediate[i] = value / factors[diagonal_positions[i]];
            }

            std::vector<T> solution(size, T{0});
            for (std::size_t i = size; i-- > 0;) {
                auto value = intermediate[i];
                for (std::size_t index = transpose_offsets[i];
                     index < transpose_offsets[i + 1]; ++index) {
                    const auto row = transpose_rows[index];
                    if (row > i)
                        value -= transpose_values[index] * solution[row];
                }
                solution[i] = value / factors[diagonal_positions[i]];
            }
            return solution;
        }
    };

    SparseMatrix() : row_offsets_(1, 0) {}

    SparseMatrix(std::size_t row_count, std::size_t column_count, std::vector<Triplet> entries)
        : rows(row_count), cols(column_count), row_offsets_(row_count + 1, 0) {
        for (const auto& entry : entries) {
            if (entry.row >= rows || entry.column >= cols)
                throw std::out_of_range("Sparse matrix entry index out of range");
        }
        std::ranges::sort(entries, [](const Triplet& lhs, const Triplet& rhs) {
            return lhs.row < rhs.row ||
                   (lhs.row == rhs.row && lhs.column < rhs.column);
        });

        for (std::size_t i = 0; i < entries.size();) {
            const auto row = entries[i].row;
            const auto column = entries[i].column;
            T value{};
            do {
                value += entries[i].value;
                ++i;
            } while (i < entries.size() &&
                     entries[i].row == row &&
                     entries[i].column == column);

            if (value != T{0}) {
                column_indices_.push_back(column);
                values_.push_back(value);
                ++row_offsets_[row + 1];
            }
        }

        std::partial_sum(row_offsets_.begin(), row_offsets_.end(), row_offsets_.begin());
    }

    explicit SparseMatrix(const Matrix<T>& dense)
        : rows(dense.rows), cols(dense.cols), row_offsets_(dense.rows + 1, 0) {
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                const T value = dense(i, j);
                if (value != T{0}) {
                    column_indices_.push_back(j);
                    values_.push_back(value);
                    ++row_offsets_[i + 1];
                }
            }
        }
        std::partial_sum(row_offsets_.begin(), row_offsets_.end(), row_offsets_.begin());
    }

    [[nodiscard]] std::size_t nnz() const noexcept {
        return values_.size();
    }

    [[nodiscard]] std::span<const std::size_t> row_offsets() const noexcept {
        return row_offsets_;
    }

    [[nodiscard]] std::span<const std::size_t> column_indices() const noexcept {
        return column_indices_;
    }

    [[nodiscard]] std::span<const T> values() const noexcept {
        return values_;
    }

    [[nodiscard]] T operator()(std::size_t row, std::size_t column) const {
        if (row >= rows || column >= cols)
            throw std::out_of_range("Sparse matrix index out of range");
        const auto first = column_indices_.begin() + static_cast<std::ptrdiff_t>(row_offsets_[row]);
        const auto last = column_indices_.begin() + static_cast<std::ptrdiff_t>(row_offsets_[row + 1]);
        const auto found = std::lower_bound(first, last, column);
        if (found == last || *found != column) return T{0};
        return values_[static_cast<std::size_t>(found - column_indices_.begin())];
    }

    [[nodiscard]] std::vector<T> multiply(std::span<const T> vector) const {
        if (vector.size() != cols)
            throw std::invalid_argument("Dimension mismatch with sparse matrix vector");

        std::vector<T> result(rows, T{0});
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index)
                result[i] += values_[index] * vector[column_indices_[index]];
        }
        return result;
    }

    [[nodiscard]] Matrix<T> multiply(const Matrix<T>& matrix) const {
        if (cols != matrix.rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix");

        Matrix<T> result(rows, matrix.cols);
        constexpr std::size_t column_block = 256;
        for (std::size_t j0 = 0; j0 < matrix.cols; j0 += column_block) {
            const std::size_t j1 = std::min(j0 + column_block, matrix.cols);
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                    const auto k = column_indices_[index];
                    const auto value = values_[index];
                    for (std::size_t j = j0; j < j1; ++j)
                        result(i, j) += value * matrix(k, j);
                }
            }
        }
        return result;
    }

    [[nodiscard]] SparseMatrix multiply(const SparseMatrix& other) const {
        if (cols != other.rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix");

        std::vector<T> accumulated(other.cols, T{0});
        std::vector<std::size_t> marked(other.cols, std::numeric_limits<std::size_t>::max());
        std::vector<std::size_t> touched;
        std::vector<Triplet> entries;

        for (std::size_t i = 0; i < rows; ++i) {
            touched.clear();
            for (std::size_t left = row_offsets_[i]; left < row_offsets_[i + 1]; ++left) {
                const auto k = column_indices_[left];
                for (std::size_t right = other.row_offsets_[k];
                     right < other.row_offsets_[k + 1]; ++right) {
                    const auto column = other.column_indices_[right];
                    if (marked[column] != i) {
                        marked[column] = i;
                        accumulated[column] = T{0};
                        touched.push_back(column);
                    }
                    accumulated[column] += values_[left] * other.values_[right];
                }
            }

            std::ranges::sort(touched);
            for (const auto column : touched) {
                if (accumulated[column] != T{0})
                    entries.push_back({i, column, accumulated[column]});
            }
        }

        return SparseMatrix(rows, other.cols, std::move(entries));
    }

    [[nodiscard]] SparseMatrix transpose() const {
        std::vector<std::size_t> transposed_offsets(cols + 1, 0);
        for (const auto column : column_indices_)
            ++transposed_offsets[column + 1];
        std::partial_sum(
            transposed_offsets.begin(),
            transposed_offsets.end(),
            transposed_offsets.begin()
        );

        auto next = transposed_offsets;
        std::vector<std::size_t> transposed_columns(values_.size());
        std::vector<T> transposed_values(values_.size());
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto transposed_row = column_indices_[index];
                const auto destination = next[transposed_row]++;
                transposed_columns[destination] = i;
                transposed_values[destination] = values_[index];
            }
        }

        return SparseMatrix(
            cols,
            rows,
            std::move(transposed_offsets),
            std::move(transposed_columns),
            std::move(transposed_values)
        );
    }

    [[nodiscard]] SparseMatrix operator+(const SparseMatrix& other) const {
        return combine(other, false);
    }

    [[nodiscard]] SparseMatrix operator-(const SparseMatrix& other) const {
        return combine(other, true);
    }

    [[nodiscard]] Matrix<T> to_dense() const {
        Matrix<T> result(rows, cols);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index)
                result(i, column_indices_[index]) = values_[index];
        }
        return result;
    }

    [[nodiscard]] std::vector<T> solve_conjugate_gradient(
        std::span<const T> right_hand_side,
        T tolerance = T{1e-10},
        std::size_t max_iterations = 0
    ) const requires std::floating_point<T> {
        if (rows != cols)
            throw std::invalid_argument("Conjugate gradient requires a square matrix");
        if (right_hand_side.size() != rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix vector");
        if (!std::isfinite(tolerance) || tolerance <= T{0})
            throw std::invalid_argument("Tolerance must be finite and positive");

        T scale{};
        for (const auto value : values_) {
            if (!std::isfinite(value))
                throw std::invalid_argument("Conjugate gradient requires finite matrix values");
            scale = std::max(scale, std::abs(value));
        }
        for (const auto value : right_hand_side) {
            if (!std::isfinite(value))
                throw std::invalid_argument("Right-hand side must contain finite values");
        }

        const T symmetry_tolerance = std::numeric_limits<T>::epsilon()
                                   * scale * static_cast<T>(std::max(std::size_t{1}, rows)) * T{8};
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto j = column_indices_[index];
                if (std::abs(values_[index] - (*this)(j, i)) > symmetry_tolerance)
                    throw std::invalid_argument("Conjugate gradient requires a symmetric matrix");
            }
        }

        std::vector<T> solution(rows, T{0});
        std::vector<T> residual(right_hand_side.begin(), right_hand_side.end());
        std::vector<T> direction = residual;
        T residual_squared{};
        for (const auto value : residual) residual_squared += value * value;
        if (residual_squared == T{0}) return solution;

        const T target = tolerance * std::sqrt(residual_squared);
        if (max_iterations == 0) {
            max_iterations = rows > std::numeric_limits<std::size_t>::max() / 10
                           ? std::numeric_limits<std::size_t>::max()
                           : std::max(std::size_t{1}, rows * 10);
        }

        std::vector<T> product(rows);
        for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
            std::ranges::fill(product, T{0});
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index)
                    product[i] += values_[index] * direction[column_indices_[index]];
            }

            T denominator{};
            for (std::size_t i = 0; i < rows; ++i)
                denominator += direction[i] * product[i];
            if (!std::isfinite(denominator) || denominator <= T{0})
                throw std::runtime_error("Conjugate gradient encountered non-positive curvature");

            const T alpha = residual_squared / denominator;
            for (std::size_t i = 0; i < rows; ++i) {
                solution[i] += alpha * direction[i];
                residual[i] -= alpha * product[i];
            }

            T next_residual_squared{};
            for (const auto value : residual)
                next_residual_squared += value * value;
            if (!std::isfinite(next_residual_squared))
                throw std::runtime_error("Conjugate gradient residual became non-finite");
            if (std::sqrt(next_residual_squared) <= target) return solution;

            const T beta = next_residual_squared / residual_squared;
            for (std::size_t i = 0; i < rows; ++i)
                direction[i] = residual[i] + beta * direction[i];
            residual_squared = next_residual_squared;
        }

        throw ConvergenceError("Conjugate gradient did not converge within max_iterations");
    }

    [[nodiscard]] std::vector<T> solve_preconditioned_conjugate_gradient(
        std::span<const T> right_hand_side,
        T tolerance = T{1e-10},
        std::size_t max_iterations = 0
    ) const requires std::floating_point<T> {
        if (rows != cols)
            throw std::invalid_argument("Preconditioned conjugate gradient requires a square matrix");
        if (right_hand_side.size() != rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix vector");
        if (!std::isfinite(tolerance) || tolerance <= T{0})
            throw std::invalid_argument("Tolerance must be finite and positive");

        T scale{};
        std::vector<T> diagonal(rows, T{0});
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto column = column_indices_[index];
                const auto value = values_[index];
                if (!std::isfinite(value))
                    throw std::invalid_argument("Preconditioned conjugate gradient requires finite matrix values");
                scale = std::max(scale, std::abs(value));
                if (i == column) diagonal[i] = value;
            }
        }
        for (const auto value : right_hand_side) {
            if (!std::isfinite(value))
                throw std::invalid_argument("Right-hand side must contain finite values");
        }

        const T symmetry_tolerance = std::numeric_limits<T>::epsilon()
                                   * scale * static_cast<T>(std::max(std::size_t{1}, rows)) * T{8};
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto j = column_indices_[index];
                if (std::abs(values_[index] - (*this)(j, i)) > symmetry_tolerance)
                    throw std::invalid_argument("Preconditioned conjugate gradient requires a symmetric matrix");
            }
        }
        for (const auto value : diagonal) {
            if (value <= T{0})
                throw std::invalid_argument("Jacobi preconditioner requires positive diagonal entries");
        }

        std::vector<T> solution(rows, T{0});
        std::vector<T> residual(right_hand_side.begin(), right_hand_side.end());
        T residual_squared{};
        for (const auto value : residual)
            residual_squared += value * value;
        if (residual_squared == T{0}) return solution;

        std::vector<T> preconditioned(rows);
        for (std::size_t i = 0; i < rows; ++i)
            preconditioned[i] = residual[i] / diagonal[i];
        std::vector<T> direction = preconditioned;
        T preconditioned_residual{};
        for (std::size_t i = 0; i < rows; ++i)
            preconditioned_residual += residual[i] * preconditioned[i];

        const T target = tolerance * std::sqrt(residual_squared);
        if (max_iterations == 0)
            max_iterations = std::max(std::size_t{1}, rows * 10);

        std::vector<T> product(rows);
        for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
            std::ranges::fill(product, T{0});
            for (std::size_t i = 0; i < rows; ++i) {
                for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index)
                    product[i] += values_[index] * direction[column_indices_[index]];
            }

            T denominator{};
            for (std::size_t i = 0; i < rows; ++i)
                denominator += direction[i] * product[i];
            if (!std::isfinite(denominator) || denominator <= T{0})
                throw std::runtime_error("Preconditioned conjugate gradient encountered non-positive curvature");

            const T alpha = preconditioned_residual / denominator;
            for (std::size_t i = 0; i < rows; ++i) {
                solution[i] += alpha * direction[i];
                residual[i] -= alpha * product[i];
            }

            T residual_norm{};
            T next_preconditioned_residual{};
            for (std::size_t i = 0; i < rows; ++i) {
                residual_norm += residual[i] * residual[i];
                preconditioned[i] = residual[i] / diagonal[i];
                next_preconditioned_residual += residual[i] * preconditioned[i];
            }
            if (!std::isfinite(residual_norm))
                throw std::runtime_error("Preconditioned conjugate gradient residual became non-finite");
            if (std::sqrt(residual_norm) <= target) return solution;

            const T beta = next_preconditioned_residual / preconditioned_residual;
            for (std::size_t i = 0; i < rows; ++i)
                direction[i] = preconditioned[i] + beta * direction[i];
            preconditioned_residual = next_preconditioned_residual;
        }

        throw ConvergenceError("Preconditioned conjugate gradient did not converge within max_iterations");
    }

    [[nodiscard]] std::vector<T> solve_bicgstab(
        std::span<const T> right_hand_side,
        T tolerance = T{1e-10},
        std::size_t max_iterations = 0
    ) const requires std::floating_point<T> {
        if (rows != cols)
            throw std::invalid_argument("BiCGSTAB requires a square matrix");
        if (right_hand_side.size() != rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix vector");
        if (!std::isfinite(tolerance) || tolerance <= T{0})
            throw std::invalid_argument("Tolerance must be finite and positive");

        validate_vector(right_hand_side);
        for (const auto value : values_) {
            if (!std::isfinite(value))
                throw std::invalid_argument("BiCGSTAB requires finite matrix values");
        }

        std::vector<T> solution(rows, T{0});
        std::vector<T> residual(right_hand_side.begin(), right_hand_side.end());
        T residual_norm = norm2(residual);
        if (residual_norm == T{0}) return solution;
        const T target = tolerance * residual_norm;
        std::vector<T> shadow = residual;
        std::vector<T> direction(rows, T{0});
        T rho_previous = T{1};
        T alpha = T{1};
        T omega = T{1};
        if (max_iterations == 0)
            max_iterations = std::max(std::size_t{1}, rows * 20);

        for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
            const T rho = dot(shadow, residual);
            if (std::abs(rho) <=
                std::numeric_limits<T>::epsilon() * std::max(norm2(shadow), T{1}) * residual_norm)
                throw NumericalBreakdownError("BiCGSTAB breakdown: rho is too small");

            const T beta = (rho / rho_previous) * (alpha / omega);
            const auto previous_direction_product = multiply(direction);
            for (std::size_t i = 0; i < rows; ++i)
                direction[i] = residual[i]
                             + beta * (direction[i] - omega * previous_direction_product[i]);

            const auto direction_product = multiply(direction);
            const T denominator = dot(shadow, direction_product);
            if (std::abs(denominator) <=
                std::numeric_limits<T>::epsilon() * norm2(shadow) * norm2(direction_product))
                throw NumericalBreakdownError("BiCGSTAB breakdown: alpha denominator is too small");
            alpha = rho / denominator;

            std::vector<T> intermediate(rows);
            for (std::size_t i = 0; i < rows; ++i)
                intermediate[i] = residual[i] - alpha * direction_product[i];
            const T intermediate_norm = norm2(intermediate);
            if (intermediate_norm <= target) {
                for (std::size_t i = 0; i < rows; ++i)
                    solution[i] += alpha * direction[i];
                return solution;
            }

            const auto intermediate_product = multiply(intermediate);
            const T omega_denominator = dot(intermediate_product, intermediate_product);
            if (omega_denominator <=
                std::numeric_limits<T>::epsilon()
                * norm2(intermediate_product) * norm2(intermediate_product))
                throw NumericalBreakdownError("BiCGSTAB breakdown: omega denominator is too small");
            omega = dot(intermediate_product, intermediate) / omega_denominator;
            if (!std::isfinite(omega) || omega == T{0})
                throw NumericalBreakdownError("BiCGSTAB breakdown: omega is too small");

            for (std::size_t i = 0; i < rows; ++i) {
                solution[i] += alpha * direction[i] + omega * intermediate[i];
                residual[i] = intermediate[i] - omega * intermediate_product[i];
            }
            residual_norm = norm2(residual);
            if (!std::isfinite(residual_norm))
                throw NonFiniteError("BiCGSTAB residual became non-finite");
            if (residual_norm <= target) return solution;
            rho_previous = rho;
        }

        throw ConvergenceError("BiCGSTAB did not converge within max_iterations");
    }

    [[nodiscard]] std::vector<T> solve_gmres(
        std::span<const T> right_hand_side,
        std::size_t restart = 30,
        T tolerance = T{1e-10},
        std::size_t max_iterations = 0
    ) const requires std::floating_point<T> {
        if (rows != cols)
            throw std::invalid_argument("GMRES requires a square matrix");
        if (right_hand_side.size() != rows)
            throw std::invalid_argument("Dimension mismatch with sparse matrix vector");
        if (restart == 0)
            throw std::invalid_argument("GMRES restart must be positive");
        if (!std::isfinite(tolerance) || tolerance <= T{0})
            throw std::invalid_argument("Tolerance must be finite and positive");

        validate_vector(right_hand_side);
        for (const auto value : values_) {
            if (!std::isfinite(value))
                throw std::invalid_argument("GMRES requires finite matrix values");
        }

        std::vector<T> solution(rows, T{0});
        const T right_hand_side_norm = norm2(right_hand_side);
        if (right_hand_side_norm == T{0}) return solution;
        const T target = tolerance * right_hand_side_norm;
        if (max_iterations == 0)
            max_iterations = std::max(std::size_t{1}, rows * 20);

        for (std::size_t outer = 0; outer < max_iterations;) {
            const auto product = multiply(solution);
            std::vector<T> residual(rows);
            for (std::size_t i = 0; i < rows; ++i)
                residual[i] = right_hand_side[i] - product[i];
            T residual_norm = norm2(residual);
            if (residual_norm <= target) return solution;
            if (!std::isfinite(residual_norm))
                throw NonFiniteError("GMRES residual became non-finite");

            const std::size_t basis_count = std::min(restart, max_iterations - outer);
            std::vector<std::vector<T>> basis(basis_count + 1, std::vector<T>(rows, T{0}));
            for (std::size_t i = 0; i < rows; ++i)
                basis[0][i] = residual[i] / residual_norm;

            std::vector<std::vector<T>> hessenberg(
                basis_count + 1,
                std::vector<T>(basis_count, T{0})
            );
            std::vector<T> g(basis_count + 1, T{0});
            g[0] = residual_norm;
            std::vector<T> cosine(basis_count, T{1});
            std::vector<T> sine(basis_count, T{0});
            std::size_t used = 0;

            for (std::size_t j = 0; j < basis_count; ++j) {
                const auto basis_product = multiply(basis[j]);
                basis[j + 1] = basis_product;
                for (std::size_t i = 0; i <= j; ++i) {
                    hessenberg[i][j] = dot(basis[i], basis[j + 1]);
                    for (std::size_t k = 0; k < rows; ++k)
                        basis[j + 1][k] -= hessenberg[i][j] * basis[i][k];
                }

                T next_norm = norm2(basis[j + 1]);
                if (!std::isfinite(next_norm))
                    throw std::runtime_error("GMRES basis became non-finite");
                hessenberg[j + 1][j] = next_norm;
                if (next_norm <=
                    std::numeric_limits<T>::epsilon() * std::max(norm2(basis_product), T{1}))
                    next_norm = T{0};
                else {
                    for (std::size_t k = 0; k < rows; ++k)
                        basis[j + 1][k] /= next_norm;
                }

                for (std::size_t i = 0; i < j; ++i) {
                    const T first = cosine[i] * hessenberg[i][j]
                                  + sine[i] * hessenberg[i + 1][j];
                    const T second = -sine[i] * hessenberg[i][j]
                                   + cosine[i] * hessenberg[i + 1][j];
                    hessenberg[i][j] = first;
                    hessenberg[i + 1][j] = second;
                }

                const T first = hessenberg[j][j];
                const T second = hessenberg[j + 1][j];
                const T rotation_norm = std::hypot(first, second);
                if (rotation_norm == T{0}) {
                    cosine[j] = T{1};
                    sine[j] = T{0};
                } else {
                    cosine[j] = first / rotation_norm;
                    sine[j] = second / rotation_norm;
                }
                hessenberg[j][j] = cosine[j] * first + sine[j] * second;
                hessenberg[j + 1][j] = T{0};

                const T g_first = cosine[j] * g[j] + sine[j] * g[j + 1];
                const T g_second = -sine[j] * g[j] + cosine[j] * g[j + 1];
                g[j] = g_first;
                g[j + 1] = g_second;
                used = j + 1;
                residual_norm = std::abs(g[j + 1]);
                if (residual_norm <= target) break;
                if (next_norm == T{0}) break;
            }

            std::vector<T> coordinates(used, T{0});
            for (size_t i = used; i-- > 0;) {
                T value = g[i];
                for (size_t j = i + 1; j < used; ++j)
                    value -= hessenberg[i][j] * coordinates[j];
                if (hessenberg[i][i] == T{0})
                    throw NumericalBreakdownError("GMRES encountered a singular triangular solve");
                coordinates[i] = value / hessenberg[i][i];
            }
            for (size_t i = 0; i < used; ++i)
                for (size_t k = 0; k < rows; ++k)
                    solution[k] += coordinates[i] * basis[i][k];

            outer += used;
        }

        throw ConvergenceError("GMRES did not converge within max_iterations");
    }

    [[nodiscard]] ILU0Factorization factor_ilu0() const
        requires std::floating_point<T> {
        if (rows != cols)
            throw DimensionMismatchError("ILU0 requires a square matrix.");

        ILU0Factorization factorization{
            .size = rows,
            .row_offsets = row_offsets_,
            .column_indices = column_indices_,
            .diagonal_positions = std::vector<std::size_t>(rows),
            .factors = values_
        };
        T scale{};
        for (const auto value : values_) {
            if (!std::isfinite(value))
                throw NonFiniteError("ILU0 requires finite matrix values.");
            scale = std::max(scale, std::abs(value));
        }

        const auto pivot_tolerance = std::numeric_limits<T>::epsilon()
            * scale * static_cast<T>(std::max(std::size_t{1}, rows)) * T{8};
        for (std::size_t i = 0; i < rows; ++i) {
            const auto first = factorization.column_indices.begin()
                + static_cast<std::ptrdiff_t>(row_offsets_[i]);
            const auto last = factorization.column_indices.begin()
                + static_cast<std::ptrdiff_t>(row_offsets_[i + 1]);
            const auto diagonal = std::lower_bound(first, last, i);
            if (diagonal == last || *diagonal != i)
                throw RankDeficientError("ILU0 requires a stored diagonal entry.");
            factorization.diagonal_positions[i] =
                static_cast<std::size_t>(diagonal - factorization.column_indices.begin());

            for (auto position = row_offsets_[i];
                 position < factorization.diagonal_positions[i]; ++position) {
                const auto pivot_row = factorization.column_indices[position];
                const auto pivot_position =
                    factorization.diagonal_positions[pivot_row];
                const auto pivot = factorization.factors[pivot_position];
                if (!std::isfinite(pivot) || std::abs(pivot) <= pivot_tolerance)
                    throw RankDeficientError("ILU0 encountered a zero or unstable pivot.");

                factorization.factors[position] /= pivot;
                const auto multiplier = factorization.factors[position];
                for (auto upper = pivot_position + 1;
                     upper < row_offsets_[pivot_row + 1]; ++upper) {
                    const auto column = factorization.column_indices[upper];
                    const auto target = std::lower_bound(
                        factorization.column_indices.begin()
                            + static_cast<std::ptrdiff_t>(position + 1),
                        last, column);
                    if (target != last && *target == column) {
                        const auto target_index = static_cast<std::size_t>(
                            target - factorization.column_indices.begin());
                        factorization.factors[target_index] -=
                            multiplier * factorization.factors[upper];
                    }
                }
            }
            const auto diagonal_value =
                factorization.factors[factorization.diagonal_positions[i]];
            if (!std::isfinite(diagonal_value)
                || std::abs(diagonal_value) <= pivot_tolerance)
                throw RankDeficientError("ILU0 encountered a zero or unstable pivot.");
        }
        return factorization;
    }

    [[nodiscard]] std::vector<T> solve_ilu0(
        std::span<const T> right_hand_side
    ) const requires std::floating_point<T> {
        return factor_ilu0().solve(right_hand_side);
    }

    [[nodiscard]] IC0Factorization factor_ic0() const
        requires std::floating_point<T> {
        if (rows != cols)
            throw DimensionMismatchError("IC0 requires a square matrix.");
        T scale{};
        for (const auto value : values_) {
            if (!std::isfinite(value))
                throw NonFiniteError("IC0 requires finite matrix values.");
            scale = std::max(scale, std::abs(value));
        }
        const T symmetry_tolerance = std::numeric_limits<T>::epsilon()
                                   * scale * static_cast<T>(std::max(std::size_t{1}, rows)) * T{8};
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto j = column_indices_[index];
                if (std::abs(values_[index] - (*this)(j, i)) > symmetry_tolerance)
                    throw HappaError("IC0 requires a symmetric matrix.");
            }
        }

        IC0Factorization factorization;
        factorization.size = rows;
        factorization.row_offsets.assign(rows + 1, 0);
        factorization.diagonal_positions.resize(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                if (column_indices_[index] <= i)
                    ++factorization.row_offsets[i + 1];
            }
        }
        std::partial_sum(factorization.row_offsets.begin(),
                         factorization.row_offsets.end(),
                         factorization.row_offsets.begin());
        factorization.column_indices.reserve(factorization.row_offsets.back());
        factorization.factors.reserve(factorization.row_offsets.back());
        for (std::size_t i = 0; i < rows; ++i) {
            bool found_diagonal = false;
            for (std::size_t index = row_offsets_[i];
                 index < row_offsets_[i + 1]; ++index) {
                const auto column = column_indices_[index];
                if (column > i)
                    break;
                if (column == i) {
                    factorization.diagonal_positions[i] =
                        factorization.column_indices.size();
                    found_diagonal = true;
                }
                factorization.column_indices.push_back(column);
                factorization.factors.push_back(values_[index]);
            }
            if (!found_diagonal)
                throw NotPositiveDefiniteError("IC0 requires a stored diagonal entry.");
        }

        for (std::size_t i = 0; i < rows; ++i) {
            for (auto position = factorization.row_offsets[i];
                 position < factorization.diagonal_positions[i]; ++position) {
                const auto j = factorization.column_indices[position];
                auto left = factorization.row_offsets[i];
                auto right = factorization.row_offsets[j];
                auto value = factorization.factors[position];
                while (left < position && right < factorization.diagonal_positions[j]) {
                    const auto left_column = factorization.column_indices[left];
                    const auto right_column = factorization.column_indices[right];
                    if (left_column >= j || right_column >= j)
                        break;
                    if (left_column == right_column) {
                        value -= factorization.factors[left]
                               * factorization.factors[right];
                        ++left;
                        ++right;
                    } else if (left_column < right_column) {
                        ++left;
                    } else {
                        ++right;
                    }
                }
                const auto pivot =
                    factorization.factors[factorization.diagonal_positions[j]];
                if (!std::isfinite(pivot) || pivot <= T{0})
                    throw NotPositiveDefiniteError("IC0 encountered a non-positive pivot.");
                factorization.factors[position] = value / pivot;
            }
            auto diagonal_value = factorization.factors[
                factorization.diagonal_positions[i]];
            for (auto index = factorization.row_offsets[i];
                 index < factorization.diagonal_positions[i]; ++index)
                diagonal_value -= factorization.factors[index]
                                * factorization.factors[index];
            if (!std::isfinite(diagonal_value) || diagonal_value <= T{0})
                throw NotPositiveDefiniteError("IC0 encountered a non-positive pivot.");
            factorization.factors[factorization.diagonal_positions[i]] =
                std::sqrt(diagonal_value);
        }

        factorization.transpose_offsets.assign(rows + 1, 0);
        for (std::size_t index = 0; index < factorization.column_indices.size(); ++index)
            ++factorization.transpose_offsets[factorization.column_indices[index] + 1];
        std::partial_sum(factorization.transpose_offsets.begin(),
                         factorization.transpose_offsets.end(),
                         factorization.transpose_offsets.begin());
        auto next = factorization.transpose_offsets;
        factorization.transpose_rows.resize(factorization.factors.size());
        factorization.transpose_values.resize(factorization.factors.size());
        for (std::size_t i = 0; i < rows; ++i) {
            for (auto index = factorization.row_offsets[i];
                 index < factorization.row_offsets[i + 1]; ++index) {
                const auto column = factorization.column_indices[index];
                const auto destination = next[column]++;
                factorization.transpose_rows[destination] = i;
                factorization.transpose_values[destination] =
                    factorization.factors[index];
            }
        }
        return factorization;
    }

    [[nodiscard]] std::vector<T> solve_ic0(
        std::span<const T> right_hand_side
    ) const requires std::floating_point<T> {
        return factor_ic0().solve(right_hand_side);
    }

    [[nodiscard]] std::vector<std::size_t> reverse_cuthill_mckee() const {
        std::vector<std::size_t> degree(rows);
        std::vector<std::size_t> permutation;
        permutation.reserve(rows);
        std::vector<bool> visited(rows, false);

        for (std::size_t i = 0; i < rows; ++i)
            degree[i] = row_offsets_[i + 1] - row_offsets_[i];

        for (std::size_t seed = 0; seed < rows; ++seed) {
            if (visited[seed]) continue;
            std::vector<std::size_t> component;
            std::vector<std::size_t> queue{seed};
            visited[seed] = true;
            for (std::size_t front = 0; front < queue.size(); ++front) {
                const auto row = queue[front];
                component.push_back(row);
                std::vector<std::size_t> neighbors;
                for (std::size_t index = row_offsets_[row]; index < row_offsets_[row + 1]; ++index) {
                    const auto column = column_indices_[index];
                    if (column != row && !visited[column]) neighbors.push_back(column);
                }
                std::ranges::sort(neighbors, [&](std::size_t lhs, std::size_t rhs) {
                    return degree[lhs] < degree[rhs];
                });
                for (const auto neighbor : neighbors) {
                    if (!visited[neighbor]) {
                        visited[neighbor] = true;
                        queue.push_back(neighbor);
                    }
                }
            }
            for (auto iterator = component.rbegin(); iterator != component.rend(); ++iterator)
                permutation.push_back(*iterator);
        }
        return permutation;
    }

    [[nodiscard]] SparseMatrix permute(std::span<const std::size_t> permutation) const {
        if (permutation.size() != rows)
            throw std::invalid_argument("Permutation size does not match sparse matrix");
        for (std::size_t i = 0; i < rows; ++i) {
            if (permutation[i] >= rows)
                throw std::invalid_argument("Permutation index out of range");
        }
        std::vector<bool> unique(rows, false);
        for (const auto index : permutation) {
            if (unique[index])
                throw std::invalid_argument("Permutation contains duplicate indices");
            unique[index] = true;
        }

        std::vector<Triplet> entries;
        entries.reserve(nnz());
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index)
                entries.push_back({permutation[i], permutation[column_indices_[index]], values_[index]});
        }
        return SparseMatrix(rows, cols, std::move(entries));
    }

    std::size_t rows{};
    std::size_t cols{};

private:
    [[nodiscard]] static T dot(std::span<const T> lhs, std::span<const T> rhs) {
        T result{};
        for (std::size_t i = 0; i < lhs.size(); ++i)
            result += lhs[i] * rhs[i];
        return result;
    }

    [[nodiscard]] static T dot(const std::vector<T>& lhs, const std::vector<T>& rhs) {
        T result{};
        for (std::size_t i = 0; i < lhs.size(); ++i)
            result += lhs[i] * rhs[i];
        return result;
    }

    [[nodiscard]] static T norm2(std::span<const T> vector) {
        T result{};
        for (const auto value : vector)
            result = std::hypot(result, value);
        return result;
    }

    [[nodiscard]] static T norm2(const std::vector<T>& vector) {
        T result{};
        for (const auto value : vector)
            result = std::hypot(result, value);
        return result;
    }

    void validate_vector(std::span<const T> vector) const {
        for (const auto value : vector) {
            if (!std::isfinite(value))
                throw std::invalid_argument("Sparse solver right-hand side must contain finite values");
        }
    }

    SparseMatrix(
        std::size_t row_count,
        std::size_t column_count,
        std::vector<std::size_t> row_offsets,
        std::vector<std::size_t> column_indices,
        std::vector<T> values
    )
        : rows(row_count),
          cols(column_count),
          row_offsets_(std::move(row_offsets)),
          column_indices_(std::move(column_indices)),
          values_(std::move(values)) {}

    [[nodiscard]] SparseMatrix combine(const SparseMatrix& other, bool subtract) const {
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Sparse matrix dimensions differ");

        std::vector<Triplet> entries;
        entries.reserve(nnz() + other.nnz());
        for (std::size_t row = 0; row < rows; ++row) {
            auto left = row_offsets_[row];
            auto right = other.row_offsets_[row];
            while (left < row_offsets_[row + 1] || right < other.row_offsets_[row + 1]) {
                if (right == other.row_offsets_[row + 1] ||
                    (left < row_offsets_[row + 1] &&
                     column_indices_[left] < other.column_indices_[right])) {
                    entries.push_back({row, column_indices_[left], values_[left]});
                    ++left;
                } else if (left == row_offsets_[row + 1] ||
                           other.column_indices_[right] < column_indices_[left]) {
                    entries.push_back({
                        row,
                        other.column_indices_[right],
                        subtract ? T{0} - other.values_[right] : other.values_[right]
                    });
                    ++right;
                } else {
                    const T value = subtract
                                  ? values_[left] - other.values_[right]
                                  : values_[left] + other.values_[right];
                    if (value != T{0})
                        entries.push_back({row, column_indices_[left], value});
                    ++left;
                    ++right;
                }
            }
        }
        return SparseMatrix(rows, cols, std::move(entries));
    }

    std::vector<std::size_t> row_offsets_;
    std::vector<std::size_t> column_indices_;
    std::vector<T> values_;
};

template<MatrixElement T>
[[nodiscard]] Matrix<T> operator*(const SparseMatrix<T>& lhs, const Matrix<T>& rhs) {
    return lhs.multiply(rhs);
}

template<MatrixElement T>
[[nodiscard]] SparseMatrix<T> operator*(const SparseMatrix<T>& lhs, const SparseMatrix<T>& rhs) {
    return lhs.multiply(rhs);
}

}
