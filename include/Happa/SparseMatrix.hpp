#pragma once

#include "Happa/Matrix.hpp"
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

namespace happa {

template<MatrixElement T>
class SparseMatrix {
public:
    struct Triplet {
        std::size_t row;
        std::size_t column;
        T value;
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
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t index = row_offsets_[i]; index < row_offsets_[i + 1]; ++index) {
                const auto k = column_indices_[index];
                const auto value = values_[index];
                for (std::size_t j = 0; j < matrix.cols; ++j)
                    result(i, j) += value * matrix(k, j);
            }
        }
        return result;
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

        throw std::runtime_error("Conjugate gradient did not converge within max_iterations");
    }

    std::size_t rows{};
    std::size_t cols{};

private:
    std::vector<std::size_t> row_offsets_;
    std::vector<std::size_t> column_indices_;
    std::vector<T> values_;
};

template<MatrixElement T>
[[nodiscard]] Matrix<T> operator*(const SparseMatrix<T>& lhs, const Matrix<T>& rhs) {
    return lhs.multiply(rhs);
}

}
