//
// Created by nirakira on 1/16/26.
//
#pragma once
#ifndef HAPPA_MODULE_INTERFACE
#include <vector>
#include <ranges>
#include <format>
#include <algorithm>
#include <stdexcept>
#include <bit>
#include <cmath>
#include <concepts>
#include <limits>
#include <utility>
#include <tuple>
#include <numeric>
#include <thread>
#include <initializer_list>
#include "Happa/Error.hpp"
#endif

namespace happa {
    template<typename T>
    concept MatrixElement =
            std::semiregular<T> && std::formattable<T, char> && requires(T a, T b)
            {
                { a + b } -> std::convertible_to<T>;
                { a - b } -> std::convertible_to<T>;
                { a * b } -> std::convertible_to<T>;
                { a / b } -> std::convertible_to<T>;
                { a += b } -> std::same_as<T &>;
                { a -= b } -> std::same_as<T &>;
                { a *= b } -> std::same_as<T &>;
                { a *= b } -> std::same_as<T &>;
                { T{0} };
                { T{1} };
                { std::abs(a) };
            };

    template<MatrixElement T>
    struct Matrix {
        using value_type = T;
        size_t rows{};
        size_t cols{};
        std::vector<T> data;

        constexpr Matrix(size_t row_, size_t col_) : rows(row_), cols(col_) {
            data.resize(rows * cols, T{0});
        }

        constexpr Matrix(std::initializer_list<std::initializer_list<T> > list) {
            rows = list.size();
            if (rows == 0) {
                cols = 0;
                return;
            }
            cols = list.begin()->size();
            if (cols == 0) {
                for (const auto &row_list : list)
                    if (row_list.size() != 0)
                        throw std::invalid_argument("Matrix rows must have equal length");
                return;
            }
            for (const auto &row_list : list) {
                if (row_list.size() != cols)
                    throw std::invalid_argument("Matrix rows must have equal length");
            }
            data.reserve(rows * cols);
            for (const auto &row_list: list) {
                data.insert(data.end(), row_list.begin(), row_list.end());
            }
        }

        template<class Self>
        [[nodiscard]] constexpr auto &operator()(this Self &&self, size_t row_, size_t col_) {
            return self.data[row_ * self.cols + col_];
        }

        static constexpr Matrix identity(size_t n) {
            Matrix res(n, n);
            std::ranges::fill(res.data | std::views::stride(n + 1), T{1});
            return res;
        }

        [[nodiscard]] constexpr Matrix<T> transpose() const noexcept {
            Matrix<T> result(cols, rows);
            auto indices = std::views::cartesian_product(
                std::views::iota(0u, rows),
                std::views::iota(0u, cols)
            );
            for (auto [i, j]: indices) {
                result(j, i) = (*this)(i, j);
            }
            return result;
        }

        constexpr Matrix &operator*=(const T &scalar) {
            for (auto &x: data) x *= scalar;
            return *this;
        }

        constexpr Matrix &operator/=(const T &scalar) {
            for (auto &x: data) x /= scalar;
            return *this;
        }


        [[nodiscard]] constexpr Matrix operator^(size_t exp) const {
            if (rows != cols) throw std::invalid_argument("Matrix must be square for exponentiation");
            Matrix res = Matrix::identity(rows);
            Matrix base = *this;
            while (exp > 0) {
                if (exp % 2 == 1) res = res * base;
                base = base * base;
                exp /= 2;
            }
            return res;
        }

        [[nodiscard]] constexpr Matrix &operator+=(const Matrix &other) noexcept {
            std::ranges::transform(data, other.data, data.begin(), std::plus<T>());
            return *this;
        }

        [[nodiscard]] constexpr Matrix &operator-=(const Matrix &other) noexcept {
            std::ranges::transform(data, other.data, data.begin(), std::minus<T>());
            return *this;
        }

        [[nodiscard]] constexpr Matrix &operator*=(const Matrix &other) noexcept {
            std::ranges::transform(data, other.data, data.begin(), std::multiplies<T>());
            return *this;
        }

        [[nodiscard]] constexpr Matrix &operator/=(const Matrix &other) noexcept {
            std::ranges::transform(data, other.data, data.begin(), std::divides<T>());
            return *this;
        }

        [[nodiscard]] constexpr T trace() const {
            auto diagonal = data | std::views::stride(cols + 1);
            return std::ranges::fold_left(diagonal, T{0}, std::plus<T>());
        }

        [[nodiscard]] constexpr T norm_1() const {
            T result{};
            for (size_t j = 0; j < cols; ++j) {
                T column_sum{};
                for (size_t i = 0; i < rows; ++i)
                    column_sum += std::abs((*this)(i, j));
                result = std::max(result, column_sum);
            }
            return result;
        }

        [[nodiscard]] constexpr T norm_infinity() const {
            T result{};
            for (size_t i = 0; i < rows; ++i) {
                T row_sum{};
                for (size_t j = 0; j < cols; ++j)
                    row_sum += std::abs((*this)(i, j));
                result = std::max(result, row_sum);
            }
            return result;
        }

        [[nodiscard]] constexpr T norm_frobenius() const
            requires std::floating_point<T>
        {
            T result{};
            for (const auto value : data)
                result = std::hypot(result, value);
            return result;
        }

        [[nodiscard]] constexpr bool is_symmetric(
            T tolerance = T{0}
        ) const requires std::floating_point<T> {
            if (rows != cols) return false;
            if (tolerance < T{0})
                throw std::invalid_argument("Tolerance must be non-negative");
            T scale{};
            for (const auto value : data) {
                if (!std::isfinite(value)) return false;
                scale = std::max(scale, std::abs(value));
            }
            if (tolerance == T{0}) {
                tolerance = std::numeric_limits<T>::epsilon()
                          * scale * static_cast<T>(rows) * T{8};
            }
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = i + 1; j < cols; ++j)
                    if (std::abs((*this)(i, j) - (*this)(j, i)) > tolerance)
                        return false;
            return true;
        }

        [[nodiscard]] constexpr bool is_positive_definite() const
            requires std::floating_point<T>
        {
            if (rows != cols) return false;
            T scale{};
            for (const auto value : data) {
                if (!std::isfinite(value)) return false;
                scale = std::max(scale, std::abs(value));
            }
            if (scale == T{0}) return false;

            const T tolerance = std::numeric_limits<T>::epsilon()
                              * scale * static_cast<T>(std::max(size_t{1}, rows)) * T{16};
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = i + 1; j < cols; ++j) {
                    if (std::abs((*this)(i, j) - (*this)(j, i)) > tolerance)
                        return false;
                }
            }

            Matrix lower(rows, cols);
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    T value = (*this)(i, j);
                    for (size_t k = 0; k < j; ++k)
                        value -= lower(i, k) * lower(j, k);
                    if (i == j) {
                        if (value <= tolerance) return false;
                        lower(i, j) = std::sqrt(value);
                    } else {
                        lower(i, j) = value / lower(j, j);
                    }
                }
            }
            return true;
        }

        [[nodiscard]] constexpr size_t rank(
            T relative_threshold = T{0}
        ) const requires std::floating_point<T> {
            if (rows == 0 || cols == 0) return 0;
            if (relative_threshold < T{0})
                throw std::invalid_argument("Relative threshold must be non-negative");

            const auto decomposition = svd();
            const auto& singular_values = std::get<1>(decomposition);
            if (singular_values.empty()) return 0;
            if (relative_threshold == T{0}) {
                relative_threshold = std::numeric_limits<T>::epsilon()
                                   * static_cast<T>(std::max(rows, cols)) * T{8};
            }
            const T largest = singular_values.front();
            size_t result{};
            for (const auto value : singular_values)
                if (value > relative_threshold * largest) ++result;
            return result;
        }

        [[nodiscard]] constexpr size_t nullity(
            T relative_threshold = T{0}
        ) const requires std::floating_point<T> {
            return cols - rank(relative_threshold);
        }

        [[nodiscard]] constexpr bool is_full_rank(
            T relative_threshold = T{0}
        ) const requires std::floating_point<T> {
            return rank(relative_threshold) == std::min(rows, cols);
        }

        [[nodiscard]] constexpr Matrix residual(
            const Matrix &solution,
            const Matrix &right_hand_side
        ) const requires std::floating_point<T> {
            if (solution.rows != cols)
                throw std::invalid_argument("Solution dimension mismatch");
            if (right_hand_side.rows != rows)
                throw std::invalid_argument("Right-hand side row mismatch");
            if (solution.cols != right_hand_side.cols)
                throw std::invalid_argument("Solution and right-hand side column mismatch");
            return (*this) * solution - right_hand_side;
        }

        [[nodiscard]] constexpr T relative_residual(
            const Matrix &solution,
            const Matrix &right_hand_side
        ) const requires std::floating_point<T> {
            if (solution.rows != cols)
                throw std::invalid_argument("Solution dimension mismatch");
            if (right_hand_side.rows != rows)
                throw std::invalid_argument("Right-hand side row mismatch");
            if (solution.cols != right_hand_side.cols)
                throw std::invalid_argument("Solution and right-hand side column mismatch");

            const Matrix residual_matrix = residual(solution, right_hand_side);
            const T denominator =
                norm_frobenius() * solution.norm_frobenius()
                + right_hand_side.norm_frobenius();
            if (denominator == T{0}) return residual_matrix.norm_frobenius();
            return residual_matrix.norm_frobenius() / denominator;
        }

        [[nodiscard]] static constexpr T relative_error(
            const Matrix &approximate,
            const Matrix &exact
        ) requires std::floating_point<T> {
            if (approximate.rows != exact.rows || approximate.cols != exact.cols)
                throw std::invalid_argument("Matrix dimensions differ");

            const T exact_norm = exact.norm_frobenius();
            const Matrix difference = approximate - exact;
            const T difference_norm = difference.norm_frobenius();
            if (exact_norm == T{0}) return difference_norm;
            return difference_norm / exact_norm;
        }

        [[nodiscard]] constexpr Matrix inverse() const {
            return this->solve(Matrix::identity(rows));
        }


        //do not use this
        // it's only for verification and speed benchmarking against other mat-mul algos
        [[nodiscard]] constexpr Matrix multiply_standard(const Matrix &other) const {
            if (cols != other.rows) throw std::invalid_argument("Dimension mismatch");
            Matrix result(rows, other.cols);
            for (size_t i: std::views::iota(0u, rows)) {
                for (size_t k: std::views::iota(0u, cols)) {
                    T temp = (*this)(i, k);
                    if (temp == T{0}) continue;
                    for (size_t j: std::views::iota(0u, other.cols)) {
                        result(i, j) += temp * other(k, j);
                    }
                }
            }
            return result;
        }

        [[nodiscard]] constexpr Matrix tiled_multiply(const Matrix &other) const {
            if (cols != other.rows) throw std::invalid_argument("Dimension mismatch");

            Matrix<T> result(rows, other.cols);
            const size_t n = rows;
            const size_t m = cols;
            const size_t p = other.cols;

            constexpr size_t L1_BLOCK = 32;
            constexpr size_t L2_BLOCK = 128;

            for (size_t ii = 0; ii < n; ii += L2_BLOCK) {
                for (size_t kk = 0; kk < m; kk += L2_BLOCK) {
                    for (size_t jj = 0; jj < p; jj += L2_BLOCK) {
                        size_t i_max = std::min(ii + L2_BLOCK, n);
                        size_t k_max = std::min(kk + L2_BLOCK, m);
                        size_t j_max = std::min(jj + L2_BLOCK, p);

                        for (size_t i1 = ii; i1 < i_max; i1 += L1_BLOCK) {
                            for (size_t k1 = kk; k1 < k_max; k1 += L1_BLOCK) {
                                for (size_t j1 = jj; j1 < j_max; j1 += L1_BLOCK) {
                                    size_t i1_max = std::min(i1 + L1_BLOCK, i_max);
                                    size_t k1_max = std::min(k1 + L1_BLOCK, k_max);
                                    size_t j1_max = std::min(j1 + L1_BLOCK, j_max);

                                    for (size_t i = i1; i < i1_max; ++i) {
                                        for (size_t k = k1; k < k1_max; ++k) {
                                            T a_ik = (*this)(i, k);
                                            if (a_ik == T{0}) continue;

                                            for (size_t j = j1; j < j1_max; ++j) {
                                                result(i, j) += a_ik * other(k, j);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return result;
        }

        [[nodiscard]] Matrix multiply_parallel(
            const Matrix& other,
            size_t worker_count = 0
        ) const requires std::floating_point<T> {
            if (cols != other.rows)
                throw std::invalid_argument("Dimension mismatch");
            if (rows == 0 || other.cols == 0 || cols == 0)
                return Matrix(rows, other.cols);

            if (worker_count == 0)
                worker_count = std::max<size_t>(1, std::thread::hardware_concurrency());
            worker_count = std::min(worker_count, rows);

            Matrix result(rows, other.cols);
            std::vector<std::jthread> workers;
            workers.reserve(worker_count);
            const size_t row_chunk = rows / worker_count + (rows % worker_count != 0);

            for (size_t worker = 0; worker < worker_count; ++worker) {
                const size_t row_start = worker * row_chunk;
                const size_t row_end = row_start + std::min(row_chunk, rows - row_start);
                workers.emplace_back([&, row_start, row_end] {
                    for (size_t i = row_start; i < row_end; ++i) {
                        for (size_t k = 0; k < cols; ++k) {
                            const T value = (*this)(i, k);
                            if (value == T{0}) continue;
                            for (size_t j = 0; j < other.cols; ++j)
                                result(i, j) += value * other(k, j);
                        }
                    }
                });
            }

            for (auto& worker : workers)
                worker.join();
            return result;
        }

        [[nodiscard]] constexpr Matrix operator*(const Matrix &other) const {
            if (cols != other.rows) throw std::invalid_argument("Dimension mismatch");
            if constexpr (std::floating_point<T>) {
                for (const auto value : data)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Left matrix must contain finite values");
                for (const auto value : other.data)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Right matrix must contain finite values");
            }
            if (rows == 0 || cols == 0 || other.cols == 0)
                return Matrix(rows, other.cols);

            size_t max_dim = std::max({rows, cols, other.cols});

            if (max_dim >= 512 && rows == cols && cols == other.cols) {
                size_t padded_size = std::bit_ceil(max_dim);
                double waste_ratio = static_cast<double>((padded_size * padded_size) / (max_dim * max_dim));

                if (waste_ratio < 1.25) [[unlikely]] {
                    return strassen(other);
                }
            }

            return tiled_multiply(other);
        }

    private:
        struct SubView {
            const Matrix &ref;
            size_t r_start, c_start, size;

            const T &operator()(size_t i, size_t j) const {
                return ref.data[(r_start + i) * ref.cols + (c_start + j)];
            }
        };

        static Matrix strassen_rec(SubView A, SubView B) {
            const size_t n = A.size;

            if (n <= 128) {
                Matrix tempA(n, n), tempB(n, n);
                for (size_t i = 0; i < n; ++i)
                    for (size_t j = 0; j < n; ++j) {
                        tempA(i, j) = A(i, j);
                        tempB(i, j) = B(i, j);
                    }
                return tempA.tiled_multiply(tempB);
            }

            const size_t mid = n / 2;

            auto a11 = SubView{A.ref, A.r_start, A.c_start, mid};
            auto a12 = SubView{A.ref, A.r_start, A.c_start + mid, mid};
            auto a21 = SubView{A.ref, A.r_start + mid, A.c_start, mid};
            auto a22 = SubView{A.ref, A.r_start + mid, A.c_start + mid, mid};

            auto b11 = SubView{B.ref, B.r_start, B.c_start, mid};
            auto b12 = SubView{B.ref, B.r_start, B.c_start + mid, mid};
            auto b21 = SubView{B.ref, B.r_start + mid, B.c_start, mid};
            auto b22 = SubView{B.ref, B.r_start + mid, B.c_start + mid, mid};

            auto add_v = [&](SubView v1, SubView v2) {
                Matrix res(mid, mid);
                for (size_t i = 0; i < mid; ++i)
                    for (size_t j = 0; j < mid; ++j) res(i, j) = v1(i, j) + v2(i, j);
                return res;
            };
            auto sub_v = [&](SubView v1, SubView v2) {
                Matrix res(mid, mid);
                for (size_t i = 0; i < mid; ++i)
                    for (size_t j = 0; j < mid; ++j) res(i, j) = v1(i, j) - v2(i, j);
                return res;
            };

            Matrix t1 = add_v(a11, a22);
            Matrix t2 = add_v(b11, b22);
            auto m1 = strassen_rec(SubView{t1, 0, 0, mid}, SubView{t2, 0, 0, mid});

            Matrix t3 = add_v(a21, a22);
            auto m2 = strassen_rec(SubView{t3, 0, 0, mid}, b11);

            Matrix t4 = sub_v(b12, b22);
            auto m3 = strassen_rec(a11, SubView{t4, 0, 0, mid});

            Matrix t5 = sub_v(b21, b11);
            auto m4 = strassen_rec(a22, SubView{t5, 0, 0, mid});

            Matrix t6 = add_v(a11, a12);
            auto m5 = strassen_rec(SubView{t6, 0, 0, mid}, b22);

            Matrix t7 = sub_v(a21, a11);
            Matrix t8 = add_v(b11, b12);
            auto m6 = strassen_rec(SubView{t7, 0, 0, mid}, SubView{t8, 0, 0, mid});

            Matrix t9 = sub_v(a12, a22);
            Matrix t10 = add_v(b21, b22);
            auto m7 = strassen_rec(SubView{t9, 0, 0, mid}, SubView{t10, 0, 0, mid});

            Matrix C(n, n);
            for (size_t i = 0; i < mid; ++i) {
                for (size_t j = 0; j < mid; ++j) {
                    C(i, j) = m1(i, j) + m4(i, j) - m5(i, j) + m7(i, j);
                    C(i, j + mid) = m3(i, j) + m5(i, j);
                    C(i + mid, j) = m2(i, j) + m4(i, j);
                    C(i + mid, j + mid) = m1(i, j) - m2(i, j) + m3(i, j) + m6(i, j);
                }
            }
            return C;
        }

    public:
        [[nodiscard]] constexpr Matrix strassen(const Matrix &other) const {
            if (cols != other.rows) throw std::invalid_argument("Dimension mismatch");

            size_t p = std::bit_ceil(std::max({rows, cols, other.cols}));

            Matrix A_pad(p, p), B_pad(p, p);
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < cols; ++j) A_pad(i, j) = (*this)(i, j);
            for (size_t i = 0; i < other.rows; ++i)
                for (size_t j = 0; j < other.cols; ++j) B_pad(i, j) = other(i, j);

            Matrix C_pad = strassen_rec(SubView{A_pad, 0, 0, p}, SubView{B_pad, 0, 0, p});

            Matrix result(rows, other.cols);
            for (size_t i = 0; i < rows; ++i)
                for (size_t j = 0; j < other.cols; ++j) result(i, j) = C_pad(i, j);

            return result;
        }

        [[nodiscard]] std::pair<Matrix, Matrix> qr() const
            requires std::floating_point<T>
        {
            return qr_impl(1);
        }

        [[nodiscard]] std::pair<Matrix, Matrix> qr_parallel(
            size_t worker_count = 0
        ) const requires std::floating_point<T> {
            if (rows < 128)
                return qr_impl(1);
            if (worker_count == 0)
                worker_count = std::max<size_t>(1, std::thread::hardware_concurrency());
            return qr_impl(worker_count);
        }

        [[nodiscard]] std::pair<Matrix, Matrix> qr_impl(
            size_t worker_count
        ) const requires std::floating_point<T>
        {
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw NonFiniteError("QR decomposition requires finite values");
            }

            Matrix orthogonal = Matrix::identity(rows);
            Matrix upper = *this;
            const size_t steps = std::min(rows, cols);

            for (size_t k = 0; k < steps; ++k) {
                T norm{};
                for (size_t i = k; i < rows; ++i)
                    norm = std::hypot(norm, upper(i, k));
                if (norm == T{0}) continue;

                const T diagonal = upper(k, k);
                std::vector<T> reflector(rows - k);
                for (size_t i = k; i < rows; ++i)
                    reflector[i - k] = upper(i, k) / norm;
                reflector[0] += std::copysign(T{1}, diagonal);

                T squared_norm{};
                for (const auto value : reflector)
                    squared_norm += value * value;
                if (squared_norm == T{0}) continue;

                const T factor = T{2} / squared_norm;
                worker_count = std::min(worker_count, std::max<size_t>(1, cols - k));
                std::vector<std::jthread> upper_workers;
                upper_workers.reserve(worker_count);
                const size_t column_count = cols - k;
                const size_t column_chunk =
                    column_count / worker_count + (column_count % worker_count != 0);
                for (size_t worker = 0; worker < worker_count; ++worker) {
                    const size_t first = k + worker * column_chunk;
                    const size_t end =
                        first + std::min(column_chunk, (cols > first ? cols - first : 0));
                    upper_workers.emplace_back([&, first, end] {
                        for (size_t j = first; j < end; ++j) {
                            T projection{};
                            for (size_t i = k; i < rows; ++i)
                                projection += reflector[i - k] * upper(i, j);
                            projection *= factor;
                            for (size_t i = k; i < rows; ++i)
                                upper(i, j) -= projection * reflector[i - k];
                        }
                    });
                }
                for (auto& worker : upper_workers)
                    worker.join();

                worker_count = std::min(worker_count, std::max<size_t>(1, rows));
                std::vector<std::jthread> orthogonal_workers;
                orthogonal_workers.reserve(worker_count);
                const size_t row_chunk =
                    rows / worker_count + (rows % worker_count != 0);
                for (size_t worker = 0; worker < worker_count; ++worker) {
                    const size_t first = worker * row_chunk;
                    const size_t end =
                        first + std::min(row_chunk, (rows > first ? rows - first : 0));
                    orthogonal_workers.emplace_back([&, first, end] {
                        for (size_t i = first; i < end; ++i) {
                            T projection{};
                            for (size_t j = k; j < rows; ++j)
                                projection += orthogonal(i, j) * reflector[j - k];
                            projection *= factor;
                            for (size_t j = k; j < rows; ++j)
                                orthogonal(i, j) -= projection * reflector[j - k];
                        }
                    });
                }
                for (auto& worker : orthogonal_workers)
                    worker.join();

                upper(k, k) = -std::copysign(norm, diagonal);
                for (size_t i = k + 1; i < rows; ++i)
                    upper(i, k) = T{0};
            }

            return {std::move(orthogonal), std::move(upper)};
        }

        [[nodiscard]] constexpr Matrix cholesky() const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw DimensionMismatchError("Cholesky decomposition requires a square matrix");

            T scale{};
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw NonFiniteError("Cholesky decomposition requires finite values");
                scale = std::max(scale, std::abs(value));
            }

            const T tolerance = std::numeric_limits<T>::epsilon()
                             * scale * static_cast<T>(std::max(size_t{1}, rows)) * T{16};
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = i + 1; j < cols; ++j) {
                    if (std::abs((*this)(i, j) - (*this)(j, i)) > tolerance)
                        throw HappaError("Cholesky decomposition requires a symmetric matrix");
                }
            }

            Matrix lower(rows, cols);
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    T value = (*this)(i, j);
                    for (size_t k = 0; k < j; ++k)
                        value -= lower(i, k) * lower(j, k);

                    if (i == j) {
                        if (value <= tolerance)
                            throw NotPositiveDefiniteError("Matrix is not positive definite");
                        lower(i, j) = std::sqrt(value);
                    } else {
                        lower(i, j) = value / lower(j, j);
                    }
                }
            }

            return lower;
        }

        [[nodiscard]] constexpr std::pair<std::vector<T>, Matrix> symmetric_eigen() const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw DimensionMismatchError("Eigen decomposition requires a square matrix");

            T scale{};
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw NonFiniteError("Eigen decomposition requires finite values");
                scale = std::max(scale, std::abs(value));
            }

            const T tolerance = std::numeric_limits<T>::epsilon()
                             * scale * static_cast<T>(std::max(size_t{1}, rows)) * T{8};
            Matrix diagonalized(rows, cols);
            if (scale > T{0}) {
                for (size_t i = 0; i < data.size(); ++i)
                    diagonalized.data[i] = data[i] / scale;
            }
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = i + 1; j < cols; ++j) {
                    if (std::abs((*this)(i, j) - (*this)(j, i)) > tolerance)
                        throw HappaError("Eigen decomposition requires a symmetric matrix");
                }
            }

            Matrix eigenvectors = Matrix::identity(rows);
            const T normalized_tolerance = std::numeric_limits<T>::epsilon()
                                         * static_cast<T>(std::max(size_t{1}, rows)) * T{8};
            const size_t max_sweeps = std::max(size_t{30}, rows * size_t{5});
            bool converged = rows < 2;
            for (size_t sweep = 0; sweep < max_sweeps && !converged; ++sweep) {
                converged = true;
                for (size_t p = 0; p < rows; ++p) {
                    for (size_t q = p + 1; q < rows; ++q) {
                        const T off_diagonal = diagonalized(p, q);
                        if (std::abs(off_diagonal) <= normalized_tolerance) continue;
                        converged = false;

                        const T tau = (diagonalized(q, q) - diagonalized(p, p))
                                    / (T{2} * off_diagonal);
                        const T tangent = std::copysign(T{1}, tau)
                                        / (std::abs(tau) + std::hypot(T{1}, tau));
                        const T cosine = T{1} / std::hypot(T{1}, tangent);
                        const T sine = tangent * cosine;
                        const T pp = diagonalized(p, p);
                        const T qq = diagonalized(q, q);

                        for (size_t k = 0; k < rows; ++k) {
                            if (k == p || k == q) continue;
                            const T kp = diagonalized(k, p);
                            const T kq = diagonalized(k, q);
                            diagonalized(k, p) = cosine * kp - sine * kq;
                            diagonalized(p, k) = diagonalized(k, p);
                            diagonalized(k, q) = sine * kp + cosine * kq;
                            diagonalized(q, k) = diagonalized(k, q);
                        }

                        diagonalized(p, p) = pp - tangent * off_diagonal;
                        diagonalized(q, q) = qq + tangent * off_diagonal;
                        diagonalized(p, q) = T{0};
                        diagonalized(q, p) = T{0};

                        for (size_t k = 0; k < rows; ++k) {
                            const T kp = eigenvectors(k, p);
                            const T kq = eigenvectors(k, q);
                            eigenvectors(k, p) = cosine * kp - sine * kq;
                            eigenvectors(k, q) = sine * kp + cosine * kq;
                        }
                    }
                }
            }
            if (!converged)
                throw ConvergenceError("Symmetric eigen decomposition did not converge");

            std::vector<size_t> order(rows);
            std::iota(order.begin(), order.end(), 0);
            std::ranges::sort(order, [&](size_t lhs, size_t rhs) {
                return diagonalized(lhs, lhs) > diagonalized(rhs, rhs);
            });

            std::vector<T> eigenvalues(rows);
            Matrix sorted_vectors(rows, rows);
            if (rows >= 128) {
                const size_t worker_count =
                    std::min(std::max<size_t>(1, std::thread::hardware_concurrency()), rows);
                const size_t column_chunk =
                    rows / worker_count + (rows % worker_count != 0);
                std::vector<std::jthread> workers;
                workers.reserve(worker_count);
                for (size_t worker = 0; worker < worker_count; ++worker) {
                    const size_t first = worker * column_chunk;
                    const size_t end =
                        first + std::min(column_chunk, (rows > first ? rows - first : 0));
                    workers.emplace_back([&, first, end] {
                        for (size_t j = first; j < end; ++j) {
                            eigenvalues[j] = diagonalized(order[j], order[j]) * scale;
                            for (size_t i = 0; i < rows; ++i)
                                sorted_vectors(i, j) = eigenvectors(i, order[j]);
                        }
                    });
                }
                for (auto& worker : workers)
                    worker.join();
            } else {
                for (size_t j = 0; j < rows; ++j) {
                    eigenvalues[j] = diagonalized(order[j], order[j]) * scale;
                    for (size_t i = 0; i < rows; ++i)
                        sorted_vectors(i, j) = eigenvectors(i, order[j]);
                }
            }
            return {std::move(eigenvalues), std::move(sorted_vectors)};
        }

        [[nodiscard]] constexpr std::tuple<Matrix, std::vector<T>, Matrix> svd() const
            requires std::floating_point<T>
        {
            if (rows < cols) {
                auto [transposed_u, singular_values, transposed_vt] = transpose().svd();
                return {
                    transposed_vt.transpose(),
                    std::move(singular_values),
                    transposed_u.transpose()
                };
            }

            T input_scale{};
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw NonFiniteError("SVD requires finite values");
                input_scale = std::max(input_scale, std::abs(value));
            }

            Matrix work(rows, cols);
            if (input_scale > T{0}) {
                for (size_t i = 0; i < data.size(); ++i)
                    work.data[i] = data[i] / input_scale;
            }
            Matrix right_vectors = Matrix::identity(cols);
            const T tolerance = std::numeric_limits<T>::epsilon()
                              * static_cast<T>(std::max(rows, cols)) * T{8};
            const size_t max_sweeps = std::max(size_t{30}, cols * size_t{5});
            bool converged = cols < 2;

            for (size_t sweep = 0; sweep < max_sweeps && !converged; ++sweep) {
                converged = true;
                for (size_t p = 0; p < cols; ++p) {
                    for (size_t q = p + 1; q < cols; ++q) {
                        T alpha{}, beta{}, gamma{};
                        for (size_t i = 0; i < rows; ++i) {
                            alpha += work(i, p) * work(i, p);
                            beta += work(i, q) * work(i, q);
                            gamma += work(i, p) * work(i, q);
                        }

                        const T threshold = tolerance * std::sqrt(alpha) * std::sqrt(beta);
                        if (std::abs(gamma) <= threshold) continue;
                        converged = false;

                        const T tau = (beta - alpha) / (T{2} * gamma);
                        const T tangent = std::copysign(T{1}, tau)
                                        / (std::abs(tau) + std::hypot(T{1}, tau));
                        const T cosine = T{1} / std::hypot(T{1}, tangent);
                        const T sine = tangent * cosine;
                        for (size_t i = 0; i < rows; ++i) {
                            const T left = work(i, p);
                            const T right = work(i, q);
                            work(i, p) = cosine * left - sine * right;
                            work(i, q) = sine * left + cosine * right;
                        }
                        for (size_t i = 0; i < cols; ++i) {
                            const T left = right_vectors(i, p);
                            const T right = right_vectors(i, q);
                            right_vectors(i, p) = cosine * left - sine * right;
                            right_vectors(i, q) = sine * left + cosine * right;
                        }
                    }
                }
            }
            if (!converged)
                throw ConvergenceError("SVD did not converge");

            std::vector<T> unsorted_values(cols);
            for (size_t j = 0; j < cols; ++j) {
                T norm{};
                for (size_t i = 0; i < rows; ++i)
                    norm = std::hypot(norm, work(i, j));
                unsorted_values[j] = norm;
            }
            std::vector<size_t> order(cols);
            std::iota(order.begin(), order.end(), 0);
            std::ranges::sort(order, [&](size_t lhs, size_t rhs) {
                return unsorted_values[lhs] > unsorted_values[rhs];
            });

            Matrix left_vectors(rows, cols);
            Matrix transposed_right_vectors(cols, cols);
            std::vector<T> singular_values(cols);
            if (cols >= 128) {
                const size_t worker_count =
                    std::min(std::max<size_t>(1, std::thread::hardware_concurrency()), cols);
                const size_t column_chunk =
                    cols / worker_count + (cols % worker_count != 0);
                std::vector<std::jthread> workers;
                workers.reserve(worker_count);
                for (size_t worker = 0; worker < worker_count; ++worker) {
                    const size_t first = worker * column_chunk;
                    const size_t end =
                        first + std::min(column_chunk, (cols > first ? cols - first : 0));
                    workers.emplace_back([&, first, end] {
                        for (size_t j = first; j < end; ++j) {
                            const size_t source = order[j];
                            const T normalized_singular_value = unsorted_values[source];
                            singular_values[j] = normalized_singular_value * input_scale;
                            if (normalized_singular_value > T{0}) {
                                for (size_t i = 0; i < rows; ++i)
                                    left_vectors(i, j) =
                                        work(i, source) / normalized_singular_value;
                            }
                            for (size_t i = 0; i < cols; ++i)
                                transposed_right_vectors(j, i) = right_vectors(i, source);
                        }
                    });
                }
                for (auto& worker : workers)
                    worker.join();
            } else {
                for (size_t j = 0; j < cols; ++j) {
                    const size_t source = order[j];
                    const T normalized_singular_value = unsorted_values[source];
                    singular_values[j] = normalized_singular_value * input_scale;
                    if (normalized_singular_value > T{0}) {
                        for (size_t i = 0; i < rows; ++i)
                            left_vectors(i, j) =
                                work(i, source) / normalized_singular_value;
                    } else {
                        bool found_basis_vector = false;
                        for (size_t candidate = 0;
                             candidate < rows && !found_basis_vector;
                             ++candidate) {
                            std::vector<T> basis(rows, T{0});
                            basis[candidate] = T{1};
                            for (size_t previous = 0; previous < j; ++previous) {
                                T projection{};
                                for (size_t i = 0; i < rows; ++i)
                                    projection += basis[i] * left_vectors(i, previous);
                                for (size_t i = 0; i < rows; ++i)
                                    basis[i] -= projection * left_vectors(i, previous);
                            }
                            T norm{};
                            for (const auto value : basis)
                                norm = std::hypot(norm, value);
                            if (norm > tolerance) {
                                for (size_t i = 0; i < rows; ++i)
                                    left_vectors(i, j) = basis[i] / norm;
                                found_basis_vector = true;
                            }
                        }
                        if (!found_basis_vector)
                            throw NumericalBreakdownError("SVD could not construct an orthonormal basis");
                    }
                    for (size_t i = 0; i < cols; ++i)
                        transposed_right_vectors(j, i) = right_vectors(i, source);
                }
            }
            return {
                std::move(left_vectors),
                std::move(singular_values),
                std::move(transposed_right_vectors)
            };
        }

        [[nodiscard]] constexpr Matrix matrix_exponential(size_t terms = 20) const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Matrix exponential requires a square matrix");
            if (terms < 1)
                throw std::invalid_argument("Matrix exponential requires at least one Taylor term");
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Matrix exponential requires finite values");
            }
            if (rows == 0) return Matrix(0, 0);

            T matrix_norm = norm_infinity();
            if (matrix_norm == T{0}) return identity(rows);

            size_t squarings = 0;
            while (matrix_norm > T{0.5}) {
                matrix_norm /= T{2};
                ++squarings;
            }

            T scale = T{1};
            for (size_t i = 0; i < squarings; ++i)
                scale /= T{2};
            Matrix scaled(rows, cols);
            for (size_t i = 0; i < data.size(); ++i)
                scaled.data[i] = data[i] * scale;

            Matrix result = identity(rows);
            Matrix term = identity(rows);
            for (size_t k = 1; k <= terms; ++k) {
                term = term * scaled;
                term /= static_cast<T>(k);
                static_cast<void>(result += term);
                if (term.norm_frobenius() <=
                    std::numeric_limits<T>::epsilon()
                    * result.norm_frobenius())
                    break;
            }

            for (size_t i = 0; i < squarings; ++i)
                result = result * result;
            return result;
        }

        [[nodiscard]] constexpr Matrix matrix_logarithm() const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Matrix logarithm requires a square matrix");
            if (!is_symmetric())
                throw std::invalid_argument("Matrix logarithm requires a symmetric positive-definite matrix");

            auto [eigenvalues, eigenvectors] = symmetric_eigen();
            Matrix result(rows, cols);
            for (size_t i = 0; i < rows; ++i) {
                if (!(eigenvalues[i] > T{0}) || !std::isfinite(eigenvalues[i]))
                    throw NotPositiveDefiniteError("Matrix logarithm requires positive eigenvalues");
            }

            Matrix log_diagonal(rows, cols);
            for (size_t i = 0; i < rows; ++i)
                log_diagonal(i, i) = std::log(eigenvalues[i]);
            result = eigenvectors * log_diagonal * eigenvectors.transpose();
            return result;
        }

        [[nodiscard]] constexpr Matrix square_root() const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Matrix square root requires a square matrix");
            if (!is_symmetric())
                throw std::invalid_argument("Matrix square root requires a symmetric positive-definite matrix");

            auto [eigenvalues, eigenvectors] = symmetric_eigen();
            Matrix root_diagonal(rows, cols);
            for (size_t i = 0; i < rows; ++i) {
                if (!(eigenvalues[i] >= T{0}) || !std::isfinite(eigenvalues[i]))
                    throw HappaError("Matrix square root requires non-negative eigenvalues");
                root_diagonal(i, i) = std::sqrt(eigenvalues[i]);
            }
            return eigenvectors * root_diagonal * eigenvectors.transpose();
        }

        [[nodiscard]] constexpr Matrix matrix_power(size_t exponent) const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Matrix power requires a square matrix");
            if (exponent == 0) return identity(rows);

            Matrix result = identity(rows);
            Matrix base = *this;
            while (exponent > 0) {
                if (exponent & 1) result = result * base;
                exponent >>= 1;
                if (exponent > 0) base = base * base;
            }
            return result;
        }

        [[nodiscard]] constexpr std::pair<Matrix, Matrix> polar() const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Polar decomposition requires a square matrix");
            if (rows == 0)
                throw std::invalid_argument("Polar decomposition requires a non-empty matrix");
            auto [left_vectors, singular_values, right_vectors] = svd();
            if (singular_values.empty())
                throw NumericalBreakdownError("Polar decomposition failed");

            Matrix unitary = left_vectors * right_vectors;

            Matrix hermitian(cols, cols);
            for (size_t i = 0; i < cols; ++i) {
                for (size_t j = 0; j < cols; ++j) {
                    for (size_t k = 0; k < singular_values.size(); ++k) {
                        hermitian(i, j) += right_vectors(k, i)
                                         * singular_values[k]
                                         * right_vectors(k, j);
                    }
                }
            }
            return {std::move(unitary), std::move(hermitian)};
        }

        [[nodiscard]] constexpr std::pair<std::vector<T>, Matrix>
        generalized_symmetric_eigen(const Matrix &B) const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Generalized eigen decomposition requires a square matrix");
            if (B.rows != rows || B.cols != cols)
                throw std::invalid_argument("Generalized eigen decomposition dimension mismatch");
            if (!is_symmetric())
                throw std::invalid_argument("Generalized eigen decomposition requires a symmetric A");
            if (!B.is_positive_definite())
                throw std::invalid_argument("Generalized eigen decomposition requires positive-definite B");

            Matrix lower = B.cholesky();
            Matrix lower_inverse = lower.inverse();
            Matrix transformed =
                lower_inverse * (*this) * lower_inverse.transpose();
            if (!transformed.is_symmetric())
                throw NumericalBreakdownError("Generalized eigen transformation failed");

            auto [eigenvalues, transformed_vectors] = transformed.symmetric_eigen();
            Matrix eigenvectors(cols, cols);
            eigenvectors = lower_inverse.transpose() * transformed_vectors;
            return {std::move(eigenvalues), std::move(eigenvectors)};
        }

        [[nodiscard]] constexpr std::tuple<Matrix, std::vector<T>, Matrix, size_t>
        rank_revealing(T relative_threshold = T{0}) const
            requires std::floating_point<T>
        {
            auto [left_vectors, singular_values, right_vectors] = svd();
            if (singular_values.empty())
                return {std::move(left_vectors),
                        std::move(singular_values),
                        std::move(right_vectors),
                        0};

            if (relative_threshold < T{0})
                throw std::invalid_argument("Relative threshold must be non-negative");
            if (relative_threshold == T{0}) {
                relative_threshold = std::numeric_limits<T>::epsilon()
                                   * static_cast<T>(std::max(rows, cols)) * T{8};
            }
            const T largest = singular_values.front();
            size_t numerical_rank = 0;
            for (const auto value : singular_values)
                if (value > relative_threshold * largest) ++numerical_rank;
            return {std::move(left_vectors),
                    std::move(singular_values),
                    std::move(right_vectors),
                    numerical_rank};
        }

        [[nodiscard]] constexpr T condition_number() const
            requires std::floating_point<T>
        {
            if (rows == 0 || cols == 0)
                throw std::invalid_argument("Condition number requires a non-empty matrix");

            const auto decomposition = svd();
            const auto& singular_values = std::get<1>(decomposition);
            const T largest = singular_values.front();
            const T smallest = singular_values.back();
            const T tolerance = std::numeric_limits<T>::epsilon()
                              * static_cast<T>(std::max(rows, cols)) * largest * T{8};
            if (smallest <= tolerance)
                return std::numeric_limits<T>::infinity();
            return largest / smallest;
        }

        [[nodiscard]] constexpr Matrix pseudoinverse(
            T relative_threshold = T{0}
        ) const requires std::floating_point<T> {
            auto [left_vectors, singular_values, right_vectors] = svd();
            if (singular_values.empty())
                return Matrix(cols, rows);

            const T largest = singular_values.front();
            if (relative_threshold < T{0})
                throw std::invalid_argument("Relative threshold must be non-negative");
            if (relative_threshold == T{0}) {
                relative_threshold = std::numeric_limits<T>::epsilon()
                                   * static_cast<T>(std::max(rows, cols)) * T{8};
            }

            Matrix result(cols, rows);
            for (size_t j = 0; j < singular_values.size(); ++j) {
                if (singular_values[j] <= relative_threshold * largest) continue;
                const T reciprocal = T{1} / singular_values[j];
                for (size_t i = 0; i < cols; ++i) {
                    for (size_t k = 0; k < rows; ++k) {
                        result(i, k) += right_vectors(j, i)
                                       * reciprocal
                                       * left_vectors(k, j);
                    }
                }
            }
            return result;
        }

        [[nodiscard]] constexpr Matrix solve_svd(
            const Matrix &B,
            T relative_threshold = T{0}
        ) const requires std::floating_point<T> {
            if (rows != B.rows)
                throw std::invalid_argument("Dimension mismatch with B");
            for (const auto value : B.data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Right-hand side must contain finite values");
            }
            if (relative_threshold < T{0})
                throw std::invalid_argument("Relative threshold must be non-negative");

            auto [left_vectors, singular_values, right_vectors] = svd();
            if (singular_values.empty())
                return Matrix(cols, B.cols);

            const T largest = singular_values.front();
            if (relative_threshold == T{0}) {
                relative_threshold = std::numeric_limits<T>::epsilon()
                                   * static_cast<T>(std::max(rows, cols)) * T{8};
            }

            Matrix solution(cols, B.cols);
            for (size_t j = 0; j < singular_values.size(); ++j) {
                if (singular_values[j] <= relative_threshold * largest) continue;
                const T reciprocal = T{1} / singular_values[j];
                for (size_t output_column = 0; output_column < B.cols; ++output_column) {
                    T projection{};
                    for (size_t i = 0; i < rows; ++i)
                        projection += left_vectors(i, j) * B(i, output_column);
                    projection *= reciprocal;
                    for (size_t i = 0; i < cols; ++i)
                        solution(i, output_column) +=
                            right_vectors(j, i) * projection;
                }
            }
            return solution;
        }

        [[nodiscard]] constexpr Matrix solve_cholesky(const Matrix &B) const
            requires std::floating_point<T>
        {
            if (rows != cols)
                throw std::invalid_argument("Matrix must be square to solve");
            if (rows != B.rows)
                throw std::invalid_argument("Dimension mismatch with B");
            for (const auto value : B.data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Right-hand side must contain finite values");
            }

            const Matrix lower = cholesky();
            Matrix solution(rows, B.cols);

            for (size_t j = 0; j < B.cols; ++j) {
                for (size_t i = 0; i < rows; ++i) {
                    T value = B(i, j);
                    for (size_t k = 0; k < i; ++k)
                        value -= lower(i, k) * solution(k, j);
                    solution(i, j) = value / lower(i, i);
                }
            }

            for (size_t j = 0; j < B.cols; ++j) {
                for (size_t i = rows; i-- > 0;) {
                    T value = solution(i, j);
                    for (size_t k = i + 1; k < rows; ++k)
                        value -= lower(k, i) * solution(k, j);
                    solution(i, j) = value / lower(i, i);
                }
            }

            return solution;
        }

        [[nodiscard]] constexpr Matrix least_squares(const Matrix &B) const
            requires std::floating_point<T>
        {
            if (rows < cols)
                throw std::invalid_argument("Least-squares requires at least as many rows as columns");
            if (rows != B.rows)
                throw std::invalid_argument("Dimension mismatch with B");
            for (const auto value : B.data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Right-hand side must contain finite values");
            }

            auto [orthogonal, upper] = qr();
            T scale{};
            for (size_t i = 0; i < cols; ++i)
                scale = std::max(scale, std::abs(upper(i, i)));
            const T tolerance = std::numeric_limits<T>::epsilon()
                             * scale * static_cast<T>(std::max(size_t{1}, rows)) * T{16};

            Matrix transformed = orthogonal.transpose() * B;
            Matrix solution(cols, B.cols);
            for (size_t i = 0; i < cols; ++i) {
                if (std::abs(upper(i, i)) <= tolerance)
                    throw RankDeficientError("Least-squares matrix is rank deficient");
            }

            for (size_t j = 0; j < B.cols; ++j) {
                for (size_t i = cols; i-- > 0;) {
                    T value = transformed(i, j);
                    for (size_t k = i + 1; k < cols; ++k)
                        value -= upper(i, k) * solution(k, j);
                    solution(i, j) = value / upper(i, i);
                }
            }

            return solution;
        }

        [[nodiscard]] constexpr Matrix solve(const Matrix &B) const {
            if (rows != cols) throw std::invalid_argument("Matrix must be square to solve");
            if (rows != B.rows) throw std::invalid_argument("Dimension mismatch with B");
            T matrix_scale{};
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw NonFiniteError("Matrix must contain finite values");
                matrix_scale = std::max(matrix_scale, std::abs(value));
            }
            for (const auto value : B.data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Right-hand side must contain finite values");
            }
            if (rows == 0) return Matrix(0, B.cols);

            size_t n = rows;
            const T singular_tolerance = std::numeric_limits<T>::epsilon()
                                       * matrix_scale
                                       * static_cast<T>(n)
                                       * T{32};
            Matrix LU = *this;
            std::vector<size_t> P(n);
            std::iota(P.begin(), P.end(), 0);

            for (size_t k = 0; k < n; ++k) {
                size_t pivot = k;
                T max_val = std::abs(LU(k, k));
                for (size_t i = k + 1; i < n; ++i) {
                    T val = std::abs(LU(i, k));
                    if (val > max_val) {
                        max_val = val;
                        pivot = i;
                    }
                }

                if (max_val <= singular_tolerance)
                    throw RankDeficientError("Matrix is singular or numerically rank deficient");

                if (pivot != k) {
                    for (size_t j = 0; j < n; ++j) std::swap(LU(k, j), LU(pivot, j));
                    std::swap(P[k], P[pivot]);
                }

                T inv_pivot = T{1} / LU(k, k);
                for (size_t i = k + 1; i < n; ++i) {
                    LU(i, k) *= inv_pivot;
                    T multiplier = LU(i, k);

                    for (size_t j = k + 1; j < n; ++j) {
                        LU(i, j) -= multiplier * LU(k, j);
                    }
                }
            }

            Matrix X(n, B.cols);
            for (size_t j = 0; j < B.cols; ++j) {
                for (size_t i = 0; i < n; ++i) {
                    X(i, j) = B(P[i], j);
                    for (size_t k = 0; k < i; ++k) {
                        X(i, j) -= LU(i, k) * X(k, j);
                    }
                }
            }

            for (size_t j = 0; j < B.cols; ++j) {
                for (std::ptrdiff_t i =  static_cast<std::ptrdiff_t>(n) - 1; i >= 0; --i) {
                    for (size_t k = i + 1; k < n; ++k) {
                        X(i, j) -= LU(i, k) * X(k, j);
                    }
                    X(i, j) /= LU(i, i);
                }
            }

            return X;
        }

        [[nodiscard]] constexpr T determinant() const {
            size_t n = rows;
            if (rows != cols)
                throw std::invalid_argument("Determinant requires a square matrix");
            T matrix_scale{};
            for (const auto value : data) {
                if (!std::isfinite(value))
                    throw std::invalid_argument("Determinant requires finite values");
                matrix_scale = std::max(matrix_scale, std::abs(value));
            }
            if (n == 0) return T{1};
            const T singular_tolerance = std::numeric_limits<T>::epsilon()
                                       * matrix_scale
                                       * static_cast<T>(n)
                                       * T{32};
            Matrix LU = *this;
            int sign = 1;
            for (size_t k = 0; k < n; ++k) {
                size_t pivot = k;
                T max_v = std::abs(LU(k, k));
                for (size_t i = k + 1; i < n; ++i) if (std::abs(LU(i, k)) > max_v) {
                    max_v = std::abs(LU(i, k));
                    pivot = i;
                }
                if (max_v <= singular_tolerance) return T{0};
                if (pivot != k) {
                    for (size_t j = 0; j < n; ++j) std::swap(LU(k, j), LU(pivot, j));
                    sign *= -1;
                }
                for (size_t i = k + 1; i < n; ++i) {
                    LU(i, k) /= LU(k, k);
                    T mult = LU(i, k);
                    for (size_t j = k + 1; j < n; ++j) LU(i, j) -= mult * LU(k, j);
                }
            }
            T det = static_cast<T>(sign);
            for (size_t i = 0; i < n; ++i) det *= LU(i, i);
            return det;
        }

        [[nodiscard]] constexpr Matrix operator/(const Matrix &other) const {
            if (other.rows != other.cols) throw std::invalid_argument("Division requires square denominator");
            if (cols != other.rows) throw std::invalid_argument("Division dimension mismatch");
            if constexpr (std::floating_point<T>) {
                for (const auto value : data)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Numerator must contain finite values");
                for (const auto value : other.data)
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Denominator must contain finite values");
            }
            auto AT = this->transpose();
            auto BT = other.transpose();
            return BT.solve(AT).transpose();
        }

        [[nodiscard]] bool operator==(const Matrix<T> &other) const {
            return rows == other.rows && cols == other.cols && data == other.data;
        }

        template<typename Self>
        constexpr auto begin(this Self &&self) { return self.data.begin(); }

        template<typename Self>
        constexpr auto end(this Self &&self) { return self.data.end(); }

        constexpr void sort_rows() {
            for (auto row: data | std::views::chunk(cols)) {
                std::ranges::sort(row);
            }
        }

        constexpr void sort_cols() {
            for (size_t j: std::views::iota(0u, cols)) {
                auto col_view = std::views::iota(0u, rows)
                                | std::views::transform([&](size_t i) { return (*this)(i, j); });

                auto col_data = std::ranges::to<std::vector<T> >(col_view);
                std::ranges::sort(col_data);

                for (size_t i: std::views::iota(0u, rows)) (*this)(i, j) = col_data[i];
            }
        }

        [[nodiscard]] friend constexpr Matrix operator*(Matrix mat, const T &scalar) { return mat *= scalar; }
        [[nodiscard]] friend constexpr Matrix operator/(Matrix mat, const T &scalar) { return mat /= scalar; }
        [[nodiscard]] friend constexpr Matrix operator+(Matrix lhs, const Matrix &rhs) { return lhs += rhs; }
        [[nodiscard]] friend constexpr Matrix operator-(Matrix lhs, const Matrix &rhs) { return lhs -= rhs; }
    };

    template<typename T>
    Matrix(std::initializer_list<std::initializer_list<T> >) -> Matrix<T>;
}

template<happa::MatrixElement T>
struct std::formatter<happa::Matrix<T> > {
    constexpr auto static parse(std::format_parse_context &ctx) { return ctx.begin(); }

    auto format(const happa::Matrix<T> &mat, std::format_context &ctx) const {
        auto out = std::format_to(ctx.out(), "Matrix({}x{}):\n", mat.rows, mat.cols);
        for (auto row: mat.data | std::views::chunk(mat.cols)) {
            out = std::format_to(out, "[");
            bool first = true;
            for (auto elem: row) {
                if (!first) out = std::format_to(out, ", ");
                out = std::format_to(out, "{}", elem);
                first = false;
            }
            out = std::format_to(out, "]\n");
        }
        return out;
    }
};