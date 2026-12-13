#pragma once

#include "Happa/Matrix.hpp"
#include <cassert>
#include <chrono>
#include <iostream>
#include <print>
#include <stdexcept>
#include <random>
#include <vector>
#include <numeric>

namespace happa::test {

    consteval bool run_constexpr_tests() {
        Matrix<int> A = {{1, 2}, {3, 4}};
        auto I = Matrix<int>::identity(2);
        if (I(0, 0) != 1 || I(0, 1) != 0 || I(1, 1) != 1) return false;

        Matrix<int> fib = {{1, 1}, {1, 0}};
        auto fib2 = fib ^ 2;
        if (fib2(0, 0) != 2 || fib2(1, 1) != 1) return false;

        return true;
    }

    static_assert(run_constexpr_tests());

    inline void test_division() {
        std::println("\n--- Testing Matrix Division (LU Solve/Inverse) ---");

        auto is_near = [](double a, double b, double epsilon = 1e-9) {
            return std::abs(a - b) < epsilon;
        };

        Matrix<double> A = {{2.0, 1.0}, {1.0, 3.0}};
        Matrix<double> B = {{5.0}, {10.0}};

        Matrix<double> validation_matrix = {{1.0, 2.0}, {3.0, 4.0}};
        assert(validation_matrix.norm_1() == 6.0);
        assert(validation_matrix.norm_infinity() == 7.0);
        assert(is_near(validation_matrix.norm_frobenius(), std::sqrt(30.0)));
        assert(validation_matrix.is_symmetric() == false);
        assert(A.is_symmetric());
        assert(A.is_positive_definite());
        assert(A.is_full_rank());
        assert(validation_matrix.rank() == 2);
        assert(validation_matrix.nullity() == 0);
        assert(validation_matrix.trace() == 5.0);
        std::println("[PASS] Norm, rank and matrix-property checks correct.");

        auto X = A.solve(B);
        assert(is_near(X(0, 0), 1.0));
        assert(is_near(X(1, 0), 3.0));
        auto residual = A * X;
        assert(is_near(residual(0, 0), B(0, 0)));
        assert(is_near(residual(1, 0), B(1, 0)));
        std::println("[PASS] solve(AX=B) correct.");

        Matrix<double> qr_input = {{12, -51, 4}, {6, 167, -68}, {-4, 24, -41}};
        auto [Q, R] = qr_input.qr();
        assert(Q.rows == qr_input.rows && Q.cols == qr_input.rows);
        assert(R.rows == qr_input.rows && R.cols == qr_input.cols);
        auto reconstructed = Q * R;
        auto orthogonality = Q.transpose() * Q;
        auto identity = Matrix<double>::identity(Q.rows);
        for (size_t i = 0; i < qr_input.data.size(); ++i)
            assert(is_near(reconstructed.data[i], qr_input.data[i]));
        for (size_t i = 0; i < identity.data.size(); ++i)
            assert(is_near(orthogonality.data[i], identity.data[i]));

        auto [parallel_Q, parallel_R] = qr_input.qr_parallel(2);
        auto parallel_reconstruction = parallel_Q * parallel_R;
        for (size_t i = 0; i < qr_input.data.size(); ++i)
            assert(is_near(parallel_reconstruction.data[i], qr_input.data[i]));

        Matrix<double> symmetric = {{4, 1}, {1, 3}};
        auto [eigenvalues, eigenvectors] = symmetric.symmetric_eigen();
        Matrix<double> eigenvalue_matrix(2, 2);
        for (size_t i = 0; i < eigenvalues.size(); ++i)
            eigenvalue_matrix(i, i) = eigenvalues[i];
        auto eigen_reconstruction = eigenvectors * eigenvalue_matrix * eigenvectors.transpose();
        auto eigen_orthogonality = eigenvectors.transpose() * eigenvectors;
        auto eigen_residual = symmetric * eigenvectors - eigenvectors * eigenvalue_matrix;
        auto two_dimensional_identity = Matrix<double>::identity(2);
        for (size_t i = 0; i < symmetric.data.size(); ++i)
            assert(is_near(eigen_reconstruction.data[i], symmetric.data[i]));
        for (size_t i = 0; i < eigen_orthogonality.data.size(); ++i)
            assert(is_near(eigen_orthogonality.data[i], two_dimensional_identity.data[i]));
        for (const auto value : eigen_residual.data)
            assert(is_near(value, 0.0));
        assert(eigenvalues[0] >= eigenvalues[1]);

        Matrix<double> large_symmetric = {{1e200, 0}, {0, 2e200}};
        auto [large_eigenvalues, large_eigenvectors] = large_symmetric.symmetric_eigen();
        assert(is_near(large_eigenvalues[0] / 1e200, 2.0));
        assert(is_near(large_eigenvalues[1] / 1e200, 1.0));
        auto large_eigen_reconstruction =
            large_eigenvectors * Matrix<double>{{large_eigenvalues[0], 0},
                                                 {0, large_eigenvalues[1]}}
                                * large_eigenvectors.transpose();
        for (size_t i = 0; i < large_symmetric.data.size(); ++i)
            assert(is_near(large_eigen_reconstruction.data[i] / 1e200,
                           large_symmetric.data[i] / 1e200));
        std::println("[PASS] Symmetric eigenvalues and eigenvectors satisfy residual checks.");

        bool rejected_non_symmetric_eigen_input = false;
        try {
            Matrix<double> non_symmetric = {{1, 2}, {0, 1}};
            static_cast<void>(non_symmetric.symmetric_eigen());
        } catch (const happa::HappaError&) {
            rejected_non_symmetric_eigen_input = true;
        }
        assert(rejected_non_symmetric_eigen_input);

        Matrix<double> svd_input = {{1, 2}, {3, 4}, {5, 6}};
        auto [svd_u, singular_values, svd_vt] = svd_input.svd();
        Matrix<double> sigma(2, 2);
        for (size_t i = 0; i < singular_values.size(); ++i)
            sigma(i, i) = singular_values[i];
        auto svd_reconstruction = svd_u * sigma * svd_vt;
        auto svd_u_orthogonality = svd_u.transpose() * svd_u;
        auto svd_v_orthogonality = svd_vt * svd_vt.transpose();
        for (size_t i = 0; i < svd_input.data.size(); ++i)
            assert(is_near(svd_reconstruction.data[i], svd_input.data[i]));
        for (size_t i = 0; i < sigma.data.size(); ++i) {
            assert(is_near(svd_u_orthogonality.data[i], two_dimensional_identity.data[i]));
            assert(is_near(svd_v_orthogonality.data[i], two_dimensional_identity.data[i]));
        }
        assert(singular_values[0] >= singular_values[1]);

        Matrix<double> wide_svd_input = {{1, 2, 3}, {4, 5, 6}};
        auto [wide_u, wide_singular_values, wide_vt] = wide_svd_input.svd();
        Matrix<double> wide_sigma(2, 2);
        for (size_t i = 0; i < wide_singular_values.size(); ++i)
            wide_sigma(i, i) = wide_singular_values[i];
        auto wide_svd_reconstruction = wide_u * wide_sigma * wide_vt;
        for (size_t i = 0; i < wide_svd_input.data.size(); ++i)
            assert(is_near(wide_svd_reconstruction.data[i], wide_svd_input.data[i]));

        Matrix<double> rank_deficient_svd_input = {{1, 2}, {2, 4}, {3, 6}};
        auto [rank_u, rank_s, rank_vt] = rank_deficient_svd_input.svd();
        Matrix<double> rank_sigma(2, 2);
        for (size_t i = 0; i < rank_s.size(); ++i)
            rank_sigma(i, i) = rank_s[i];
        auto rank_reconstruction = rank_u * rank_sigma * rank_vt;
        auto rank_u_orthogonality = rank_u.transpose() * rank_u;
        for (size_t i = 0; i < rank_deficient_svd_input.data.size(); ++i)
            assert(is_near(rank_reconstruction.data[i], rank_deficient_svd_input.data[i]));
        for (size_t i = 0; i < rank_u_orthogonality.data.size(); ++i)
            assert(is_near(rank_u_orthogonality.data[i], two_dimensional_identity.data[i]));

        Matrix<double> large_svd_input = {{1e200, 0}, {0, 2e200}};
        auto [large_u, large_singular_values, large_vt] = large_svd_input.svd();
        Matrix<double> large_sigma(2, 2);
        for (size_t i = 0; i < large_singular_values.size(); ++i)
            large_sigma(i, i) = large_singular_values[i];
        auto large_svd_reconstruction = large_u * large_sigma * large_vt;
        for (size_t i = 0; i < large_svd_input.data.size(); ++i)
            assert(is_near(large_svd_reconstruction.data[i] / 1e200,
                           large_svd_input.data[i] / 1e200));

        Matrix<double> zero_svd_input(2, 3);
        auto [zero_u, zero_s, zero_vt] = zero_svd_input.svd();
        auto zero_u_orthogonality = zero_u.transpose() * zero_u;
        auto zero_v_orthogonality = zero_vt * zero_vt.transpose();
        for (size_t i = 0; i < zero_s.size(); ++i)
            assert(zero_s[i] == 0.0);
        for (size_t i = 0; i < zero_u_orthogonality.data.size(); ++i)
            assert(is_near(zero_u_orthogonality.data[i], two_dimensional_identity.data[i]));
        for (size_t i = 0; i < zero_v_orthogonality.data.size(); ++i)
            assert(is_near(zero_v_orthogonality.data[i], two_dimensional_identity.data[i]));
        std::println("[PASS] Tall and wide SVD reconstructions correct.");

        Matrix<double> tall = {{1, 1}, {1, 0}, {1, 2}, {1, 3}};
        auto [tall_q, tall_r] = tall.qr();
        auto tall_reconstructed = tall_q * tall_r;
        auto tall_orthogonality = tall_q.transpose() * tall_q;
        auto tall_identity = Matrix<double>::identity(tall.rows);
        for (size_t i = 0; i < tall.data.size(); ++i)
            assert(is_near(tall_reconstructed.data[i], tall.data[i]));
        for (size_t i = 0; i < tall_identity.data.size(); ++i)
            assert(is_near(tall_orthogonality.data[i], tall_identity.data[i]));

        Matrix<double> least_squares_solution = {{2}, {-1}};
        auto least_squares_rhs = tall * least_squares_solution;
        auto fitted = tall.least_squares(least_squares_rhs);
        auto least_squares_residual = tall * fitted - least_squares_rhs;
        assert(is_near(fitted(0, 0), least_squares_solution(0, 0)));
        assert(is_near(fitted(1, 0), least_squares_solution(1, 0)));
        for (const auto value : least_squares_residual.data)
            assert(is_near(value, 0.0));

        Matrix<double> noisy_rhs = {{1.1}, {1.0}, {2.1}, {2.9}};
        auto noisy_fit = tall.least_squares(noisy_rhs);
        auto normal_residual = tall.transpose() * (tall * noisy_fit - noisy_rhs);
        for (const auto value : normal_residual.data)
            assert(is_near(value, 0.0));

        Matrix<double> nearly_collinear = {
            {1, 1},
            {1, 1 + 1e-7},
            {1, 1 - 1e-7},
            {1, 1 + 2e-7}
        };
        auto nearly_collinear_rhs = nearly_collinear * least_squares_solution;
        auto nearly_collinear_fit = nearly_collinear.least_squares(nearly_collinear_rhs);
        auto nearly_collinear_residual =
            nearly_collinear * nearly_collinear_fit - nearly_collinear_rhs;
        assert(is_near(nearly_collinear_fit(0, 0), 2.0, 1e-7));
        assert(is_near(nearly_collinear_fit(1, 0), -1.0, 1e-7));
        for (const auto value : nearly_collinear_residual.data)
            assert(is_near(value, 0.0, 1e-9));
        std::println("[PASS] QR least-squares solutions satisfy residual checks.");

        Matrix<double> pseudoinverse_input = {{1, 2}, {2, 4}, {3, 6}};
        auto pseudo = pseudoinverse_input.pseudoinverse();
        auto pseudo_reconstruction =
            pseudoinverse_input * pseudo * pseudoinverse_input;
        for (size_t i = 0; i < pseudoinverse_input.data.size(); ++i)
            assert(is_near(pseudo_reconstruction.data[i], pseudoinverse_input.data[i]));

        auto pseudo_fixed_point =
            pseudo * pseudoinverse_input * pseudo;
        for (size_t i = 0; i < pseudo.data.size(); ++i)
            assert(is_near(pseudo_fixed_point.data[i], pseudo.data[i]));

        Matrix<double> svd_rhs = {{1}, {2}, {3}};
        auto svd_fit = pseudoinverse_input.solve_svd(svd_rhs);
        auto svd_normal_residual =
            pseudoinverse_input.transpose() *
            (pseudoinverse_input * svd_fit - svd_rhs);
        for (const auto value : svd_normal_residual.data)
            assert(is_near(value, 0.0));

        Matrix<double> invertible = {{4, 7}, {2, 6}};
        auto invertible_pseudo = invertible.pseudoinverse();
        auto invertible_identity = invertible * invertible_pseudo;
        auto identity_two = Matrix<double>::identity(2);
        for (size_t i = 0; i < identity_two.data.size(); ++i)
            assert(is_near(invertible_identity.data[i], identity_two.data[i]));
        std::println("[PASS] SVD pseudoinverse and rank-deficient least-squares correct.");

        bool rejected_rank_deficient = false;
        try {
            Matrix<double> rank_deficient = {{1, 2}, {2, 4}, {3, 6}};
            Matrix<double> rank_rhs = {{1}, {2}, {3}};
            static_cast<void>(rank_deficient.least_squares(rank_rhs));
        } catch (const happa::HappaError&) {
            rejected_rank_deficient = true;
        }
        assert(rejected_rank_deficient);
        assert(std::isinf(Matrix<double>{{1, 2}, {2, 4}}.condition_number()));
        assert(Matrix<double>{{1, 2}, {2, 4}, {3, 6}}.rank() == 1);
        assert(Matrix<double>{{1, 2}, {2, 4}, {3, 6}}.nullity() == 1);
        assert(Matrix<double>{{1, 2}, {2, 4}, {3, 6}}.is_full_rank() == false);

        Matrix<double> residual_solution = {{1.0}, {2.0}};
        Matrix<double> residual_rhs = A * residual_solution;
        auto residual_matrix = A.residual(residual_solution, residual_rhs);
        for (const auto value : residual_matrix.data)
            assert(is_near(value, 0.0));
        assert(A.relative_residual(residual_solution, residual_rhs) < 1e-15);
        assert(Matrix<double>::relative_error(residual_solution, residual_solution) == 0.0);
        std::println("[PASS] Residual and backward-error validation correct.");

        Matrix<double> wide = {{1, 2, 3, 4}, {5, 6, 7, 8}};
        auto [wide_q, wide_r] = wide.qr();
        auto wide_reconstructed = wide_q * wide_r;
        for (size_t i = 0; i < wide.data.size(); ++i)
            assert(is_near(wide_reconstructed.data[i], wide.data[i]));
        std::println("[PASS] Householder QR reconstruction and orthogonality correct.");

        Matrix<double> positive_definite = {
            {4, 12, -16},
            {12, 37, -43},
            {-16, -43, 98}
        };
        auto lower = positive_definite.cholesky();
        auto cholesky_reconstruction = lower * lower.transpose();
        for (size_t i = 0; i < positive_definite.data.size(); ++i)
            assert(is_near(cholesky_reconstruction.data[i], positive_definite.data[i]));
        for (size_t i = 0; i < lower.rows; ++i)
            for (size_t j = i + 1; j < lower.cols; ++j)
                assert(lower(i, j) == 0.0);
        std::println("[PASS] Cholesky reconstruction correct.");

        Matrix<double> expected_solution = {{1}, {2}, {-1}};
        auto cholesky_rhs = positive_definite * expected_solution;
        auto cholesky_solution = positive_definite.solve_cholesky(cholesky_rhs);
        auto cholesky_residual = positive_definite * cholesky_solution - cholesky_rhs;
        for (const auto value : cholesky_residual.data)
            assert(is_near(value, 0.0));

        Matrix<double> ill_conditioned_spd = {{1e-4, 0}, {0, 1e4}};
        assert(is_near(ill_conditioned_spd.condition_number(), 1e8, 1e-3));
        Matrix<double> ill_conditioned_solution = {{3}, {-2}};
        auto ill_conditioned_rhs = ill_conditioned_spd * ill_conditioned_solution;
        auto ill_conditioned_result = ill_conditioned_spd.solve_cholesky(ill_conditioned_rhs);
        auto ill_conditioned_residual =
            ill_conditioned_spd * ill_conditioned_result - ill_conditioned_rhs;
        for (const auto value : ill_conditioned_residual.data)
            assert(is_near(value, 0.0, 1e-10));
        assert(is_near(ill_conditioned_result(0, 0), 3.0));
        assert(is_near(ill_conditioned_result(1, 0), -2.0));
        std::println("[PASS] Cholesky solves satisfy residual checks.");

        bool rejected_non_positive_definite = false;
        try {
            Matrix<double> indefinite = {{1, 2}, {2, 1}};
            static_cast<void>(indefinite.cholesky());
        } catch (const happa::HappaError&) {
            rejected_non_positive_definite = true;
        }
        assert(rejected_non_positive_definite);
        std::println("[PASS] Cholesky rejects non-positive-definite matrices.");

        bool rejected_non_symmetric = false;
        try {
            Matrix<double> non_symmetric = {{1, 0.2}, {0, 1}};
            static_cast<void>(non_symmetric.cholesky());
        } catch (const happa::HappaError&) {
            rejected_non_symmetric = true;
        }
        assert(rejected_non_symmetric);

        Matrix<double> exponential_input = {{0, 1}, {0, 0}};
        auto exponential = exponential_input.matrix_exponential();
        assert(is_near(exponential(0, 0), 1.0));
        assert(is_near(exponential(0, 1), 1.0));
        assert(is_near(exponential(1, 0), 0.0));
        assert(is_near(exponential(1, 1), 1.0));

        Matrix<double> logarithm_input = {{2, 0}, {0, 3}};
        auto logarithm = logarithm_input.matrix_logarithm();
        assert(is_near(logarithm(0, 0), std::log(2.0)));
        assert(is_near(logarithm(1, 1), std::log(3.0)));
        assert(is_near(logarithm(0, 1), 0.0));
        assert(is_near(logarithm(1, 0), 0.0));

        Matrix<double> power_input = {{1, 1}, {0, 1}};
        auto power_four = power_input.matrix_power(4);
        assert(is_near(power_four(0, 0), 1.0));
        assert(is_near(power_four(0, 1), 4.0));
        assert(is_near(power_four(1, 0), 0.0));
        assert(is_near(power_four(1, 1), 1.0));

        Matrix<double> square_root_input = {{4, 0}, {0, 9}};
        auto square_root = square_root_input.square_root();
        assert(is_near(square_root(0, 0), 2.0));
        assert(is_near(square_root(1, 1), 3.0));
        auto square_root_reconstruction = square_root * square_root;
        for (size_t i = 0; i < square_root_input.data.size(); ++i)
            assert(is_near(square_root_reconstruction.data[i], square_root_input.data[i]));

        Matrix<double> polar_input = {{1, 2}, {3, 4}};
        auto [polar_unitary, polar_positive] = polar_input.polar();
        auto polar_reconstruction = polar_unitary * polar_positive;
        for (size_t i = 0; i < polar_input.data.size(); ++i)
            assert(is_near(polar_reconstruction.data[i], polar_input.data[i]));
        auto polar_orthogonality =
            polar_unitary.transpose() * polar_unitary;
        auto polar_identity = Matrix<double>::identity(2);
        for (size_t i = 0; i < polar_identity.data.size(); ++i)
            assert(is_near(polar_orthogonality.data[i], polar_identity.data[i]));

        Matrix<double> generalized_a = {{5, 2}, {2, 2}};
        Matrix<double> generalized_b = {{2, 0}, {0, 1}};
        auto [generalized_values, generalized_vectors] =
            generalized_a.generalized_symmetric_eigen(generalized_b);
        for (size_t column = 0; column < generalized_vectors.cols; ++column) {
            Matrix<double> eigenvector_column(2, 1);
            for (size_t row = 0; row < 2; ++row)
                eigenvector_column(row, 0) = generalized_vectors(row, column);
            auto left = generalized_a * eigenvector_column;
            auto right = generalized_b * eigenvector_column;
            for (size_t row = 0; row < 2; ++row)
                assert(is_near(left(row, 0),
                               generalized_values[column] * right(row, 0)));
        }

        auto [revealing_u, revealing_s, revealing_vt, revealing_rank] =
            rank_deficient_svd_input.rank_revealing();
        assert(revealing_rank == 1);
        assert(revealing_s.size() == 2);
        assert(revealing_u.rows == 3 && revealing_vt.cols == 2);
        std::println("[PASS] Matrix exponential, logarithm, polar and generalized eigen checks correct.");

        Matrix<double> M1 = {{1, 2}, {3, 4}};
        Matrix<double> M2 = {{5, 6}, {7, 8}};
        Matrix<double> C = M1 * M2;
        Matrix<double> Result = C / M2;

        for (size_t i = 0; i < M1.data.size(); ++i) {
            assert(is_near(Result.data[i], M1.data[i]));
        }
        std::println("[PASS] operator/ (Matrix Right-Division) correct.");

        auto invA = A.inverse();
        auto I_check = A * invA;
        auto I = Matrix<double>::identity(2);

        for (size_t i = 0; i < 4; ++i)
            assert(is_near(I_check.data[i], I.data[i]));

        std::println("[PASS] inverse() correct.");

        Matrix<double> D = {{3, 8}, {4, 6}};
        assert(is_near(D.determinant(), -14.0));
        std::println("[PASS] determinant() correct.");
    }

    inline void run_all_tests() {
        std::println("--- Running Happa Matrix Test Suite ---");

        bool rejected_ragged_matrix = false;
        try {
            static_cast<void>(Matrix<double>{{1, 2}, {3}});
        } catch (const std::invalid_argument&) {
            rejected_ragged_matrix = true;
        }
        assert(rejected_ragged_matrix);

        bool rejected_nonfinite_qr = false;
        try {
            Matrix<double> nonfinite = {{1, 0}, {0, std::numeric_limits<double>::quiet_NaN()}};
            static_cast<void>(nonfinite.qr());
        } catch (const happa::HappaError&) {
            rejected_nonfinite_qr = true;
        }
        assert(rejected_nonfinite_qr);

        Matrix<double> empty(0, 0);
        assert(empty.determinant() == 1.0);
        assert(empty.solve(Matrix<double>(0, 1)).rows == 0);

        Matrix<double> scaled = {{1e-300, 0.0}, {0.0, 1e-300}};
        Matrix<double> scaled_rhs = {{1e-300}, {2e-300}};
        auto scaled_solution = scaled.solve(scaled_rhs);
        assert(scaled_solution(0, 0) == 1.0);
        assert(scaled_solution(1, 0) == 2.0);
        assert(scaled.determinant() == 0.0);

        bool rejected_nonfinite_solve = false;
        try {
            Matrix<double> nonfinite = {{1, 0}, {0, std::numeric_limits<double>::quiet_NaN()}};
            Matrix<double> rhs = {{1}, {1}};
            static_cast<void>(nonfinite.solve(rhs));
        } catch (const happa::HappaError&) {
            rejected_nonfinite_solve = true;
        }
        assert(rejected_nonfinite_solve);

        std::mt19937 generator(123456);
        std::uniform_real_distribution<double> distribution(-1.0, 1.0);
        for (size_t size = 2; size <= 6; ++size) {
            Matrix<double> matrix(size, size);
            for (auto& value : matrix.data)
                value = distribution(generator);

            auto gram = matrix.transpose() * matrix;
            for (size_t i = 0; i < size; ++i)
                gram(i, i) += 0.25;

            Matrix<double> solution(size, 1);
            for (size_t i = 0; i < size; ++i)
                solution(i, 0) = static_cast<double>(i + 1);
            auto right_hand_side = gram * solution;
            auto computed = gram.solve_cholesky(right_hand_side);
            auto solve_residual = gram.residual(computed, right_hand_side);
            for (const auto value : solve_residual.data)
                assert(std::abs(value) < 1e-7);

            auto [eigenvalues, eigenvectors] = gram.symmetric_eigen();
            Matrix<double> eigenvalue_matrix(size, size);
            for (size_t i = 0; i < eigenvalues.size(); ++i)
                eigenvalue_matrix(i, i) = eigenvalues[i];
            auto eigen_residual = gram * eigenvectors - eigenvectors * eigenvalue_matrix;
            for (const auto value : eigen_residual.data)
                assert(std::abs(value) < 1e-7);
        }

        for (size_t rows = 2; rows <= 5; ++rows) {
            Matrix<double> rectangular(rows, rows + 1);
            for (auto& value : rectangular.data)
                value = distribution(generator);
            auto [u, singular_values, vt] = rectangular.svd();
            Matrix<double> sigma(rows, rows);
            for (size_t i = 0; i < singular_values.size(); ++i)
                sigma(i, i) = singular_values[i];
            auto reconstruction = u * sigma * vt;
            for (size_t i = 0; i < rectangular.data.size(); ++i)
                assert(std::abs(reconstruction.data[i] - rectangular.data[i])
                       < 1e-7 * std::max(1.0, std::abs(rectangular.data[i])));
        }
        std::println("[PASS] Randomized numerical reconstruction and solve checks correct.");

        Matrix<int> S1 = {{1, 2}, {3, 4}};
        Matrix<int> S2 = {{5, 6}, {7, 8}};

        assert(S1.multiply_standard(S2) == S1.strassen(S2));
        assert(S1.multiply_standard(S2) == S1.tiled_multiply(S2));
        Matrix<double> parallel_a = {{1, 2, 3}, {4, 5, 6}};
        Matrix<double> parallel_b = {{7, 8}, {9, 10}, {11, 12}};
        assert(parallel_a.multiply_parallel(parallel_b, 2) == parallel_a.tiled_multiply(parallel_b));
        assert(parallel_a.multiply_parallel(parallel_b) == parallel_a.tiled_multiply(parallel_b));

        std::println("[PASS] All multiplication variants yield identical results.");

        Matrix<long long> f = {{1, 1}, {1, 0}};
        assert((f ^ 10)(0, 1) == 55);
        std::println("[PASS] Binary Exponentiation logic correct.");

        test_division();

        std::println("All tests completed.");
    }
}
 #include "Happa/Matrix.hpp"