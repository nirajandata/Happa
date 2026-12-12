#pragma once

#include <cassert>
#include <chrono>
#include <iostream>
#include <print>
#include <stdexcept>
#include <random>
#include <vector>
#include <numeric>
#include "Happa/Matrix.hpp"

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

        bool rejected_rank_deficient = false;
        try {
            Matrix<double> rank_deficient = {{1, 2}, {2, 4}, {3, 6}};
            Matrix<double> rank_rhs = {{1}, {2}, {3}};
            static_cast<void>(rank_deficient.least_squares(rank_rhs));
        } catch (const std::runtime_error&) {
            rejected_rank_deficient = true;
        }
        assert(rejected_rank_deficient);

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
        } catch (const std::runtime_error&) {
            rejected_non_positive_definite = true;
        }
        assert(rejected_non_positive_definite);
        std::println("[PASS] Cholesky rejects non-positive-definite matrices.");

        bool rejected_non_symmetric = false;
        try {
            Matrix<double> non_symmetric = {{1, 0.2}, {0, 1}};
            static_cast<void>(non_symmetric.cholesky());
        } catch (const std::invalid_argument&) {
            rejected_non_symmetric = true;
        }
        assert(rejected_non_symmetric);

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

        Matrix<int> S1 = {{1, 2}, {3, 4}};
        Matrix<int> S2 = {{5, 6}, {7, 8}};

        assert(S1.multiply_standard(S2) == S1.strassen(S2));
        assert(S1.multiply_standard(S2) == S1.tiled_multiply(S2));

        std::println("[PASS] All multiplication variants yield identical results.");

        Matrix<long long> f = {{1, 1}, {1, 0}};
        assert((f ^ 10)(0, 1) == 55);
        std::println("[PASS] Binary Exponentiation logic correct.");

        test_division();

        std::println("All tests completed.");
    }
}