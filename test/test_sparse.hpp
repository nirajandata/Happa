#pragma once

#include "Happa/SparseMatrix.hpp"
#include <cassert>
#include <cmath>
#include <print>
#include <stdexcept>
#include <vector>

namespace happa::test {

inline void test_sparse_matrix() {
    auto is_near = [](double lhs, double rhs, double tolerance = 1e-9) {
        return std::abs(lhs - rhs) <= tolerance;
    };

    Matrix<double> dense = {
        {4, 1, 0},
        {1, 3, 1},
        {0, 1, 2}
    };
    SparseMatrix<double> sparse(dense);
    assert(sparse.rows == 3 && sparse.cols == 3);
    assert(sparse.nnz() == 7);
    assert(sparse(0, 2) == 0.0);
    assert(sparse(2, 1) == 1.0);
    assert(sparse.to_dense() == dense);

    const auto sparse_sum = sparse + sparse;
    const auto sparse_difference = sparse_sum - sparse;
    const auto sparse_transpose = sparse.transpose();
    const auto sparse_square = sparse * sparse;
    assert(sparse_sum.to_dense() == dense + dense);
    assert(sparse_difference.to_dense() == dense);
    assert(sparse_transpose.to_dense() == dense.transpose());
    assert(sparse_square.to_dense() == dense * dense);

    Matrix<double> rhs_matrix = {{1, 2}, {3, 4}, {5, 6}};
    auto sparse_dense_product = sparse * rhs_matrix;
    auto dense_product = dense * rhs_matrix;
    assert(sparse_dense_product == dense_product);

    const std::vector<double> vector{1, 2, 3};
    const auto product = sparse.multiply(vector);
    assert(is_near(product[0], 6.0));
    assert(is_near(product[1], 10.0));
    assert(is_near(product[2], 8.0));

    std::vector<SparseMatrix<double>::Triplet> entries{
        {0, 1, 2.0},
        {0, 1, -2.0},
        {0, 2, 3.0},
        {1, 2, 4.0}
    };
    SparseMatrix<double> combined(2, 3, std::move(entries));
    assert(combined.nnz() == 2);
    assert(combined(0, 1) == 0.0);
    assert(combined(0, 2) == 3.0);

    const std::vector<double> expected_solution{1, 2, 3};
    const std::vector<double> right_hand_side{6, 10, 8};
    const auto solution = sparse.solve_conjugate_gradient(right_hand_side);
    for (std::size_t i = 0; i < solution.size(); ++i)
        assert(is_near(solution[i], expected_solution[i]));

    const auto preconditioned_solution =
        sparse.solve_preconditioned_conjugate_gradient(right_hand_side);
    for (std::size_t i = 0; i < preconditioned_solution.size(); ++i)
        assert(is_near(preconditioned_solution[i], expected_solution[i]));
    const auto preconditioned_residual =
        sparse.multiply(preconditioned_solution);
    for (std::size_t i = 0; i < preconditioned_residual.size(); ++i)
        assert(is_near(preconditioned_residual[i], right_hand_side[i]));

    const std::vector<double> zero_rhs(3, 0.0);
    const auto zero_solution = sparse.solve_conjugate_gradient(zero_rhs);
    for (const auto value : zero_solution) assert(value == 0.0);

    bool rejected_asymmetric = false;
    try {
        SparseMatrix<double> asymmetric(2, 2, {
            {0, 0, 2.0},
            {0, 1, 1.0},
            {1, 1, 2.0}
        });
        const std::vector<double> b{1, 1};
        static_cast<void>(asymmetric.solve_conjugate_gradient(b));
    } catch (const std::invalid_argument&) {
        rejected_asymmetric = true;
    }
    assert(rejected_asymmetric);

    bool rejected_non_positive_definite = false;
    try {
        SparseMatrix<double> indefinite(2, 2, {
            {0, 0, 1.0},
            {0, 1, 2.0},
            {1, 0, 2.0},
            {1, 1, 1.0}
        });
        const std::vector<double> b{1, 0};
        static_cast<void>(indefinite.solve_conjugate_gradient(b));
        static_cast<void>(indefinite.solve_preconditioned_conjugate_gradient(b));
    } catch (const std::runtime_error&) {
        rejected_non_positive_definite = true;
    }
    assert(rejected_non_positive_definite);

    std::println("[PASS] CSR sparse storage, multiplication and conjugate-gradient solve correct.");
}

}
