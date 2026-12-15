#pragma once

#include "Happa/IterativeEigen.hpp"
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

    SparseMatrix<double> nonsymmetric(3, 3, {
        {0, 0, 4.0}, {0, 1, 1.0},
        {1, 0, 2.0}, {1, 1, 3.0}, {1, 2, 1.0},
        {2, 0, 1.0}, {2, 2, 2.0}
    });
    const std::vector<double> nonsymmetric_solution{1, -1, 2};
    const auto nonsymmetric_rhs = nonsymmetric.multiply(nonsymmetric_solution);
    const auto bicgstab_solution =
        nonsymmetric.solve_bicgstab(nonsymmetric_rhs, 1e-10, 100);
    for (std::size_t i = 0; i < bicgstab_solution.size(); ++i)
        assert(is_near(bicgstab_solution[i], nonsymmetric_solution[i]));
    const auto gmres_solution =
        nonsymmetric.solve_gmres(nonsymmetric_rhs, 10, 1e-10, 100);
    for (std::size_t i = 0; i < gmres_solution.size(); ++i)
        assert(is_near(gmres_solution[i], nonsymmetric_solution[i]));

    const auto ilu0 = sparse.factor_ilu0();
    assert(ilu0.factors.size() == sparse.nnz());
    const auto ilu0_solution = ilu0.solve(right_hand_side);
    for (std::size_t i = 0; i < ilu0_solution.size(); ++i)
        assert(std::isfinite(ilu0_solution[i]));
    const auto ic0 = sparse.factor_ic0();
    assert(ic0.factors.size() <= sparse.nnz());
    const auto ic0_solution = ic0.solve(right_hand_side);
    for (std::size_t i = 0; i < ic0_solution.size(); ++i)
        assert(std::isfinite(ic0_solution[i]));
    const auto repeated_ic0_solution = ic0.solve(right_hand_side);
    assert(repeated_ic0_solution == ic0_solution);
    assert(sparse.solve_ilu0(right_hand_side) == ilu0_solution);
    assert(sparse.solve_ic0(right_hand_side) == ic0_solution);

    const SparseMatrix<double> eigen_matrix(4, 4, {
        {0, 0, 4.0}, {0, 1, -1.0},
        {1, 0, -1.0}, {1, 1, 3.0}, {1, 2, -1.0},
        {2, 1, -1.0}, {2, 2, 2.0}, {2, 3, -1.0},
        {3, 2, -1.0}, {3, 3, 1.0}
    });
    const auto dense_eigenvalues = eigen_matrix.to_dense().symmetric_eigen().first;
    const auto lanczos = lanczos_eigenpairs(eigen_matrix, 2, 4, 1e-10);
    assert(lanczos.converged);
    assert(lanczos.eigenvalues.size() == 2);
    assert(is_near(lanczos.eigenvalues[0], dense_eigenvalues[0], 1e-8));
    assert(is_near(lanczos.eigenvalues[1], dense_eigenvalues[1], 1e-8));
    for (std::size_t pair = 0; pair < lanczos.eigenvalues.size(); ++pair) {
        std::vector<double> eigenvector(eigen_matrix.rows);
        for (std::size_t row = 0; row < eigen_matrix.rows; ++row)
            eigenvector[row] = lanczos.eigenvectors(row, pair);
        const auto product = eigen_matrix.multiply(eigenvector);
        auto residual_norm = 0.0;
        for (std::size_t row = 0; row < eigen_matrix.rows; ++row)
            residual_norm = std::hypot(
                residual_norm,
                product[row] - lanczos.eigenvalues[pair] * eigenvector[row]);
        assert(residual_norm < 1e-8);
        assert(is_near(residual_norm, lanczos.residual_norms[pair], 1e-8));
    }

    const SparseMatrix<double> nonsymmetric_eigen_matrix(3, 3, {
        {0, 0, 4.0}, {0, 1, 1.0},
        {1, 1, 2.0}, {1, 2, 1.0},
        {2, 2, 1.0}
    });
    const auto arnoldi =
        arnoldi_eigenpairs(nonsymmetric_eigen_matrix, 1, 3, 1e-9);
    assert(arnoldi.converged);
    assert(arnoldi.eigenvalues.size() == 1);
    assert(is_near(arnoldi.eigenvalues[0].real(), 4.0, 1e-8));
    assert(is_near(arnoldi.eigenvalues[0].imag(), 0.0, 1e-8));
    assert(arnoldi.residual_norms[0] < 1e-8);

    const SparseMatrix<double> rotation(2, 2, {
        {0, 1, -1.0}, {1, 0, 1.0}
    });
    const auto complex_arnoldi = arnoldi_eigenpairs(
        rotation, 2, 2, 1e-9, std::vector<double>{1.0, 0.0});
    assert(complex_arnoldi.converged);
    assert(complex_arnoldi.eigenvalues.size() == 2);
    for (const auto eigenvalue : complex_arnoldi.eigenvalues)
        assert(is_near(std::abs(eigenvalue), 1.0, 1e-8));
    for (const auto residual_norm : complex_arnoldi.residual_norms)
        assert(residual_norm < 1e-8);

    bool rejected_nonsymmetric_lanczos = false;
    try {
        static_cast<void>(lanczos_eigenpairs(
            nonsymmetric_eigen_matrix, 1));
    } catch (const HappaError&) {
        rejected_nonsymmetric_lanczos = true;
    }
    assert(rejected_nonsymmetric_lanczos);

    const auto permutation = sparse.reverse_cuthill_mckee();
    assert(permutation.size() == sparse.rows);
    const auto permuted = sparse.permute(permutation);
    assert(permuted.rows == sparse.rows && permuted.cols == sparse.cols);
    assert(permuted.nnz() == sparse.nnz());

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
    } catch (const std::exception&) {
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
    } catch (const std::exception&) {
        rejected_non_positive_definite = true;
    }
    assert(rejected_non_positive_definite);

    std::vector<SparseMatrix<double>::Triplet> banded_entries;
    constexpr std::size_t banded_size = 1024;
    banded_entries.reserve(banded_size * 3 - 2);
    for (std::size_t i = 0; i < banded_size; ++i) {
        banded_entries.push_back({i, i, 4.0});
        if (i != 0)
            banded_entries.push_back({i, i - 1, -1.0});
        if (i + 1 < banded_size)
            banded_entries.push_back({i, i + 1, -1.0});
    }
    SparseMatrix<double> banded(banded_size, banded_size,
                                std::move(banded_entries));
    const auto banded_ilu = banded.factor_ilu0();
    const auto banded_ic = banded.factor_ic0();
    assert(banded_ilu.factors.size() == banded.nnz());
    assert(banded_ic.factors.size() <= banded.nnz());
    const std::vector<double> banded_rhs(banded_size, 1.0);
    assert(banded_ilu.solve(banded_rhs).size() == banded_size);
    assert(banded_ic.solve(banded_rhs).size() == banded_size);

    std::println("[PASS] CSR sparse storage, multiplication and conjugate-gradient solve correct.");
}

}
 #include "Happa/SparseMatrix.hpp"
