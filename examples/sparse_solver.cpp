#include <Happa/SparseMatrix.hpp>
#include <iostream>
#include <vector>

int main() {
    happa::Matrix<double> dense = {
        {4.0, 1.0, 0.0},
        {1.0, 3.0, 1.0},
        {0.0, 1.0, 2.0}
    };
    happa::SparseMatrix<double> sparse(dense);
    std::vector<double> rhs{6.0, 10.0, 8.0};

    try {
        auto solution = sparse.solve_preconditioned_conjugate_gradient(rhs);
        auto residual = sparse.multiply(solution);
        for (std::size_t i = 0; i < rhs.size(); ++i)
            residual[i] -= rhs[i];

        double residual_norm = 0.0;
        for (const auto value : residual)
            residual_norm = std::hypot(residual_norm, value);
        std::cout << "PCG residual norm: " << residual_norm << '\n';
    } catch (const happa::HappaError& error) {
        std::cerr << "Sparse solve failed: " << error.what() << '\n';
        return 1;
    }
}
