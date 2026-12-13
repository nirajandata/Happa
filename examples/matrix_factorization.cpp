#include <Happa/Matrix.hpp>
#include <iostream>

int main() {
    happa::Matrix<double> A = {
        {12.0, -51.0, 4.0},
        {6.0, 167.0, -68.0},
        {-4.0, 24.0, -41.0}
    };

    auto [Q, R] = A.qr();
    auto reconstructed = Q * R;

    std::cout << "QR residual Frobenius norm: "
              << (reconstructed - A).norm_frobenius()
              << '\n';

    happa::Matrix<double> SPD = {
        {4.0, 12.0, -16.0},
        {12.0, 37.0, -43.0},
        {-16.0, -43.0, 98.0}
    };
    auto L = SPD.cholesky();
    auto residual = L * L.transpose() - SPD;
    std::cout << "Cholesky residual Frobenius norm: "
              << residual.norm_frobenius()
              << '\n';
}
