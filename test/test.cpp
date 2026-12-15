#include <iostream>
#include "test_automatic_differentiation.hpp"
#include "test_matrix.hpp"
#include "test_ode.hpp"
#include "test_optimization.hpp"
#include "test_sparse.hpp"
#include "test_signal.hpp"
#include "test_statistics.hpp"
#include "test_vector.hpp"
#include "test_interpolation.hpp"
#include "test_quadrature.hpp"

int main() {
    happa::test::run_all_tests(); //for matrix
    happa::test::test_automatic_differentiation();
    happa::test::test_ode_solver();
    happa::test::test_optimization();
    happa::test::test_sparse_matrix();
    happa::test::test_signal_processing();
    happa::test::test_statistics();
    happa::test::test_interpolation();
    happa::test::test_quadrature();
    test_vector(); //vector test
}
