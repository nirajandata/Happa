#!/usr/bin/env sh
set -eu

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
build_dir=${1:-"$repo/build-module"}
compiler=${CXX:-g++}

mkdir -p "$build_dir"
cd "$build_dir"

"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Error.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Matrix.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/AutomaticDifferentiation.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/ReverseDifferentiation.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Vector.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/SparseMatrix.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/IterativeEigen.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Signal.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Ode.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Optimization.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Statistics.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Interpolation.hpp"
"$compiler" -std=c++26 -fmodules-ts -x c++-header \
    -I"$repo/include" -c "$repo/include/Happa/Quadrature.hpp"
"$compiler" -std=c++26 -fmodules-ts -I"$repo/include" \
    -fmodule-only -c "$repo/include/Happa/Happa.cpp"
