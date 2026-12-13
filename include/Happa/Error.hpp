#pragma once

#include <stdexcept>

namespace happa {

class HappaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DimensionMismatchError : public HappaError {
public:
    using HappaError::HappaError;
};

class RankDeficientError : public HappaError {
public:
    using HappaError::HappaError;
};

class NotPositiveDefiniteError : public HappaError {
public:
    using HappaError::HappaError;
};

class NonFiniteError : public HappaError {
public:
    using HappaError::HappaError;
};

class ConvergenceError : public HappaError {
public:
    using HappaError::HappaError;
};

class NumericalBreakdownError : public HappaError {
public:
    using HappaError::HappaError;
};

}
