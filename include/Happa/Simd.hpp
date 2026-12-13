#pragma once

#ifndef HAPPA_MODULE_INTERFACE
#include <cstddef>
#include <immintrin.h>
#include <cpuid.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HAPPA_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define HAPPA_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define HAPPA_TARGET_AVX2
#define HAPPA_TARGET_AVX512
#endif

namespace happa::simd {

HAPPA_TARGET_AVX512 inline double dot_avx512(
    const double* lhs,
    const double* rhs,
    std::size_t count
) noexcept {
    __m512d sum = _mm512_setzero_pd();
    std::size_t i = 0;
    for (; i + 8 <= count; i += 8)
        sum = _mm512_fmadd_pd(_mm512_loadu_pd(lhs + i), _mm512_loadu_pd(rhs + i), sum);

    alignas(64) double lanes[8];
    _mm512_store_pd(lanes, sum);
    double result = lanes[0];
    for (std::size_t lane = 1; lane < 8; ++lane)
        result += lanes[lane];
    for (; i < count; ++i)
        result += lhs[i] * rhs[i];
    return result;
}

HAPPA_TARGET_AVX2 inline double dot_avx2(
    const double* lhs,
    const double* rhs,
    std::size_t count
) noexcept {
    __m256d sum = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= count; i += 4)
        sum = _mm256_fmadd_pd(_mm256_loadu_pd(lhs + i), _mm256_loadu_pd(rhs + i), sum);

    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, sum);
    double result = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < count; ++i)
        result += lhs[i] * rhs[i];
    return result;
}

enum class CpuLevel : unsigned char {
    Scalar,
    Avx2,
    Avx512
};

inline CpuLevel cpu_level() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax, ebx, ecx, edx;

    __cpuid(1, eax, ebx, ecx, edx);
    if ((ecx & (1u << 28)) == 0)
        return CpuLevel::Scalar;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if ((ebx & (1u << 16)) != 0)
        return CpuLevel::Avx512;
    if ((ebx & (1u << 5)) != 0)
        return CpuLevel::Avx2;
#endif
    return CpuLevel::Scalar;
}

inline double dot(const double* lhs, const double* rhs, std::size_t count) noexcept {
    static const CpuLevel level = cpu_level();
    if (level == CpuLevel::Avx512)
        return dot_avx512(lhs, rhs, count);
    if (level == CpuLevel::Avx2)
        return dot_avx2(lhs, rhs, count);

    double result = 0.0;
    for (std::size_t i = 0; i < count; ++i)
        result += lhs[i] * rhs[i];
    return result;
}

}
