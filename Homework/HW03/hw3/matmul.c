#define _GNU_SOURCE
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

inline size_t minimum(size_t a, size_t b) {
  return a < b ? a : b;
}

// Naive CPU matrix multiplication
void matmul_singlethread(float *A, float *B, float *C, size_t M, size_t N, size_t K) {
  const size_t b = 128;

  for (size_t i_base = 0, i_bound; i_base < M; i_base = i_bound) {
    i_bound = minimum(i_base + b, M);

    for (size_t k_base = 0, k_bound; k_base < K; k_base = k_bound) {
      k_bound = minimum(k_base + b, K);

      for (size_t j_base = 0, j_bound; j_base < N; j_base = j_bound) {
	j_bound = minimum(j_base + b, N);

        for (size_t i = i_base, iN = i * N, iK = i * K; i < i_bound; ++i) {
          for (size_t k = k_base, kN = k * N; k < k_bound; ++k) {
            __m512 vec_a = _mm512_set1_ps(A[iK + k]);

            for (size_t j = j_base; j + 15 < j_bound; j = j + 16) {
              __m512 vec_b = _mm512_loadu_ps(&B[kN + j]);
              __m512 vec_c = _mm512_loadu_ps(&C[iN + j]);
              __m512 vec_d = _mm512_fmadd_ps(vec_a, vec_b, vec_c);
              _mm512_storeu_ps(&C[iN + j], vec_d);
            }

	    for (size_t j = j_bound - (j_bound & 15); j < j_bound; ++j) {
	      C[iN + j] = C[iN + j] + A[iK + k] * B[kN + j];
            }

	    kN = kN + N;
          }

          iN = iN + N;
          iK = iK + K;
        }

      }
    }
  }
}


void matmul(const float *A, const float *B, float *C, const int M, const int N, const int K, const int num_threads) {
  if (num_threads <= 0) {
    // Naive single-threaded matmul implementation
    matmul_singlethread(A, B, C, M, N, K);
    return;
  }

  // TODO: Implement multi-threaded matmul
  // Set the number of threads to be used
  omp_set_num_threads(num_threads);

  float* Bt = ((float*) aligned_alloc(32, sizeof(float) * N * K));
  
#pragma omp parallel for collapse(2) schedule(guided)
  for (size_t k = 0; k < K; ++k) {
    for (size_t j = 0; j < N; ++j) {
      Bt[j * K + k] = B[k * N + j];
    }
  }

#pragma omp parallel for collapse(2) schedule(guided)
  for (size_t i_base = 0; i_base < M; i_base = i_base + 32) {
    for (size_t j_base = 0; j_base < N; j_base = j_base + 32) {
	const size_t i_bound = minimum(i_base + 32, M);
	const size_t j_bound = minimum(j_base + 32, N);

        for (size_t i = i_base; i < i_bound; ++i) {
          const size_t iN = i * N;
	  const size_t iK = i * K;

          for (size_t j = j_base; j < j_bound; ++j) {
            const size_t jK = j * K;
            __m512 vec_c = _mm512_setzero_ps();

            for (size_t k = 0; k + 15 < K; k = k + 16) {
              __m512 vec_a = _mm512_loadu_ps(&A[iK + k]);
              __m512 vec_b = _mm512_loadu_ps(&Bt[jK + k]);
              vec_c = _mm512_fmadd_ps(vec_a, vec_b, vec_c);
            }

            float sum = _mm512_reduce_add_ps(vec_c);

            for (size_t k = K & (~15); k < K; ++k) {
              sum = sum + A[iK + k] * Bt[jK + k];
            }

	    C[iN + j] = C[iN + j] + sum;
          }
        }

    }
  }
}
