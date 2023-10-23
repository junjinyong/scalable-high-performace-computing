#define _GNU_SOURCE
#include "util.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>

#define MAX_THREADS 256

struct thread_arg {
  const float *A;
  const float *B;
  const float *Bt;
  float *C;
  int M;
  int N;
  int K;
  int num_threads;
  int a, b; // range
  int rank; /* id of this thread */
} args[MAX_THREADS];
static pthread_t threads[MAX_THREADS];

inline size_t minimum(size_t a, size_t b) {
  return a < b ? a : b;
}

// Naive CPU matrix multiplication
void matmul_singlethread(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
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

static void *matmul_thread(void* arg) {
  const struct thread_arg* restrict input = (struct thread_arg*) arg;

  const float* restrict A = input -> A;
  const float* restrict B = input -> B;
  float* restrict C = input -> C;
  const size_t M = input -> M;
  const size_t N = input -> N;
  const size_t K = input -> K;

  const size_t a = input -> a;
  const size_t b = input -> b;

  float* Bt = ((float*) aligned_alloc(32, sizeof(float) * (b - a) * K)) - a * K;

  for (size_t k = 0; k < K; ++k) {
    const size_t kN = k * N;
    for (size_t j = a, jK = a * K; j < b; ++j, jK = jK + K) {
      Bt[jK + k] = B[kN + j];
    }
  }

  for (size_t i_base = 0, i_bound; i_base < M; i_base = i_bound) {
    i_bound = minimum(i_base + 32, M);

    for (size_t j_base = a, j_bound; j_base < b; j_base = j_bound) {
      j_bound = minimum(j_base + 32, b);

      for (size_t k_base = 0, k_bound; k_base < K; k_base = k_bound) {
        k_bound = minimum(k_base + 64, K);

        for (size_t i = i_base; i < i_bound; ++i) {
          const size_t iN = i * N;
	  const size_t iK = i * K;
          for (size_t j = j_base; j < j_bound; ++j) {
            const size_t jK = j * K;
            __m512 vec_c = _mm512_setzero_ps();

            for (size_t k = k_base; k + 15 < k_bound; k = k + 16) {
              __m512 vec_a = _mm512_loadu_ps(&A[iK + k]);
              __m512 vec_b = _mm512_loadu_ps(&Bt[jK + k]);
              vec_c = _mm512_fmadd_ps(vec_a, vec_b, vec_c);
            }

            float sum = _mm512_reduce_add_ps(vec_c);

            for (size_t k = k_bound & (~15); k < k_bound; ++k) {
              sum = sum + A[iK + k] * Bt[jK + k];
            }

	    C[iN + j] = C[iN + j] + sum;
          }
        }

      }
    }
  }
}
 
void matmul(const float *A, const float *B, float *C, int M, int N, int K, int num_threads) {
  /*
   * TODO: Complete multi-threaded matrix multiplication and remove the matmul_singlethread call
   */ 
  
  if(num_threads <= 0) {
    // Naive single-threaded matmul implementation
    matmul_singlethread(A, B, C, M, N, K);
    return;
  } else if (num_threads > MAX_THREADS) {
    fprintf(stderr, "num_threads must be <= 256\n");
    exit(EXIT_FAILURE);
  }
  
  const int Q = N / num_threads;
  const int R = N - Q * num_threads;

  // Spawn num_thread CPU threads
  int err;
  for (int t = 0, x = 0; t < num_threads; ++t) {
    args[t].A = A, args[t].B = B, args[t].C = C;
    args[t].M = M, args[t].N = N, args[t].K = K;
    args[t].num_threads = num_threads, args[t].rank = t;
    args[t].a = x;
    x = x + Q + (t < R);
    args[t].b = x;
    err = pthread_create(&threads[t], NULL, matmul_thread, (void *)&args[t]);
    if (err) {
      fprintf(stderr, "pthread_create(%d) failed with err %d\n", t, err);
      exit(EXIT_FAILURE);
    }
  }

  // Wait for spawned threads to terminate
  for (int t = 0; t < num_threads; ++t) {
    err = pthread_join(threads[t], NULL);
    if (err) {
      fprintf(stderr, "pthread_join(%d) failed with err %d\n", t, err);
      exit(EXIT_FAILURE);
    }
  }
}
