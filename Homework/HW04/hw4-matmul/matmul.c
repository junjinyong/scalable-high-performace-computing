#define _GNU_SOURCE
#pragma GCC optimize ("unroll-loops")
#include "util.h"
#include <immintrin.h>
#include <mpi.h>
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>


inline int minimum(int a, int b) {
  return a < b ? a : b;
}

void matmul(float *A, float *B, float *C, int M, int N, int K, int threads_per_process, int mpi_rank, int mpi_world_size) {
  // TODO: FILL_IN_HERE
  omp_set_num_threads(threads_per_process);

  const int count = (M / mpi_world_size) & (~63);
  const int offset = M - count * mpi_world_size;

  MPI_Request request;
  if (mpi_rank == 0) {
    MPI_Iscatter(A + offset * K, count * K, MPI_FLOAT, MPI_IN_PLACE, count * K, MPI_FLOAT, 0, MPI_COMM_WORLD, &request);
  } else {
    MPI_Iscatter(NULL, NULL, NULL, A, count * K, MPI_FLOAT, 0, MPI_COMM_WORLD, &request);
  }

  float *Bt = (float*) aligned_alloc(64, sizeof(float) * N * K);
  if (mpi_rank == 0) {
    #pragma omp parallel for collapse(2)
    for (int kk = 0; kk < K; kk = kk + 64) {
      for (int jj = 0; jj < N; jj = jj + 64) {
        for (int k = kk; k < kk + 64; ++k) {
          for (int j = jj; j < jj + 64; ++j) {
            Bt[j * K + k] = B[k * N + j];
          }
        }
      }
    }
  }
    
  MPI_Wait(&request, MPI_STATUS_IGNORE);
  MPI_Bcast(Bt, N * K, MPI_FLOAT, 0, MPI_COMM_WORLD);

  const int i_max = count + (mpi_rank == 0 ? offset : 0);

  #pragma omp parallel for collapse(2)
  for (int i_base = 0; i_base < i_max; i_base = i_base + 32) {
    for (int j_base = 0; j_base < N; j_base = j_base + 32) {

      for (int i = i_base; i < i_base + 32; i = i + 4) {
        for (int j = j_base; j < j_base + 32; j = j + 4) {
          __m512 vec_x[16] = {};

          vec_x[0] = _mm512_setzero_ps();
          vec_x[1] = _mm512_setzero_ps();
          vec_x[2] = _mm512_setzero_ps();
          vec_x[3] = _mm512_setzero_ps();
          vec_x[4] = _mm512_setzero_ps();
          vec_x[5] = _mm512_setzero_ps();
          vec_x[6] = _mm512_setzero_ps();
          vec_x[7] = _mm512_setzero_ps();
          vec_x[8] = _mm512_setzero_ps();
          vec_x[9] = _mm512_setzero_ps();
          vec_x[10] = _mm512_setzero_ps();
          vec_x[11] = _mm512_setzero_ps();
          vec_x[12] = _mm512_setzero_ps();
          vec_x[13] = _mm512_setzero_ps();
          vec_x[14] = _mm512_setzero_ps();
          vec_x[15] = _mm512_setzero_ps();

          float* p[4];
          float* q[4];

          p[0] = A + i * K;
          p[1] = p[0] + K;
          p[2] = p[1] + K;
          p[3] = p[2] + K;
          q[0] = Bt + j * K;
          q[1] = q[0] + K;
          q[2] = q[1] + K;
          q[3] = q[2] + K;

          for (int k = 0; k < K; k = k + 16) {
            __m512 vec_y[4];
            __m512 vec_z[4];

            vec_y[0] = _mm512_loadu_ps(p[0] + k);
            vec_y[1] = _mm512_loadu_ps(p[1] + k);
            vec_y[2] = _mm512_loadu_ps(p[2] + k);
            vec_y[3] = _mm512_loadu_ps(p[3] + k);
            vec_z[0] = _mm512_loadu_ps(q[0] + k);
            vec_z[1] = _mm512_loadu_ps(q[1] + k);
            vec_z[2] = _mm512_loadu_ps(q[2] + k);
            vec_z[3] = _mm512_loadu_ps(q[3] + k);

            vec_x[0] = _mm512_fmadd_ps(vec_y[0], vec_z[0], vec_x[0]);
            vec_x[1] = _mm512_fmadd_ps(vec_y[0], vec_z[1], vec_x[1]);
            vec_x[2] = _mm512_fmadd_ps(vec_y[0], vec_z[2], vec_x[2]);
            vec_x[3] = _mm512_fmadd_ps(vec_y[0], vec_z[3], vec_x[3]);
            vec_x[4] = _mm512_fmadd_ps(vec_y[1], vec_z[0], vec_x[4]);
            vec_x[5] = _mm512_fmadd_ps(vec_y[1], vec_z[1], vec_x[5]);
            vec_x[6] = _mm512_fmadd_ps(vec_y[1], vec_z[2], vec_x[6]);
            vec_x[7] = _mm512_fmadd_ps(vec_y[1], vec_z[3], vec_x[7]);
            vec_x[8] = _mm512_fmadd_ps(vec_y[2], vec_z[0], vec_x[8]);
            vec_x[9] = _mm512_fmadd_ps(vec_y[2], vec_z[1], vec_x[9]);
            vec_x[10] = _mm512_fmadd_ps(vec_y[2], vec_z[2], vec_x[10]);
            vec_x[11] = _mm512_fmadd_ps(vec_y[2], vec_z[3], vec_x[11]);
            vec_x[12] = _mm512_fmadd_ps(vec_y[3], vec_z[0], vec_x[12]);
            vec_x[13] = _mm512_fmadd_ps(vec_y[3], vec_z[1], vec_x[13]);
            vec_x[14] = _mm512_fmadd_ps(vec_y[3], vec_z[2], vec_x[14]);
            vec_x[15] = _mm512_fmadd_ps(vec_y[3], vec_z[3], vec_x[15]);
          }

          C[(i + 0) * N + (j + 0)] = _mm512_reduce_add_ps(vec_x[0]);
          C[(i + 0) * N + (j + 1)] = _mm512_reduce_add_ps(vec_x[1]);
          C[(i + 0) * N + (j + 2)] = _mm512_reduce_add_ps(vec_x[2]);
          C[(i + 0) * N + (j + 3)] = _mm512_reduce_add_ps(vec_x[3]);
          C[(i + 1) * N + (j + 0)] = _mm512_reduce_add_ps(vec_x[4]);
          C[(i + 1) * N + (j + 1)] = _mm512_reduce_add_ps(vec_x[5]);
          C[(i + 1) * N + (j + 2)] = _mm512_reduce_add_ps(vec_x[6]);
          C[(i + 1) * N + (j + 3)] = _mm512_reduce_add_ps(vec_x[7]);
          C[(i + 2) * N + (j + 0)] = _mm512_reduce_add_ps(vec_x[8]);
          C[(i + 2) * N + (j + 1)] = _mm512_reduce_add_ps(vec_x[9]);
          C[(i + 2) * N + (j + 2)] = _mm512_reduce_add_ps(vec_x[10]);
          C[(i + 2) * N + (j + 3)] = _mm512_reduce_add_ps(vec_x[11]);
          C[(i + 3) * N + (j + 0)] = _mm512_reduce_add_ps(vec_x[12]);
          C[(i + 3) * N + (j + 1)] = _mm512_reduce_add_ps(vec_x[13]);
          C[(i + 3) * N + (j + 2)] = _mm512_reduce_add_ps(vec_x[14]);
          C[(i + 3) * N + (j + 3)] = _mm512_reduce_add_ps(vec_x[15]);
        }
      }
    }
  } 

  if (mpi_rank == 0) {
    MPI_Gather(MPI_IN_PLACE, count * N, MPI_FLOAT, C + offset * N, count * N, MPI_FLOAT, 0, MPI_COMM_WORLD);
  } else {
    MPI_Gather(C, count * N, MPI_FLOAT, NULL, NULL, NULL, 0, MPI_COMM_WORLD);
  }
}
