#include "matmul.h"
#include "util.h"

#include <cuda_runtime.h>
#include <mpi.h>

#include <assert.h>


//
#define CHECK_CUDA(call) do { cudaError_t status_ = call; if (status_ != cudaSuccess) { fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); exit(EXIT_FAILURE); }} while (0)

typedef struct {
  float4 v1;
  float4 v2;
} vector8;

typedef union {
  vector8 f8;
  float f[8];
} float8;

typedef struct {
  float8 v1;
  float8 v2;
} vector16;

typedef union {
  vector16 f16;
  float f[16];
} float16;


//
static int mpi_rank, mpi_world_size;
static int ngpu;
static cudaStream_t streams[4][4];
static float* A_gpu[4][16];
static float* B_gpu[4];
static float* C_gpu[4][16];


static __global__ void multiply(float* A, float* B, float* C) {
  const uint x = 128 * blockIdx.x;
  const uint y = 128 * blockIdx.y;
  const uint z = threadIdx.x; // 128
  const uint thread_id = z % 32; // 32
  const uint warp_id = z / 32; // 4
  const uint warp_row = warp_id / 2; // 2
  const uint warp_col = warp_id % 2; // 2
  const uint xx = thread_id / 8; // 4
  const uint yy = thread_id % 8; // 8
  const uint zz = z / 16;
  const uint ww = z % 16;

  __shared__ float a[8][128];
  __shared__ float b[8][128];

  float cc[16][8] = {0.0};

  for (uint t = 0; t < 4096; t = t + 8) {
    //const float8 temp1 = reinterpret_cast <float8*> (&A[4096 * (x + z) + t])[0];
    /*
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
      //a[i][z] = temp1.f[i];
      a[i][z] = A[4096 * (x + z) + t + i];
    }
    */
    
    const float4 temp1 = reinterpret_cast <float4*> (&A[4096 * (x + z) + t + 0])[0];
    const float4 temp2 = reinterpret_cast <float4*> (&A[4096 * (x + z) + t + 4])[0];
    a[0][z] = temp1.x;
    a[1][z] = temp1.y;
    a[2][z] = temp1.z;
    a[3][z] = temp1.w;
    a[4][z] = temp2.x;
    a[5][z] = temp2.y;
    a[6][z] = temp2.z;
    a[7][z] = temp2.w;
    
    

    //const float8 temp2 = reinterpret_cast <float8*> (&B[4096 * (t + z / 16) + y + 8 * (z % 16)])[0];
    //reinterpret_cast <float8*> (&b[z / 16][8 * (z % 16)])[0] = temp2;
    /*
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
      b[z / 16][8 * (z % 16) + i] = B[4096 * (t + z / 16) + y + 8 * (z % 16) + i];
    }
    */
    
    const float4 temp3 = reinterpret_cast <float4*> (&B[4096 * (t + z / 16) + y + 8 * (z % 16) + 0])[0];
    const float4 temp4 = reinterpret_cast <float4*> (&B[4096 * (t + z / 16) + y + 8 * (z % 16) + 4])[0];
    reinterpret_cast <float4*> (&b[z / 16][8 * (z % 16) + 0])[0] = temp3;
    reinterpret_cast <float4*> (&b[z / 16][8 * (z % 16) + 4])[0] = temp4;
    
    

    __syncthreads();

    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
      float aa[16];
      float bb[8];

      //const float16 temp3 = reinterpret_cast <float16*> (&a[k][64 * warp_row + 16 * xx])[0];
      /*
      #pragma unroll
      for (uint i = 0; i < 16; ++i) {
        aa[i] = a[k][64 * warp_row + 16 * xx + i];
        //aa[i] = temp3.f[i];
      }
      */
      
      const float4 temp5 = reinterpret_cast <float4*> (&a[k][64 * warp_row + 16 * xx + 0])[0];
      const float4 temp6 = reinterpret_cast <float4*> (&a[k][64 * warp_row + 16 * xx + 4])[0];
      const float4 temp7 = reinterpret_cast <float4*> (&a[k][64 * warp_row + 16 * xx + 8])[0];
      const float4 temp8 = reinterpret_cast <float4*> (&a[k][64 * warp_row + 16 * xx + 12])[0];
      aa[0] = temp5.x;aa[1] = temp5.y;aa[2] = temp5.z;aa[3] = temp5.w;
      aa[4] = temp6.x;aa[5] = temp6.y;aa[6] = temp6.z;aa[7] = temp6.w;
      aa[8] = temp7.x;aa[9] = temp7.y;aa[10] = temp7.z;aa[11] = temp7.w;
      aa[12] = temp8.x;aa[13] = temp8.y;aa[14] = temp8.z;aa[15] = temp8.w;
      


      //const float8 temp4 = reinterpret_cast <float8*> (&b[k][64 * warp_col + 8 * yy])[0];
      /*
      #pragma unroll
      for (uint i = 0; i < 8; ++i) {
        bb[i] = b[k][64 * warp_col + 8 * yy + i];
        //bb[i] = temp4.f[i];
      }
      */
      
      const float4 temp9 = reinterpret_cast <float4*> (&b[k][64 * warp_col + 8 * yy + 0])[0];
      const float4 temp10 = reinterpret_cast <float4*> (&b[k][64 * warp_col + 8 * yy + 4])[0];
      bb[0] = temp9.x;
      bb[1] = temp9.y;
      bb[2] = temp9.z;
      bb[3] = temp9.w;
      bb[4] = temp10.x;
      bb[5] = temp10.y;
      bb[6] = temp10.z;
      bb[7] = temp10.w;
      

      #pragma unroll
      for (uint i = 0; i < 16; ++i) {
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
          cc[i][j] = fmaf(aa[i], bb[j], cc[i][j]);
        }
      }
    }

    __syncthreads();
  }


  #pragma unroll
  for (uint i = 0; i < 16; ++i) {
    /*
    float8 temp5;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      temp5.f[i] = cc[i][j];
    }
    reinterpret_cast <float8*> (&C[4096 * (x + 64 * warp_row + 16 * xx + i) + (y + 64 * warp_col + 8 * yy)])[0] = temp5;
    */
    /*
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      C[4096 * (x + 64 * warp_row + 16 * xx + i) + (y + 64 * warp_col + 8 * yy + j)] = cc[i][j];
    }
    */
    
    const float4 temp11 = make_float4(cc[i][0], cc[i][1], cc[i][2], cc[i][3]);
    const float4 temp12 = make_float4(cc[i][4], cc[i][5], cc[i][6], cc[i][7]);
    reinterpret_cast <float4*> (&C[4096 * (x + 64 * warp_row + 16 * xx + i) + (y + 64 * warp_col + 8 * yy + 0)])[0] = temp11;
    reinterpret_cast <float4*> (&C[4096 * (x + 64 * warp_row + 16 * xx + i) + (y + 64 * warp_col + 8 * yy + 4)])[0] = temp12;
    
  }  
}

// M = 65536, N = 4096, K = 4096
void matmul(float *A, float *B, float *C, int M, int N, int K) {
  dim3 gridDim(8U, 32U);
  dim3 blockDim(128U);

  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaSetDevice(i));

    cudaEvent_t event;
    CHECK_CUDA(cudaEventCreate(&event));

    CHECK_CUDA(cudaMemcpyAsync(B_gpu[i], B, 4096 * 4096 * sizeof(float), cudaMemcpyHostToDevice, streams[i][0]));
    CHECK_CUDA(cudaEventRecord(event, streams[i][0]));

    for (int j = 0; j < 16; ++j) {
      CHECK_CUDA(cudaMemcpyAsync(A_gpu[i][j], &A[(16 * i + j) * 1024 * 4096], 1024 * 4096 * sizeof(float), cudaMemcpyHostToDevice, streams[i][j % 4]));
      CHECK_CUDA(cudaGetLastError());

      if (j == 0) {
        CHECK_CUDA(cudaStreamWaitEvent(streams[i][0], event, 0));
      }

      multiply<<<gridDim, blockDim, 0, streams[i][j % 4]>>>(A_gpu[i][j], B_gpu[i], C_gpu[i][j]);
      CHECK_CUDA(cudaGetLastError());

      CHECK_CUDA(cudaMemcpyAsync(&C[(16 * i + j) * 1024 * 4096], C_gpu[i][j], 1024 * 4096 * sizeof(float), cudaMemcpyDeviceToHost, streams[i][j % 4]));
    }
  }

  // Wait for all async jobs to finish
  for (int i = 0; i < ngpu; ++i) {
    cudaSetDevice(i);
    for (int j = 0; j < 4; ++j) {
      cudaStreamSynchronize(streams[i][j]);
    }
  }
}


void matmul_initialize(int M, int N, int K) {
  //
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);
  
  // 
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));

  //
  assert (M == 65536 && N == 4096 && K == 4096);
  assert (mpi_world_size == 1);
  assert (ngpu == 4);

  // 
  printf("[rank %d] Number of devices: %d\n", mpi_rank, ngpu);
  cudaDeviceProp props[4];
  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaGetDeviceProperties(&props[i], i));
    printf("[rank %d] device %d: %s\n", mpi_rank, i, props[i].name);
  }

  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaSetDevice(i));

    for (int j = 0; j < 4; ++j) {
      CHECK_CUDA(cudaStreamCreate(&streams[i][j]));
    }
  }

  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaSetDevice(i));

    CHECK_CUDA(cudaMalloc(&B_gpu[i], 4096 * 4096 * sizeof(float)));

    for (int j = 0; j < 16; ++j) {
      CHECK_CUDA(cudaMalloc(&A_gpu[i][j], 1024 * 4096 * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&C_gpu[i][j], 1024 * 4096 * sizeof(float)));
    }
  }
}


void matmul_finalize() {
  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaSetDevice(i));

    CHECK_CUDA(cudaFree(B_gpu[i]));

    for (int j = 0; j < 16; ++j) {
      CHECK_CUDA(cudaFree(A_gpu[i][j]));
      CHECK_CUDA(cudaFree(C_gpu[i][j]));
    }
    
    for (int j = 0; j < 4; ++j) {
      CHECK_CUDA(cudaStreamDestroy(streams[i][j]));
    }
  }
}
