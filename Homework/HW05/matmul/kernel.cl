__kernel void multiply(__global float* A, __global float* B, __global float* C) {
  // TODO: FILL_IN_HERE
  // Thread identifiers
  const unsigned int x = 64 * get_group_id(0);
  const unsigned int y = 64 * get_group_id(1);
  const unsigned int z = get_local_size(0) * get_local_id(0) + get_local_id(1);

  // Local memory for storing submatrices of B
  __local float b[32][65];

  // Array to store intermediate values
  __private float c[2][64] = {0.0f, };

  // Loop over tiles
  for (unsigned int t = 0; t < 4096; t = t + 32) {
    // Array to store submatrices of A
    __private float a[2][32];

    // Load data from global memory to local memory
    #pragma unroll
    for (unsigned int i = 0; i < 4; ++i) {
      const float16 data1 = vload16(i, &B[(t + z) * 4096 + y]);
      vstore16(data1, i, &b[z][0]);
    }

    // Synchronize to make sure all data is loaded into local memory
    barrier(CLK_LOCAL_MEM_FENCE);

    // Load data from global memory to private memory
    #pragma unroll
    for (unsigned int i = 0; i < 2; ++i) {
      #pragma unroll
      for (unsigned int j = 0; j < 2; ++j) {
        const float16 data5 = vload16(j, &A[(x + z + 32 * i) * 4096 + t]);
	vstore16(data5, j, &a[i][0]);
      }
    }

    // Perform matrix multiplication on the current tile
    #pragma unroll
    for (unsigned int i = 0; i < 32; ++i) {
      #pragma unroll
      for (unsigned int j = 0; j < 64; ++j) {
        c[0][j] = mad(a[0][i], b[i][j], c[0][j]);
        c[1][j] = mad(a[1][i], b[i][j], c[1][j]);
      }
    }
  }

  // Store the final result in global memory
  #pragma unroll
  for (unsigned int i = 0; i < 2; ++i) {
    #pragma unroll
    for (unsigned int j = 0; j < 4; ++j) {
      const float16 data9 = vload16(j, &c[i][0]);
      vstore16(data9, j, &C[(x + z + 32 * i) * 4096 + y]);
    }
  }
}

