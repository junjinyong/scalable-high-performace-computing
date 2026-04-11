#include <math.h>
#include <mpi.h>
#include <cassert>
#include <cuda_runtime.h>
#include <omp.h>

#include "classifier.h"
#include "util.h"

#define NUM_SM 72

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

#define NGPU 4
const int NUM_PER_NODE_LIST[4] = {2048, 2048, 2048, 2048};
#define BATCH_SIZE 128
static int mpi_rank;
static int mpi_world_size;
static cudaStream_t streams[NGPU], streams_h2d[NGPU], streams_d2h[NGPU];
static int num_input_per_device, num_input_per_node, num_serialization;
static cudaEvent_t *memSyncEvent[NGPU];

// Multi-dimensional matrix containing fp32 elements
struct Tensor {
  Tensor(std::vector<int> shape_, cudaStream_t stream_);
  Tensor(std::vector<int> shape_, float *buf_, cudaStream_t stream_);
  Tensor(std::vector<int> shape_, float *buf_g_, int offset_, cudaStream_t stream_);
  ~Tensor();
  int num_elem();
  void fill_zeros();
  void to_device();
  void to_host();
  void print();
  int num_single();

  float *buf = nullptr;
  float *buf_g = nullptr;
  cudaStream_t stream;
  int ndim = 0;
  int shape[4];
  bool is_input = false;
};

Tensor::Tensor(std::vector<int> shape_, cudaStream_t stream_) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  stream = stream_;
  int N_ = num_elem();
  buf = (float *) calloc(N_, sizeof(float));
  CHECK_CUDA(cudaMalloc(&buf_g, N_*sizeof(float)));
  CHECK_CUDA(cudaMemset(buf_g, 0, N_*sizeof(float)));
}

Tensor::Tensor(std::vector<int> shape_, float *buf_, cudaStream_t stream_) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  stream = stream_;
  int N_ = num_elem();
  buf = (float *) calloc(N_, sizeof(float));
  for (int n = 0; n < N_; ++n) { buf[n] = buf_[n]; }
  CHECK_CUDA(cudaMalloc(&buf_g, N_*sizeof(float)));
  CHECK_CUDA(cudaMemcpyAsync(buf_g, buf_, N_*sizeof(float), cudaMemcpyHostToDevice, stream));
}

Tensor::Tensor(std::vector<int> shape_, float *buf_g_, int offset_, cudaStream_t stream_) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  stream = stream_;
  int N_ = num_elem();
  buf_g = buf_g_ + offset_;
  is_input = true;
}

Tensor::~Tensor() {
  if (buf != nullptr) free(buf);
  if (buf_g != nullptr && !is_input) CHECK_CUDA(cudaFree(buf_g));
}

int Tensor::num_elem() {
  int sz = 1;
  for (int i = 0; i < ndim; ++i) { sz *= shape[i]; }
  return sz;
}

void Tensor::fill_zeros() {
  int N_ = num_elem();
  for (int n = 0; n < N_; ++n) { buf[n] = 0.0; }
}

void Tensor::to_device() {
  int N_ = num_elem();
  CHECK_CUDA(cudaMemcpyAsync(buf_g, buf, N_*sizeof(float), cudaMemcpyHostToDevice, stream));
}

void Tensor::to_host() {
  int N_ = num_elem();
  CHECK_CUDA(cudaMemcpyAsync(buf, buf_g, N_*sizeof(float), cudaMemcpyDeviceToHost, stream));
}

void Tensor::print() {
  for (int i = 0; i < shape[1]; i++) {
    if (ndim == 3) {
      for (int j = 0; j < shape[2]; j++) {
        printf("%6.2f ", buf[i*shape[2] + j]);
      }
      printf("\n");
    } else if (ndim = 2 && shape[0] != 1) {
      for (int j = 0; j < shape[0]; j++) {
        printf("%6.2f ", buf[i*shape[1] + j]);
      }
      printf("\n");
    } else {
      printf("%6.2f ", buf[i]);
    }
  }
}

int Tensor::num_single() {
  int sz = 1;
  for (int i = 1; i < ndim; ++i) { sz *= shape[i]; }
  return sz;
}

// Parameters
Tensor *w_conv1[NGPU], *w_conv2[NGPU], *w_conv3[NGPU], *w_conv4[NGPU], *w_conv5[NGPU], *w_conv6[NGPU], *b_conv1[NGPU],
    *b_conv2[NGPU], *b_conv3[NGPU], *b_conv4[NGPU], *b_conv5[NGPU], *b_conv6[NGPU], *w_fc1[NGPU], *w_fc2[NGPU], *w_fc3[NGPU],
    *b_fc1[NGPU], *b_fc2[NGPU], *b_fc3[NGPU], *gamma_conv1[NGPU], *beta_conv1[NGPU], *gamma_conv6[NGPU], *beta_conv6[NGPU];

// Activations
Tensor *a_conv1[NGPU], *a_layernorm1[NGPU], *a_pool1[NGPU];
Tensor *a_conv2[NGPU], *a_pool2[NGPU];
Tensor *a_conv3[NGPU];
Tensor *a_conv4[NGPU];
Tensor *a_conv5[NGPU];
Tensor *a_conv6[NGPU], *a_layernorm6[NGPU], *a_pool6[NGPU];
Tensor *a_linear1[NGPU];
Tensor *a_linear2[NGPU];
Tensor *a_linear3[NGPU];

// In/out buffers
float *input_buffer_g[NGPU], *output_buffer_g[NGPU];
float *input_buffer, *output_buffer, *input_buffer_preheat, *output_buffer_preheat;
Tensor ***input_tensor;

// Intermediate values
float *s_layernorm1[NGPU], *s_layernorm6[NGPU];

// Operations
void conv1d_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, int stride, int padding, int dilation, bool has_bias, int kernel_sel, uint block_row, uint block_col, uint vec_size, bool is_relu, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host);
void maxpool1d_g(Tensor **input, Tensor **output, int kernel_size, int stride, uint block_size, uint batch_block_size, int vec_size, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host);
void linear_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, bool has_bias, dim3 blockDim, dim3 gridDim, bool is_relu, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host);
void layernorm_g(Tensor **input, Tensor **gamma, Tensor **beta, Tensor **output, dim3 blockDim, dim3 gridDim, bool is_relu, cudaStream_t *streams, float **buffer, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host);

void save_output_g(Tensor **input, float **output_g, int offset, dim3 blockDim, dim3 gridDim, cudaStream_t *streams, int num_streams);
void matmul_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, bool has_bias, bool is_relu, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host);
void scatter(float *buf, int n, MPI_Request *req_node, MPI_Status *stat_node);
void gather(float *buf, MPI_Status *stat_node);

#define CONV3_ROW 16
#define CONV3_COL 32
#define CONV3_VEC 1

#define CONV1_CPU false
#define LAYR1_CPU false
#define POOL1_CPU false
#define CONV2_CPU false
#define POOL2_CPU false
#define CONV3_CPU false
#define CONV4_CPU false
#define CONV5_CPU false
#define CONV6_CPU false
#define LAYR6_CPU false
#define POOL6_CPU false
#define LINR1_CPU false
#define LINR2_CPU false
#define LINR3_CPU false

void classifier(float *input_, float *output_, int N) {
  if (mpi_rank != 0) {
    input_ = input_buffer;
    output_ = output_buffer;
  }
  // MPI_Scatter(input_, num_input_per_node*VOCAB_SIZE*MAX_LENGTH, MPI_FLOAT, input_, num_input_per_node*VOCAB_SIZE*MAX_LENGTH, MPI_FLOAT, 0, MPI_COMM_WORLD);
  MPI_Request req_node[4];
  MPI_Status stat_node[4];

  // Load input data to the GPU memories
  if (CONV1_CPU) {
    for (int n = 0; n < num_serialization; n++) {
      for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
        input_tensor[n][stream_idx] = new Tensor({BATCH_SIZE, VOCAB_SIZE, MAX_LENGTH}, input_ + stream_idx*num_input_per_device*VOCAB_SIZE*MAX_LENGTH + n*BATCH_SIZE*VOCAB_SIZE*MAX_LENGTH, streams[stream_idx]);
      }
    }
  }

  for (int n = 0; n < num_serialization; n ++) {  // N input sentences
    int num_streams = NGPU;

    if (!CONV1_CPU) {
      scatter(input_, n, req_node, stat_node);
      // #pragma omp parallel for
      for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
        CHECK_CUDA(cudaSetDevice(stream_idx));
        size_t memcpy_size = BATCH_SIZE*VOCAB_SIZE*MAX_LENGTH*sizeof(float);
        float *input_ptr = input_ + (n*BATCH_SIZE*NGPU + stream_idx*BATCH_SIZE)*VOCAB_SIZE*MAX_LENGTH;
        CHECK_CUDA(cudaMemcpyAsync(input_buffer_g[stream_idx] + n*BATCH_SIZE*VOCAB_SIZE*MAX_LENGTH, input_ptr, memcpy_size, cudaMemcpyHostToDevice, streams_h2d[stream_idx]));
        CHECK_CUDA(cudaEventRecord(memSyncEvent[stream_idx][n], streams_h2d[stream_idx]));
        CHECK_CUDA(cudaStreamWaitEvent(streams[stream_idx], memSyncEvent[stream_idx][n]));
      }
    }

    // Conv block 1 : Conv1d + LayerNorm + ReLU + MaxPool1d
    // {BATCH_SIZE, 70, 1014}
    conv1d_g(input_tensor[n], w_conv1, b_conv1, a_conv1, 1, 0, 1, true, 1, 16, 32, 8, false, streams, num_streams, CONV1_CPU, false, CONV1_CPU != LAYR1_CPU);
    // {BATCH_SIZE, 256, 1008}
    uint layernorm_batch_block = 4;
    layernorm_g(a_conv1, gamma_conv1, beta_conv1, a_layernorm1, {128, layernorm_batch_block}, {2016, (BATCH_SIZE + layernorm_batch_block - 1)/layernorm_batch_block}, true, streams, s_layernorm1, num_streams, LAYR1_CPU, CONV1_CPU != LAYR1_CPU, LAYR1_CPU != POOL1_CPU);
    // {BATCH_SIZE, 256, 1008}
    maxpool1d_g(a_layernorm1, a_pool1, 3, 3, 128, 8, 2, streams, num_streams, POOL1_CPU, LAYR1_CPU != POOL1_CPU, POOL1_CPU != CONV2_CPU);
    // {BATCH_SIZE, 256, 336}

    // Conv block 2 : Conv1d + ReLU + MaxPool1d
    conv1d_g(a_pool1, w_conv2, b_conv2, a_conv2, 1, 0, 1, true, 1, 4, 64, 4, true, streams, num_streams, CONV2_CPU, POOL1_CPU != CONV2_CPU, CONV2_CPU != POOL2_CPU);
    // {BATCH_SIZE, 256, 330}
    maxpool1d_g(a_conv2, a_pool2, 3, 3, 128, 4, 2, streams, num_streams, POOL2_CPU, CONV2_CPU != POOL2_CPU, POOL2_CPU != CONV3_CPU);
    // {BATCH_SIZE, 256, 110}

    // Conv block 3 : Conv1d + ReLU
    conv1d_g(a_pool2, w_conv3, b_conv3, a_conv3, 1, 0, 1, true, 1, CONV3_ROW, CONV3_COL, CONV3_VEC, true, streams, num_streams, CONV3_CPU, POOL2_CPU != CONV3_CPU, CONV3_CPU != CONV4_CPU);
    // {BATCH_SIZE, 256, 108}

    // Conv block 4 : Conv1d + ReLU
    conv1d_g(a_conv3, w_conv4, b_conv4, a_conv4, 1, 0, 1, true, 1, CONV3_ROW, CONV3_COL, CONV3_VEC, true, streams, num_streams, CONV4_CPU, CONV3_CPU != CONV4_CPU, CONV4_CPU != CONV5_CPU);
    // {BATCH_SIZE, 256, 106}

    // Conv block 5 : Conv1d + ReLU
    conv1d_g(a_conv4, w_conv5, b_conv5, a_conv5, 1, 0, 1, true, 1, CONV3_ROW, CONV3_COL, CONV3_VEC, true, streams, num_streams, CONV5_CPU, CONV4_CPU != CONV5_CPU, CONV5_CPU != CONV6_CPU);
    // {BATCH_SIZE, 256, 104}

    // Conv block 6 : Conv1d + LayerNorm + ReLU + MaxPool1d
    conv1d_g(a_conv5, w_conv6, b_conv6, a_conv6, 1, 0, 1, true, 1, CONV3_ROW, CONV3_COL, CONV3_VEC, false, streams, num_streams, CONV6_CPU, CONV5_CPU != CONV6_CPU, CONV6_CPU != LAYR6_CPU);
    // {BATCH_SIZE, 256, 102}
    layernorm_batch_block = 4;
    layernorm_g(a_conv6, gamma_conv6, beta_conv6, a_layernorm6, {128, layernorm_batch_block}, {204, (BATCH_SIZE + layernorm_batch_block - 1)/layernorm_batch_block}, true, streams, s_layernorm6, num_streams, LAYR6_CPU, CONV6_CPU != LAYR6_CPU, LAYR6_CPU != POOL6_CPU);
    // {BATCH_SIZE, 256, 102}
    maxpool1d_g(a_layernorm6, a_pool6, 3, 3, 128, 8, 2, streams, num_streams, POOL6_CPU, LAYR6_CPU != POOL6_CPU, POOL6_CPU != LINR1_CPU);
    // {BATCH_SIZE, 8704}

    // FC block 1 : Linear + ReLU
    uint linear_batch_block = 1;
    // linear_g(a_pool6, w_fc1, b_fc1, a_linear1, true, {256, linear_batch_block}, {4, (BATCH_SIZE + linear_batch_block - 1)/linear_batch_block}, true, streams, num_streams, LINR1_CPU, POOL6_CPU != LINR1_CPU, LINR1_CPU != LINR2_CPU);
    matmul_g(a_pool6, w_fc1, b_fc1, a_linear1, true, true, streams, num_streams, LINR1_CPU, POOL6_CPU != LINR1_CPU, LINR1_CPU != LINR2_CPU);
    // {BATCH_SIZE, 1024}

    // FC block 2 : Linear + ReLU
    // linear_batch_block = 8;
    // linear_g(a_linear1, w_fc2, b_fc2, a_linear2, true, {64, linear_batch_block}, {16, (BATCH_SIZE + linear_batch_block - 1)/linear_batch_block}, true, streams, num_streams, LINR2_CPU, LINR1_CPU != LINR2_CPU, LINR2_CPU != LINR3_CPU);
    matmul_g(a_linear1, w_fc2, b_fc2, a_linear2, true, true, streams, num_streams, LINR2_CPU, LINR1_CPU != LINR2_CPU, LINR2_CPU != LINR3_CPU);
    // {BATCH_SIZE, 1024}

    // FC block 3 : Linear
    linear_batch_block = 8;
    linear_g(a_linear2, w_fc3, b_fc3, a_linear3, true, {4, linear_batch_block}, {1, (BATCH_SIZE + linear_batch_block - 1)/linear_batch_block}, false, streams, num_streams, LINR3_CPU, LINR2_CPU != LINR3_CPU, false);
    // {BATCH_SIZE, 4}

    if (LINR3_CPU) {
      for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) a_linear3[stream_idx]->to_device();
    }
    uint save_block_y = 2;
    save_output_g(a_linear3, output_buffer_g, n*BATCH_SIZE, {save_block_y}, {(BATCH_SIZE + save_block_y - 1)/save_block_y}, streams, num_streams);
    // {BATCH_SIZE}

    for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));
      CHECK_CUDA(cudaEventRecord(memSyncEvent[stream_idx][num_serialization + n], streams[stream_idx]));
      CHECK_CUDA(cudaStreamWaitEvent(streams_d2h[stream_idx], memSyncEvent[stream_idx][num_serialization + n]));
      CHECK_CUDA(cudaMemcpyAsync(output_ + n*BATCH_SIZE*NGPU + stream_idx*BATCH_SIZE, output_buffer_g[stream_idx] + n*BATCH_SIZE, BATCH_SIZE*sizeof(float), cudaMemcpyDeviceToHost, streams_d2h[stream_idx]));
    }
    if (mpi_rank == 0) {
      MPI_Wait(&req_node[1], &stat_node[1]);
      MPI_Wait(&req_node[2], &stat_node[2]);
      MPI_Wait(&req_node[3], &stat_node[3]);
    }
    
  }  // end N input sentences loop

  for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  // printf("Node %d: Finished executing for all the inputs\n", mpi_rank);
  gather(output_, stat_node);
  // MPI_Gather(output_, num_input_per_node, MPI_FLOAT, output_, num_input_per_node, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void conv1d(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int padding, int dilation,
            bool has_bias, bool is_relu) {
  int out_channels = weight->shape[0];
  int in_channels = weight->shape[1];
  int kernel_size = weight->shape[2];
  int input_length = input->shape[2];
  int output_length =
      (input->shape[2] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

  for (int batch = 0; batch < BATCH_SIZE; batch++) {
    #pragma omp parallel for
    for (int oc = 0; oc < out_channels; ++oc) {
      for (int ol = 0; ol < output_length; ++ol) {
        float val = 0.0f;
        int offset = ol;
        for (int ic = 0; ic < in_channels; ++ic) {
          for (int ks = 0; ks < kernel_size; ++ks) {
            val += weight->buf[oc * in_channels * kernel_size + ic * kernel_size + ks] *
                  input->buf[in_channels*input_length*batch + ic * input_length + ks + offset];
          }
        }
        if (has_bias) val += bias->buf[oc];
        output->buf[out_channels*output_length*batch + oc * output_length + ol] = (is_relu && val < 0) ? 0 : val;
      }
    }
  }
}

// Kernel 0: Maximize shared memory reuse
// One thread block: 16 x 32 output matrix
// Shared memory: 16 x 70 x 7 weight + 70 x 32 input matrix
// vec_size = 8
static __global__ void conv1d_kernel_0(float *input, float *weight, float *bias, float *output, 
                                       int stride, int padding, int dilation, bool has_bias, 
                                       int out_channels, int in_channels, int kernel_size, int input_length, int output_length,
                                       int vec_size, int s_input_size, int s_weight_size, bool is_relu) {
  extern __shared__ float s_mem[];
  float *s_weight = s_mem;
  float *s_input = &s_mem[s_weight_size];
  const int local_row = threadIdx.y;
  const int local_col = threadIdx.x;
  const int block_row_idx = blockIdx.y;
  const int block_col_idx = blockIdx.x;
  const int block_row_size = blockDim.y;
  const int block_col_size = blockDim.x;
  // const int grid_row_size = gridDim.y;
  const int grid_col_size = gridDim.x;
  const int thread_idx = local_row * block_col_size + local_col;

  // Copy weight tensor to the shared memory
  const int load_iteration = (s_weight_size + (block_row_size * block_col_size) - 1) / (block_row_size * block_col_size);
  for (int load_idx = 0; load_idx < load_iteration; load_idx++) {
    int thread_load_idx = load_idx * (block_row_size * block_col_size) + thread_idx;
    if (thread_load_idx >= s_weight_size) continue;
    s_weight[thread_load_idx] = weight[block_row_idx*s_weight_size + thread_load_idx];
  }
  __syncthreads();

  for (int vec_idx = 0; vec_idx < vec_size; vec_idx++) {
    // Copy input tensor to the shared memory
    const int load_iteration = (s_input_size + (block_row_size * block_col_size) - 1) / (block_row_size * block_col_size);
    for (int load_idx = 0; load_idx < load_iteration; load_idx++) {
      int thread_load_idx = load_idx * (block_row_size * block_col_size) + thread_idx;
      if (thread_load_idx >= s_input_size) continue;
      int thread_load_row = thread_load_idx / (block_col_size + kernel_size);
      int thread_load_col = thread_load_idx % (block_col_size + kernel_size);
      int thread_load_input_col = block_col_size*grid_col_size*vec_idx + block_col_size*block_col_idx + thread_load_col;
      if (thread_load_input_col >= input_length) continue;
      s_input[thread_load_idx] = input[thread_load_row*input_length + thread_load_input_col];
    }
    __syncthreads();

    // Calculation
    float val;
    int output_row = block_row_size * block_row_idx + local_row;
    int output_col = block_col_size*grid_col_size*vec_idx + block_col_size*block_col_idx + local_col;
    if (output_col >= output_length) continue;
    if (has_bias) val = bias[output_row];
    else val = 0.0f;
    for (int ic = 0; ic < in_channels; ic++) {
      for (int ks = 0; ks < kernel_size; ks++) {
        int weight_i = local_row;
        int weight_j = ic;
        int weight_k = ks;
        int input_i = ic;
        int input_j = ks + local_col;
        if (block_col_size*grid_col_size*vec_idx + block_col_size*block_col_idx + input_j >= input_length) continue;
        val += s_weight[weight_i*in_channels*kernel_size + weight_j*kernel_size + weight_k] * s_input[input_i*(block_col_size + kernel_size) + input_j];
      }
    }
    if (is_relu && val < 0.0f) val = 0.0f;
    output[output_row * output_length + output_col] = val;
  }
}

// Kernel 1: Maximize number of threads
// One thread block: 4 x 64 output matrix
// Grid: 64 x 2
// Shared memory: 4 x 256 x 7 weight
// vec_size = 4
static __global__ void conv1d_kernel_1(float *input, float *weight, float *bias, float *output, 
                                       int stride, int padding, int dilation, bool has_bias, 
                                       int out_channels, int in_channels, int kernel_size, int input_length, int output_length,
                                       int vec_size, int s_weight_size, bool is_relu) {
  extern __shared__ float s_weight[];
  const int local_row = threadIdx.y;
  const int local_col = threadIdx.x;
  const int block_row_idx = blockIdx.y;
  const int block_col_idx = blockIdx.x;
  const int block_row_size = blockDim.y;
  const int block_col_size = blockDim.x;
  // const int grid_row_size = gridDim.y;
  const int grid_col_size = gridDim.x;
  const int thread_idx = threadIdx.z*blockDim.x*blockDim.y + local_row * block_col_size + local_col;
  const int block_size = blockDim.x*blockDim.y*blockDim.z;
  const int batch_idx = threadIdx.z + blockDim.z*blockIdx.z;
  if (batch_idx >= BATCH_SIZE) return;

  // Copy weight tensor to the shared memory
  const int load_iteration = (s_weight_size + block_size - 1) / block_size;
  for (int load_idx = 0; load_idx < load_iteration; load_idx++) {
    int thread_load_idx = load_idx * block_size + thread_idx;
    if (thread_load_idx >= s_weight_size) continue;
    s_weight[thread_load_idx] = weight[block_row_idx*s_weight_size + thread_load_idx];
  }
  __syncthreads();

  for (int vec_idx = 0; vec_idx < vec_size; vec_idx++) {
    // Calculation
    float val;
    int output_row = block_row_size * block_row_idx + local_row;
    int output_col = block_col_size*grid_col_size*vec_idx + block_col_size*block_col_idx + local_col;
    if (output_col >= output_length) continue;
    if (has_bias) val = bias[output_row];
    else val = 0.0f;
    for (int ic = 0; ic < in_channels; ic++) {
      for (int ks = 0; ks < kernel_size; ks++) {
        int weight_i = local_row;
        int weight_j = ic;
        int weight_k = ks;
        int input_i = ic;
        int input_j = block_col_size*grid_col_size*vec_idx + block_col_size*block_col_idx + ks + local_col;
        if (input_j >= input_length) continue;
        val += s_weight[weight_i*in_channels*kernel_size + weight_j*kernel_size + weight_k] * input[in_channels*input_length*batch_idx + input_i*input_length + input_j];
      }
    }
    if (is_relu && val < 0.0f) val = 0.0f;
    output[out_channels*output_length*batch_idx + output_row * output_length + output_col] = val;
  }
}

void conv1d_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, 
              int stride, int padding, int dilation, bool has_bias, 
              int kernel_sel, uint block_row, uint block_col, uint vec_size, bool is_relu,
              cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host) {
  
  if (is_cpu) {
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      conv1d(input[stream_idx], weight[stream_idx], bias[stream_idx], output[stream_idx], stride, padding, dilation, has_bias, is_relu);
    }
  } else {
    // #pragma omp parallel for
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));

      if (is_to_device) input[stream_idx]->to_device();

      int out_channels = weight[stream_idx]->shape[0];
      int in_channels = weight[stream_idx]->shape[1];
      int kernel_size = weight[stream_idx]->shape[2];
      int input_length = input[stream_idx]->shape[2];
      int output_length = (input[stream_idx]->shape[2] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

      int s_input_size, s_weight_size;
      size_t s_mem_size;
      dim3 blockDim, gridDim;
      switch (kernel_sel) {
        case 0: // Kernel 0
          s_input_size = in_channels * (block_col + kernel_size);
          s_weight_size = block_row * in_channels * kernel_size;
          s_mem_size = (s_input_size + s_weight_size)*sizeof(float);
          // printf ("shared memory size: %d\n", (s_input_size + s_weight_size)*4);
          blockDim = {block_col, block_row};
          gridDim = {(output_length + block_col * vec_size - 1)/(block_col*vec_size), (out_channels + block_row - 1)/block_row};
          conv1d_kernel_0<<<gridDim, blockDim, s_mem_size, streams[stream_idx]>>>(input[stream_idx]->buf_g, weight[stream_idx]->buf_g, bias[stream_idx]->buf_g, output[stream_idx]->buf_g, 
                                                                    stride, padding, dilation, has_bias, out_channels, in_channels, 
                                                                    kernel_size, input_length, output_length, vec_size, s_input_size, s_weight_size, is_relu);
          break;
        case 1: // Kernel 1
          s_weight_size = block_row * in_channels * kernel_size;
          s_mem_size = s_weight_size*sizeof(float);
          // printf ("shared memory size: %d\n", (s_input_size + s_weight_size)*4);
          uint conv_batch_block = 1024 / block_col / block_row;
          blockDim = {block_col, block_row, conv_batch_block};
          gridDim = {(output_length + block_col * vec_size - 1)/(block_col*vec_size), (out_channels + block_row - 1)/block_row, (BATCH_SIZE + conv_batch_block - 1)/conv_batch_block};
          conv1d_kernel_1<<<gridDim, blockDim, s_mem_size, streams[stream_idx]>>>(input[stream_idx]->buf_g, weight[stream_idx]->buf_g, bias[stream_idx]->buf_g, output[stream_idx]->buf_g, 
                                                                    stride, padding, dilation, has_bias, out_channels, in_channels, 
                                                                    kernel_size, input_length, output_length, vec_size, s_weight_size, is_relu);
          break;
      }
      if (is_to_host) output[stream_idx]->to_host();
    }
  }
}

void maxpool1d(Tensor *input, Tensor *output, int kernel_size, int stride) {
  int IL = input->shape[2];
  int OC, OL;
  if (output->ndim == 2) {
    OC = input->shape[1];
    OL = output->shape[1]/OC;
  } else {
    OC = output->shape[1];
    OL = output->shape[2];
  }
  for (int batch = 0; batch < BATCH_SIZE; batch++) {
    #pragma omp parallel for
    for (int oc = 0; oc < OC; ++oc) {
      for (int ol = 0; ol < OL; ++ol) {
        float mx = -1e99;
        for (int ks = 0; ks < kernel_size; ++ks) {
          float val = input->buf[IL*OC*batch + oc * IL + ks + ol * stride];
          if (val > mx) mx = val;
        }
        output->buf[OC*OL*batch + oc * OL + ol] = mx;
      }
    }
  }
}

// 1D block, 1D grid
// grid size = output_M * output_N / MPOOL_BLK_SIZE / MPOOL_VEC_SIZE
// block size =  MPOOL_BLK_SIZE
static __global__ void maxpool1d_kernel(float *input, float *output, int kernel_size, int stride, int vec_size, int IL, int OC, int OL) {
  const int batch_index = threadIdx.y + blockIdx.y*blockDim.y;
  if (batch_index >= BATCH_SIZE) return;
  for (int vec_idx = 0; vec_idx < vec_size; vec_idx++) {
    int output_idx = threadIdx.x + blockDim.x*vec_idx + vec_size*blockDim.x*blockIdx.x;
    float reg_vec[4];
    for (int ks = 0; ks < kernel_size; ks++) {
      reg_vec[ks] = input[batch_index*IL*OC + output_idx*stride + ks];
    }
    float mx = -1e99;
    for (int ks = 0; ks < kernel_size; ks++) {
      if (reg_vec[ks] > mx) mx = reg_vec[ks];
    }
    output[batch_index*OC*OL + output_idx] = mx;
  }
}

void maxpool1d_g(Tensor **input, Tensor **output, int kernel_size, int stride, uint block_size, uint batch_block_size, int vec_size, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host) {
  if (is_cpu) {
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      maxpool1d(input[stream_idx], output[stream_idx], kernel_size, stride);
    }
  } else {
    // #pragma omp parallel for
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));
      
      if (is_to_device) input[stream_idx]->to_device();
      
      int IL = input[stream_idx]->shape[2];
      int OC, OL;
      if (output[stream_idx]->ndim == 2) {
        OC = input[stream_idx]->shape[1];
        OL = output[stream_idx]->shape[1]/OC;
      } else {
        OC = output[stream_idx]->shape[1];
        OL = output[stream_idx]->shape[2];
      }

      uint grid_size = OC * OL / block_size / vec_size;
      uint batch_grid_size = (BATCH_SIZE + batch_block_size - 1) / batch_block_size;
      maxpool1d_kernel<<<{grid_size, batch_grid_size}, {block_size, batch_block_size}, 0, streams[stream_idx]>>>(input[stream_idx]->buf_g, output[stream_idx]->buf_g, kernel_size, stride, vec_size, IL, OC, OL);
      if (is_to_host) output[stream_idx]->to_host();
    }
  }
}

void linear(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            bool has_bias, bool is_relu) {
  int IC = input->shape[1];
  int OC = output->shape[1];

  for (int batch = 0; batch < BATCH_SIZE; batch++) {
    #pragma omp parallel for
    for (int oc = 0; oc < OC; ++oc) {
      float val = 0.0;
      for (int ic = 0; ic < IC; ++ic) {
        val += input->buf[IC*batch + ic] * weight->buf[oc * IC + ic];
      }
      if (has_bias) val += bias->buf[oc];
      output->buf[OC*batch + oc] = (is_relu && val < 0) ? 0 : val;
    }
  }
}

// 1D block, 1D grid, grid size = output (temporal)
static __global__ void linear_kernel(float *input, float *weight, float *bias, float *output, bool has_bias, int input_N, int output_N, bool is_relu) {
  extern __shared__ float s_mem[];
  const int batch_idx = threadIdx.y + blockDim.y*blockIdx.y;
  if (batch_idx >= BATCH_SIZE) return;
  // Load the shared memory with the input array
  const int num_load = (input_N + blockDim.x - 1)/blockDim.x;
  for (int load_idx = 0; load_idx < num_load; load_idx++) {
    int thread_load_idx = load_idx*blockDim.x + threadIdx.x;
    if (thread_load_idx >= input_N) continue;
    s_mem[input_N*threadIdx.y + thread_load_idx] = input[input_N*batch_idx + thread_load_idx];
  }

  const int output_idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (output_idx >= output_N) return;

  __syncthreads();

  float val;
  if (has_bias) val = bias[output_idx];
  else val = 0.0f;
  for (int ic = 0; ic < input_N; ic++) {
    val += s_mem[input_N*threadIdx.y + ic] * weight[output_idx*input_N + ic];
  }
  if (is_relu && val < 0.0f) val = 0.0f;
  output[output_N*batch_idx + output_idx] = val;
}

#define BLK_SIZE_M 64
#define BLK_SIZE_N 64
#define BLK_SIZE_K 64
#define VEC_ROW_SIZE 1
#define VEC_COL_SIZE 4
#define BLK_VEC_ROW_SIZE BLK_SIZE_M/VEC_ROW_SIZE
#define BLK_VEC_COL_SIZE BLK_SIZE_N/VEC_COL_SIZE
#define LOAD_STEP_A BLK_VEC_ROW_SIZE*BLK_VEC_COL_SIZE/BLK_SIZE_K
#define LOAD_STEP_B BLK_VEC_ROW_SIZE/VEC_COL_SIZE

static __global__ void matmul_kernel(float *A, float *B, float *C, float *bias, int M, int N, int K, bool has_bias, bool is_relu) {
  extern __shared__ float s_mem[];
  float *A_local_mat = s_mem;
  float *B_local_mat = s_mem + BLK_SIZE_M*BLK_SIZE_K;
  
  const int global_row = BLK_SIZE_M * blockIdx.y + threadIdx.y;
  const int global_col = BLK_SIZE_N * blockIdx.x + threadIdx.x;
  const int num_tile_in_k = K/BLK_SIZE_K;
  if (global_row >= M || global_col >= N) return;

  const int load_A_local_row = (threadIdx.y*BLK_VEC_COL_SIZE + threadIdx.x) / BLK_SIZE_K;
  const int load_A_local_col = (threadIdx.y*BLK_VEC_COL_SIZE + threadIdx.x) % BLK_SIZE_K;
  const int load_A_global_row = BLK_SIZE_M * blockIdx.y + load_A_local_row;

  const int load_B_local_row = (threadIdx.y*BLK_VEC_COL_SIZE + threadIdx.x) / BLK_SIZE_N;
  const int load_B_local_col = (threadIdx.y*BLK_VEC_COL_SIZE + threadIdx.x) % BLK_SIZE_N;
  const int load_B_global_col = BLK_SIZE_N * blockIdx.x + load_B_local_col;
  
  float reg_vec[VEC_ROW_SIZE*VEC_COL_SIZE] = {0.0};

  for (int tile_idx = 0; tile_idx < num_tile_in_k; tile_idx++) {
    for (int load_A_idx = 0; load_A_idx < BLK_SIZE_M; load_A_idx += LOAD_STEP_A) {
      A_local_mat[(load_A_local_row + load_A_idx)*BLK_SIZE_K + load_A_local_col] = A[K*(load_A_global_row + load_A_idx) + tile_idx*BLK_SIZE_K + load_A_local_col];
    }
    for (int load_B_idx = 0; load_B_idx < BLK_SIZE_K; load_B_idx += LOAD_STEP_B) {
      B_local_mat[(load_B_local_row + load_B_idx)*BLK_SIZE_N +load_B_local_col] = B[K*load_B_global_col + tile_idx*BLK_SIZE_K + load_B_local_row + load_B_idx];
    }
    __syncthreads();

    for (int k = 0; k < BLK_SIZE_K; k++) {
      for (int reg_i = 0; reg_i < VEC_ROW_SIZE; reg_i++) {
        for (int reg_j = 0; reg_j < VEC_COL_SIZE; reg_j++) {
          reg_vec[reg_i*VEC_COL_SIZE + reg_j] += A_local_mat[(reg_i*BLK_VEC_ROW_SIZE + threadIdx.y)*BLK_SIZE_K + k] * B_local_mat[k*BLK_SIZE_N + reg_j*BLK_VEC_COL_SIZE + threadIdx.x];
        }
      }
    }
    __syncthreads();
  }

  for (int reg_i = 0; reg_i < VEC_ROW_SIZE; reg_i++) {
    for (int reg_j = 0; reg_j < VEC_COL_SIZE; reg_j++) {
      float val;
      if (has_bias) val = reg_vec[reg_i*VEC_COL_SIZE + reg_j] + bias[global_col + reg_j*BLK_VEC_COL_SIZE];
      else val = reg_vec[reg_i*VEC_COL_SIZE + reg_j];
      if (is_relu && val < 0.0f) val = 0.0f;
      C[N*(global_row + reg_i*BLK_VEC_ROW_SIZE) + global_col + reg_j*BLK_VEC_COL_SIZE] = val;
    }
  }
}

void linear_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, bool has_bias, dim3 blockDim, dim3 gridDim, bool is_relu, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host) {
  if (is_cpu) {
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      linear(input[stream_idx], weight[stream_idx], bias[stream_idx], output[stream_idx], has_bias, is_relu);
    }
  } else {
    // #pragma omp parallel for
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));
      if (is_to_device) input[stream_idx]->to_device();
      int input_N = input[stream_idx]->num_single();
      int output_N = output[stream_idx]->num_single();
      linear_kernel<<<gridDim, blockDim, input_N*blockDim.y*sizeof(float), streams[stream_idx]>>>(input[stream_idx]->buf_g, weight[stream_idx]->buf_g, bias[stream_idx]->buf_g, output[stream_idx]->buf_g, has_bias, input_N, output_N, is_relu);
      if (is_to_host) output[stream_idx]->to_host();
    }
  }
}

void matmul_g(Tensor **input, Tensor **weight, Tensor **bias, Tensor **output, bool has_bias, bool is_relu, cudaStream_t *streams, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host) {
  if (is_cpu) {
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      linear(input[stream_idx], weight[stream_idx], bias[stream_idx], output[stream_idx], has_bias, is_relu);
    }
  } else {
    // #pragma omp parallel for
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));
      if (is_to_device) input[stream_idx]->to_device();
      int M = BATCH_SIZE;
      int N = output[stream_idx]->num_single();
      int K = input[stream_idx]->num_single();
      dim3 blockDim(BLK_VEC_COL_SIZE, BLK_VEC_ROW_SIZE);
      dim3 gridDim((N + BLK_SIZE_N - 1) / BLK_SIZE_N, (M + BLK_SIZE_M - 1) / BLK_SIZE_M);
      size_t s_mem_size = (BLK_SIZE_M*BLK_SIZE_K + BLK_SIZE_K*BLK_SIZE_N)*sizeof(float);
      matmul_kernel<<<gridDim, blockDim, s_mem_size, streams[stream_idx]>>>(input[stream_idx]->buf_g, weight[stream_idx]->buf_g, output[stream_idx]->buf_g, bias[stream_idx]->buf_g, M, N, K, has_bias, is_relu);
      if (is_to_host) output[stream_idx]->to_host();
    }
  }
}

void layernorm(Tensor *input, Tensor *gamma, Tensor *beta, Tensor *output, bool is_relu) {
  int NS = input->num_single();
  for (int batch = 0; batch < BATCH_SIZE; batch++) {
    // E[X], E[X^2]
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < NS; ++i) {
        sum1 += input->buf[batch*NS + i];
        sum2 += input->buf[batch*NS + i] * input->buf[batch*NS + i];
    }
    float mean1 = sum1 / (float)NS;
    float mean2 = sum2 / (float)NS;

    // V[X]
    float var = mean2 - mean1 * mean1; 

    // Normalization
    #pragma omp parallel for
    for (int i = 0; i < NS; ++i) {
      float val = (input->buf[batch*NS + i] - mean1) / sqrtf(var + 1e-5) * gamma->buf[i] + beta->buf[i];
      output->buf[output->num_single()*batch + i] = (is_relu && val < 0) ? 0 : val;
    }
  }
}

#define REDUCE_SIZE 8192 // 256 * 16 * 2
// Block size: 1024 (8192 / 8)
static __global__ void reduction_kernel_l1(float *input, float *output, int N, int l2_reduction_size) {
  __shared__ float s_mem[REDUCE_SIZE];
  input += blockIdx.y*N;
  output += blockIdx.y*l2_reduction_size*2;
  // Load data to the shared memory
  for (int load_idx = 0; load_idx < 4; load_idx++) {
    int thread_load_idx = threadIdx.x + blockDim.x*load_idx + (REDUCE_SIZE/2)*blockIdx.x;
    float value;
    if (thread_load_idx >= N) value = 0.0f;
    else value = input[thread_load_idx];
    int thread_smem_idx = (threadIdx.x + blockDim.x*load_idx)*2;
    s_mem[thread_smem_idx] = value;
    s_mem[thread_smem_idx + 1] = value * value;
  }
  __syncthreads();

  // Sum reduction in the shared memory
  int num_elem = REDUCE_SIZE/2;
  const int reduce_idx = threadIdx.x * 2;

  while (num_elem > blockDim.x * 2) {
    int num_iter = num_elem / (blockDim.x * 2);
    for (int iter = 0; iter < num_iter; iter++) {
      int iter_reduce_idx = iter * (blockDim.x * 2) + reduce_idx;
      if (iter_reduce_idx < num_elem) {
        s_mem[iter_reduce_idx] = s_mem[iter_reduce_idx] + s_mem[iter_reduce_idx + num_elem];
        s_mem[iter_reduce_idx + 1] = s_mem[iter_reduce_idx + 1] + s_mem[iter_reduce_idx + num_elem + 1];
      }
    }
    num_elem /= 2;
    __syncthreads();
  }

  while (num_elem > 1) {
    if (reduce_idx < num_elem) {
      s_mem[reduce_idx] = s_mem[reduce_idx] + s_mem[reduce_idx + num_elem];
      s_mem[reduce_idx + 1] = s_mem[reduce_idx + 1] + s_mem[reduce_idx + num_elem + 1];
    }
    num_elem /= 2;
    __syncthreads();
  }

  // Save result to the global memory
  if (threadIdx.x == 0) {
    output[blockIdx.x*2] = s_mem[0];
    output[blockIdx.x*2 + 1] = s_mem[1];
  }
}

// Block size: (Smallest power of 2 greater than N)/2
// Shared memory size: (Smallest power of 2 greater than N)*2
static __global__ void reduction_kernel_l2(float *input, float *output, int N, int l2_reduction_size) {
  extern __shared__ float s_mem[];
  input += blockIdx.y*2*l2_reduction_size;
  output += blockIdx.y*2*l2_reduction_size;
  float *s_mem_batch = s_mem;
  // Load data to the shared memory
  for (int load_idx = 0; load_idx < 4; load_idx++) {
    int thread_load_idx = threadIdx.x + blockDim.x*load_idx;
    if (thread_load_idx >= N * 2) s_mem_batch[thread_load_idx] = 0.0f;
    else s_mem_batch[thread_load_idx] = input[thread_load_idx];
  }
  __syncthreads();

  // Sum reduction in the shared memory
  int num_elem = blockDim.x * 2;
  const int reduce_idx = threadIdx.x * 2;
  while (num_elem > 1) {
    if (reduce_idx < num_elem) {
      s_mem_batch[reduce_idx] = s_mem_batch[reduce_idx] + s_mem_batch[reduce_idx + num_elem];
      s_mem_batch[reduce_idx + 1] = s_mem_batch[reduce_idx + 1] + s_mem_batch[reduce_idx + num_elem + 1];
    }
    num_elem /= 2;
    __syncthreads();
  }

  // Save result to the global memory
  if (threadIdx.x == 0) {
    output[blockIdx.x*2] = s_mem_batch[0];
    output[blockIdx.x*2 + 1] = s_mem_batch[1];
  }
}


static __global__ void layernorm_kernel(float *input, float *gamma, float *beta, float *output, float *sum, float *sum_sq, int N, int l2_reduction_size, bool is_relu) {

  const int batch_idx = threadIdx.y + blockDim.y*blockIdx.y;
  if (batch_idx >= BATCH_SIZE) return;

  float mean1 = *(sum + batch_idx*2*l2_reduction_size) / (float)N;
  float mean2 = *(sum_sq + batch_idx*2*l2_reduction_size) / (float)N;
  float var = mean2 - mean1 * mean1;
  float std = sqrtf(var + 1e-5);
  
  int global_idx = blockDim.x*blockIdx.x + threadIdx.x;
  if (global_idx >= N) return;
  // if (batch_idx == 0 && global_idx == 0) printf("mean1: %f, std: %f\n", mean1, std);
  float val = (input[batch_idx*N + global_idx] - mean1) / std * gamma[global_idx] + beta[global_idx];
  if (is_relu && val < 0.0f) val = 0.0f;
  output[batch_idx*N + global_idx] = val;
}

void layernorm_g(Tensor **input, Tensor **gamma, Tensor **beta, Tensor **output, dim3 blockDim, dim3 gridDim, bool is_relu, cudaStream_t *streams, float **buffer, int num_streams, bool is_cpu, bool is_to_device, bool is_to_host) {
  if (is_cpu) {
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      layernorm(input[stream_idx], gamma[stream_idx], beta[stream_idx], output[stream_idx], is_relu);
    }
  } else {
    // #pragma omp parallel for
    for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
      CHECK_CUDA(cudaSetDevice(stream_idx));
      if (is_to_device) input[stream_idx]->to_device();

      int N = input[stream_idx]->num_single();
      int l2_N = (N + REDUCE_SIZE/2 - 1)/(REDUCE_SIZE/2);
      dim3 reduction_blockDim(REDUCE_SIZE/8); // pair(/2), reduce(/2)
      dim3 reduction_gridDim(l2_N, BATCH_SIZE);

      int l2_reduction_size = 4;
      while (l2_N > l2_reduction_size) l2_reduction_size *= 2;
      dim3 l2_reduction_blockDim(l2_reduction_size / 2);
      size_t l2_smem_size = l2_reduction_size*2*sizeof(float);

      // printf ("N: %d, l2_N: %d, reduction_blockDim: (%d), reduction_gridDim: (%d, %d),\n l2_reduction_size: %d, l2_num_grid: %d, l2_num_batch_block: %d,\n l2_reduction_blockDim: (%d, %d), l2_reduction_griddim: (%d, %d), l2_smem_size: %d\n\n", N, l2_N, REDUCE_SIZE/8, l2_N, BATCH_SIZE, l2_reduction_size, l2_num_grid, l2_num_batch_block, l2_reduction_size/2, l2_num_batch_block, 1, l2_num_grid, l2_smem_size);

      reduction_kernel_l1<<<reduction_gridDim, reduction_blockDim, 0, streams[stream_idx]>>>(input[stream_idx]->buf_g, buffer[stream_idx], N, l2_reduction_size);
      reduction_kernel_l2<<<{1, BATCH_SIZE}, l2_reduction_blockDim, l2_smem_size, streams[stream_idx]>>>(buffer[stream_idx], buffer[stream_idx], l2_N, l2_reduction_size);
      
      layernorm_kernel<<<gridDim, blockDim, 0, streams[stream_idx]>>>(input[stream_idx]->buf_g, gamma[stream_idx]->buf_g, beta[stream_idx]->buf_g, output[stream_idx]->buf_g, buffer[stream_idx], &buffer[stream_idx][1], N, l2_reduction_size, is_relu);
      
      if (is_to_host) output[stream_idx]->to_host();
    }
  }
}

// Block dim: 4, Grid dim: 1
static __global__ void save_output_kernel(float *input, float *output) {
  int global_idx = threadIdx.x + blockDim.x*blockIdx.x;
  if (global_idx >= BATCH_SIZE) return;
  float max_val = -1e99f;
  int max_idx = 0;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    float val = input[4*global_idx + i];
    if (val > max_val) {
      max_val = val;
      max_idx = i;
    }
  }
  output[global_idx] = max_idx;
}

void save_output_g(Tensor **input, float **output_g, int offset, dim3 blockDim, dim3 gridDim, cudaStream_t *streams, int num_streams) {
  // #pragma omp parallel for
  for (int stream_idx = 0; stream_idx < num_streams; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    save_output_kernel<<<gridDim, blockDim, 0, streams[stream_idx]>>>(input[stream_idx]->buf_g, output_g[stream_idx] + offset);
  }
}

static int mpi_designator = 0;
void scatter(float *buf, int n, MPI_Request *req_node, MPI_Status *stat_node) {
  float *node_1_ptr, *node_2_ptr, *node_3_ptr;
  if (mpi_rank == 0) {
    node_1_ptr = buf + NUM_PER_NODE_LIST[0]*VOCAB_SIZE*MAX_LENGTH + n*NUM_PER_NODE_LIST[1]/num_serialization*VOCAB_SIZE*MAX_LENGTH;
    node_2_ptr = buf + (NUM_PER_NODE_LIST[0] + NUM_PER_NODE_LIST[1])*VOCAB_SIZE*MAX_LENGTH + n*NUM_PER_NODE_LIST[2]/num_serialization*VOCAB_SIZE*MAX_LENGTH;
    node_3_ptr = buf + (NUM_PER_NODE_LIST[0] + NUM_PER_NODE_LIST[1] + NUM_PER_NODE_LIST[2])*VOCAB_SIZE*MAX_LENGTH + n*NUM_PER_NODE_LIST[3]/num_serialization*VOCAB_SIZE*MAX_LENGTH;
    MPI_Isend(node_1_ptr, NUM_PER_NODE_LIST[1]*VOCAB_SIZE*MAX_LENGTH/num_serialization, MPI_FLOAT, 1, mpi_designator + 1, MPI_COMM_WORLD, &req_node[1]);
    MPI_Isend(node_2_ptr, NUM_PER_NODE_LIST[2]*VOCAB_SIZE*MAX_LENGTH/num_serialization, MPI_FLOAT, 2, mpi_designator + 2, MPI_COMM_WORLD, &req_node[2]);
    MPI_Isend(node_3_ptr, NUM_PER_NODE_LIST[3]*VOCAB_SIZE*MAX_LENGTH/num_serialization, MPI_FLOAT, 3, mpi_designator + 3, MPI_COMM_WORLD, &req_node[3]);
    // printf("Node 0, round %d: Sent all the inputs to the other nodes asynchronously\n", n);
  } else {
    MPI_Recv(buf + n*NUM_PER_NODE_LIST[mpi_rank]/num_serialization*VOCAB_SIZE*MAX_LENGTH, num_input_per_node*VOCAB_SIZE*MAX_LENGTH/num_serialization, MPI_FLOAT, 0, mpi_designator + mpi_rank, MPI_COMM_WORLD, &stat_node[mpi_rank]);
    // printf("Node %d, round %d: Received the input data\n", mpi_rank, n);
  }
  mpi_designator += 3;
}

void gather(float *buf, MPI_Status *stat_node){
  if (mpi_rank == 0) {
    MPI_Recv(buf + NUM_PER_NODE_LIST[0], NUM_PER_NODE_LIST[1], MPI_FLOAT, 1, mpi_designator + 1, MPI_COMM_WORLD, &stat_node[1]);
    MPI_Recv(buf + NUM_PER_NODE_LIST[0] + NUM_PER_NODE_LIST[1], NUM_PER_NODE_LIST[2], MPI_FLOAT, 2, mpi_designator + 2, MPI_COMM_WORLD, &stat_node[2]);
    MPI_Recv(buf + NUM_PER_NODE_LIST[0] + NUM_PER_NODE_LIST[1] + NUM_PER_NODE_LIST[2], NUM_PER_NODE_LIST[3], MPI_FLOAT, 3, mpi_designator + 3, MPI_COMM_WORLD, &stat_node[3]);
  } else {
    MPI_Send(buf, num_input_per_node, MPI_FLOAT, 0, mpi_designator + mpi_rank, MPI_COMM_WORLD);
  }
  mpi_designator += 3;
}

// load the parameter binary file and store parameters into Tensors
// Only the first process (root, mpi_rank == 0) has the parameter
// You must broadcast it to the others
void initialize_classifier(float *parameter, int N) {
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);
  int parameter_size = OFFSET21 + 4;
  if (mpi_rank != 0) parameter = (float*)malloc(parameter_size*sizeof(float));
  MPI_Bcast (parameter, OFFSET21 + 4, MPI_FLOAT, 0, MPI_COMM_WORLD);
  
  // num_input_per_node = (N + mpi_world_size - 1)/mpi_world_size;
  num_input_per_node = NUM_PER_NODE_LIST[mpi_rank];
  num_input_per_device = (num_input_per_node + NGPU - 1)/NGPU;
  num_serialization = (num_input_per_device + BATCH_SIZE - 1)/BATCH_SIZE;

  CHECK_CUDA(cudaFuncSetCacheConfig(matmul_kernel, cudaFuncCachePreferEqual));

  if (mpi_rank != 0) {
    CHECK_CUDA(cudaMallocHost(&input_buffer, num_input_per_node*VOCAB_SIZE*MAX_LENGTH*sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&output_buffer, num_input_per_node*sizeof(float)));
    input_buffer_preheat = input_buffer;
    output_buffer_preheat = output_buffer;
  }
  else {
    CHECK_CUDA(cudaMallocHost(&input_buffer_preheat, N*VOCAB_SIZE*MAX_LENGTH*sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&output_buffer_preheat, N*sizeof(float)));
    for (int i = 0; i < N*VOCAB_SIZE*MAX_LENGTH; i++) {
      input_buffer_preheat[i] = 0.0f;
    }
    for (int i = 0; i < N; i++) {
      output_buffer_preheat[i] = 0.0f;
    }
  }

  input_tensor = (Tensor***)malloc(num_serialization*sizeof(Tensor**));

  for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    CHECK_CUDA(cudaStreamCreate(&streams[stream_idx]));
    CHECK_CUDA(cudaStreamCreate(&streams_h2d[stream_idx]));
    CHECK_CUDA(cudaStreamCreate(&streams_d2h[stream_idx]));
    memSyncEvent[stream_idx] = (cudaEvent_t*)malloc(2*num_serialization*sizeof(cudaEvent_t));
    for (int n = 0; n < 2*num_serialization; n++) {
      CHECK_CUDA(cudaEventCreate(&memSyncEvent[stream_idx][n]));
    }

    CHECK_CUDA(cudaMalloc(&input_buffer_g[stream_idx], num_input_per_device*VOCAB_SIZE*MAX_LENGTH*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_buffer_g[stream_idx], num_input_per_device*sizeof(float)));

    w_conv1[stream_idx] = new Tensor({256, 70, 7}, parameter + OFFSET0, streams[stream_idx]);
    b_conv1[stream_idx] = new Tensor({256}, parameter + OFFSET1, streams[stream_idx]);
    gamma_conv1[stream_idx] = new Tensor({256, 1008}, parameter + OFFSET2, streams[stream_idx]);
    beta_conv1[stream_idx] = new Tensor({256, 1008}, parameter + OFFSET3, streams[stream_idx]);
    w_conv2[stream_idx] = new Tensor({256, 256, 7}, parameter + OFFSET4, streams[stream_idx]);
    b_conv2[stream_idx] = new Tensor({256}, parameter + OFFSET5, streams[stream_idx]);
    w_conv3[stream_idx] = new Tensor({256, 256, 3}, parameter + OFFSET6, streams[stream_idx]);
    b_conv3[stream_idx] = new Tensor({256}, parameter + OFFSET7, streams[stream_idx]);
    w_conv4[stream_idx] = new Tensor({256, 256, 3}, parameter + OFFSET8, streams[stream_idx]);
    b_conv4[stream_idx] = new Tensor({256}, parameter + OFFSET9, streams[stream_idx]);
    w_conv5[stream_idx] = new Tensor({256, 256, 3}, parameter + OFFSET10, streams[stream_idx]);
    b_conv5[stream_idx] = new Tensor({256}, parameter + OFFSET11, streams[stream_idx]);
    w_conv6[stream_idx] = new Tensor({256, 256, 3}, parameter + OFFSET12, streams[stream_idx]);
    b_conv6[stream_idx] = new Tensor({256}, parameter + OFFSET13, streams[stream_idx]);
    gamma_conv6[stream_idx] = new Tensor({256, 102}, parameter + OFFSET14, streams[stream_idx]);
    beta_conv6[stream_idx] = new Tensor({256, 102}, parameter + OFFSET15, streams[stream_idx]);
    w_fc1[stream_idx] = new Tensor({1024, 8704}, parameter + OFFSET16, streams[stream_idx]);
    b_fc1[stream_idx] = new Tensor({1024}, parameter + OFFSET17, streams[stream_idx]);
    w_fc2[stream_idx] = new Tensor({1024, 1024}, parameter + OFFSET18, streams[stream_idx]);
    b_fc2[stream_idx] = new Tensor({1024}, parameter + OFFSET19, streams[stream_idx]);
    w_fc3[stream_idx] = new Tensor({4, 1024}, parameter + OFFSET20, streams[stream_idx]);
    b_fc3[stream_idx] = new Tensor({4}, parameter + OFFSET21, streams[stream_idx]);
    CHECK_CUDA(cudaGetLastError());

    a_conv1[stream_idx] = new Tensor({BATCH_SIZE, 256, 1008}, streams[stream_idx]);
    a_layernorm1[stream_idx] = new Tensor({BATCH_SIZE, 256, 1008}, streams[stream_idx]);
    a_pool1[stream_idx] = new Tensor({BATCH_SIZE, 256, 336}, streams[stream_idx]);
    a_conv2[stream_idx] = new Tensor({BATCH_SIZE, 256, 330}, streams[stream_idx]);
    a_pool2[stream_idx] = new Tensor({BATCH_SIZE, 256, 110}, streams[stream_idx]);
    a_conv3[stream_idx] = new Tensor({BATCH_SIZE, 256, 108}, streams[stream_idx]);
    a_conv4[stream_idx] = new Tensor({BATCH_SIZE, 256, 106}, streams[stream_idx]);
    a_conv5[stream_idx] = new Tensor({BATCH_SIZE, 256, 104}, streams[stream_idx]);
    a_conv6[stream_idx] = new Tensor({BATCH_SIZE, 256, 102}, streams[stream_idx]);
    a_layernorm6[stream_idx] = new Tensor({BATCH_SIZE, 256, 102}, streams[stream_idx]);
    a_pool6[stream_idx] = new Tensor({BATCH_SIZE, 8704}, streams[stream_idx]);
    a_linear1[stream_idx] = new Tensor({BATCH_SIZE, 1024}, streams[stream_idx]);
    a_linear2[stream_idx] = new Tensor({BATCH_SIZE, 1024}, streams[stream_idx]);
    a_linear3[stream_idx] = new Tensor({BATCH_SIZE, 4}, streams[stream_idx]);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMalloc(&s_layernorm1[stream_idx], BATCH_SIZE*64*2*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&s_layernorm6[stream_idx], BATCH_SIZE*8*2*sizeof(float)));

    for (int input_idx = 0; input_idx < num_serialization; input_idx ++) {
      if (stream_idx == 0) {
        input_tensor[input_idx] = (Tensor**)malloc(NGPU*sizeof(Tensor*));
      }
      input_tensor[input_idx][stream_idx] = new Tensor({BATCH_SIZE, VOCAB_SIZE, MAX_LENGTH}, input_buffer_g[stream_idx], input_idx*BATCH_SIZE*VOCAB_SIZE*MAX_LENGTH, streams[stream_idx]);
    }
    CHECK_CUDA(cudaGetLastError());
  }

  for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  // CHECK_CUDA(cudaFreeHost(parameter));
  // free(parameter);

  // Preheat
  // MPI_Scatter(input_buffer_preheat, num_input_per_node*VOCAB_SIZE*MAX_LENGTH, MPI_FLOAT, input_buffer_preheat, num_input_per_node*VOCAB_SIZE*MAX_LENGTH, MPI_FLOAT, 0, MPI_COMM_WORLD);
  // MPI_Gather(output_buffer_preheat, num_input_per_node, MPI_FLOAT, output_buffer_preheat, num_input_per_node, MPI_FLOAT, 0, MPI_COMM_WORLD);
  MPI_Request req_node[4];
  MPI_Status stat_node[4];
  for (int n = 0; n < num_serialization; n++) {
    scatter(input_buffer_preheat, n, req_node, stat_node);
    if (mpi_rank == 0) {
      MPI_Wait(&req_node[1], &stat_node[1]);
      MPI_Wait(&req_node[2], &stat_node[2]);
      MPI_Wait(&req_node[3], &stat_node[3]);
    }
  }
  gather(output_buffer_preheat, stat_node);
  MPI_Barrier(MPI_COMM_WORLD);
}

// Free all dynamically allocated variables
void finalize_classifier() {
  for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    for (int input_idx = 0; input_idx < num_serialization; input_idx ++) {
      delete input_tensor[input_idx][stream_idx];
      if (stream_idx == NGPU -1) free(input_tensor[input_idx]);
    }
    CHECK_CUDA(cudaFree(input_buffer_g[stream_idx]));
    CHECK_CUDA(cudaFree(output_buffer_g[stream_idx]));
    delete w_conv1[stream_idx];
    delete b_conv1[stream_idx];
    delete w_conv2[stream_idx];
    delete b_conv2[stream_idx];
    delete w_conv3[stream_idx];
    delete b_conv3[stream_idx];
    delete w_conv4[stream_idx];
    delete b_conv4[stream_idx];
    delete w_conv5[stream_idx];
    delete b_conv5[stream_idx];
    delete w_conv6[stream_idx];
    delete b_conv6[stream_idx];
    delete w_fc1[stream_idx];
    delete b_fc1[stream_idx];
    delete w_fc2[stream_idx];
    delete b_fc2[stream_idx];
    delete w_fc3[stream_idx];
    delete b_fc3[stream_idx];
    delete gamma_conv1[stream_idx];
    delete gamma_conv6[stream_idx];
    delete beta_conv1[stream_idx];
    delete beta_conv6[stream_idx];
    delete a_conv1[stream_idx];
    delete a_layernorm1[stream_idx];
    delete a_pool1[stream_idx];
    delete a_conv2[stream_idx];
    delete a_pool2[stream_idx];
    delete a_conv3[stream_idx];
    delete a_conv4[stream_idx];
    delete a_conv5[stream_idx];
    delete a_conv6[stream_idx];
    delete a_layernorm6[stream_idx];
    delete a_pool6[stream_idx];
    delete a_linear1[stream_idx];
    delete a_linear2[stream_idx];
    delete a_linear3[stream_idx];
    CHECK_CUDA(cudaFree(s_layernorm1[stream_idx]));
    CHECK_CUDA(cudaFree(s_layernorm6[stream_idx]));
    for (int n = 0; n < 2*num_serialization; n++) {
      CHECK_CUDA(cudaEventDestroy(memSyncEvent[stream_idx][n]));
    }
    free(memSyncEvent[stream_idx]);
    CHECK_CUDA(cudaStreamDestroy(streams[stream_idx]));
    CHECK_CUDA(cudaStreamDestroy(streams_h2d[stream_idx]));
    CHECK_CUDA(cudaStreamDestroy(streams_d2h[stream_idx]));
    CHECK_CUDA(cudaGetLastError());
  }
  free(input_tensor);
  if (mpi_rank != 0) {
    CHECK_CUDA(cudaFreeHost(input_buffer));
    CHECK_CUDA(cudaFreeHost(output_buffer));
  }
  else {
    CHECK_CUDA(cudaFreeHost(input_buffer_preheat));
    CHECK_CUDA(cudaFreeHost(output_buffer_preheat));
  }
  for (int stream_idx = 0; stream_idx < NGPU; stream_idx++) {
    CHECK_CUDA(cudaSetDevice(stream_idx));
    CHECK_CUDA(cudaDeviceSynchronize());
  }
}
