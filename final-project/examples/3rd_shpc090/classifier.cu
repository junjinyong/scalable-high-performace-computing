#include <math.h>
#include <mpi.h>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <cuda_runtime.h>

#include "classifier.h"
#include "util.h"


#define CHECK_ERROR(err) \
	if (err != cudaSuccess) {	\
		printf("[%s:%d] %s\n", __FILE__, __LINE__, cudaGetErrorString(err));	\
		exit(EXIT_FAILURE); 	\
	}

#define CEIL(n, div) (((n) + (div) - 1) / (div))
// #define DEBUG
// #define PRARM_SINGLE_PERF
#define PARAM_MULT_PERF
// #define PARAM_MULT_DEBUG
// #define PRINT_LOG

#ifdef DEBUG
  #define PARAM_DEBUG
  #define ACTIVATE_ERROR_GUARD
  #define BLOCK_KERNEL
  #define ACTIVATE_ASSERT
  #define PRINT_LOG
  #define TIME_MEASURE
#endif


// work: node -> batch -> gpu
#ifdef PARAM_DEBUG
  #define NINPUT          32 // largest
  #define WP_GPU          32
  #define NNODE           1
  #define NGPU            1
#else
  #ifdef PRARM_SINGLE_PERF
    #define NINPUT        2048 // largest
    #define WP_GPU        32
    #define NNODE         1
    #define NGPU          4
  #else
    #ifdef PARAM_MULT_PERF
      #define NINPUT      8192 // largest
      #define WP_GPU      32
      #define NNODE       4
      #define NGPU        4
    #else
      #ifdef PARAM_MULT_DEBUG
        #define NINPUT    512 // largest
        #define WP_GPU    16
        #define NNODE     4
        #define NGPU      4
      #endif
    #endif
  #endif
#endif

#define WP_NODE         (NINPUT / NNODE)
#define WP_BATCH        (WP_GPU * NGPU)
#define WP_BATCH_LOOP   (WP_BATCH * NNODE)

#define NBATCH          (WP_NODE / WP_BATCH)

#define NUM_SINGLE_ELEM (VOCAB_SIZE * MAX_LENGTH)
#define NUM_BATCH_ELEM  (NUM_SINGLE_ELEM * WP_BATCH)
#define NUM_GPU_ELEM    (NUM_SINGLE_ELEM * WP_GPU)
#define NUM_NODE_ELEM   (WP_NODE * NUM_SINGLE_ELEM)
#define NUM_INPUT       (NINPUT * NUM_SINGLE_ELEM)

#define NUM_BATCH_LOOP_ELEM (NUM_BATCH_ELEM * NNODE)

// Kernel parameters
#define WARP_SIZE       32
#define SIZE_TB         (WARP_SIZE * 4)
#define SIZE_TB_PSUM    1024
#define WPT             8
#define WPT_LAYERN      4
// Especially for linear layer
#define BM              64
#define BN              16
#define BK              32
#define TM              4
#define TN              4
#define BS_LINEAR       (BM * BN / (TM * TN))
#define LAST_LINEAR_WPT_N_BS 4



MPI_Request in_req[NBATCH], out_req;
static int mpi_rank, mpi_world_size;
float *input_host[NBATCH], *output_host[NBATCH], *parameter_host;
MPI_Comm buf_scat[NBATCH], buf_gath[NBATCH];

/*
  indices are local to each node
  n_begin[first elem] == 0, n_end[last elem] == WP_NODE - 1
*/
int n_begin[NGPU], launch_idx[NBATCH];
cudaStream_t streams[NGPU];
cudaEvent_t d2h_evt[NBATCH][NGPU];
volatile bool d2h_called[NBATCH][NGPU];
volatile bool scatter_called[NBATCH];


// Multi-dimensional matrix containing fp32 elements
struct Tensor {
  Tensor(std::vector<int> shape_);
  Tensor(std::vector<int> shape_, float *buf_);
  ~Tensor();
  void set(float* host_data, cudaStream_t s);
  void get(float* host_data, cudaStream_t s, cudaEvent_t e);
  int num_elem();
  int single_work_ofs();

  float *buf = nullptr;
  int ndim = 0;
  int shape[4];
};

Tensor::Tensor(std::vector<int> shape_) {
  ndim = shape_.size();
  for (int ol = 0; ol < ndim; ++ol) { shape[ol] = shape_[ol]; }
  int N_ = num_elem();
  CHECK_ERROR(cudaMalloc((void**)&buf, N_ * sizeof(float)));
}

Tensor::Tensor(std::vector<int> shape_, float *buf_) {
  ndim = shape_.size();
  for (int ol = 0; ol < ndim; ++ol) { shape[ol] = shape_[ol]; }
  int N_ = num_elem();
  CHECK_ERROR(cudaMalloc((void**)&buf, N_ * sizeof(float)));
  CHECK_ERROR(cudaMemcpy(buf, buf_, N_ * sizeof(float), cudaMemcpyHostToDevice));
}

Tensor::~Tensor() {
  if (buf != nullptr) { CHECK_ERROR(cudaFree(buf)); }
}

void Tensor::set(float* host_data, cudaStream_t s) {
  CHECK_ERROR(cudaMemcpyAsync(
    buf, host_data, num_elem() * sizeof(float), cudaMemcpyHostToDevice, s));
}

void Tensor::get(float* host_data, cudaStream_t s, cudaEvent_t e) {
  CHECK_ERROR(cudaMemcpyAsync(
    host_data, buf, num_elem() * sizeof(float), cudaMemcpyDeviceToHost, s));
  CHECK_ERROR(cudaEventRecord(e, s));
}

int Tensor::num_elem() {
  int sz = 1;
  for (int ol = 0; ol < ndim; ++ol) { sz *= shape[ol]; }
  return sz;
}

int Tensor::single_work_ofs() {
  int sz = 1;
  for (int ol = 1; ol < ndim; ++ol) { sz *= shape[ol]; }
  return sz;
}

typedef struct {
  float *input;
} Scatter_worker_args_t;

typedef struct {
  float *output;
} Gather_worker_args_t;

// Parameters
Tensor *w_conv1[NGPU], *w_conv2[NGPU], *w_conv3[NGPU], *w_conv4[NGPU], *w_conv5[NGPU], 
  *w_conv6[NGPU], *b_conv1[NGPU], *b_conv2[NGPU], *b_conv3[NGPU], *b_conv4[NGPU], 
  *b_conv5[NGPU], *b_conv6[NGPU], *w_fc1[NGPU], *w_fc2[NGPU], *w_fc3[NGPU],
  *b_fc1[NGPU], *b_fc2[NGPU], *b_fc3[NGPU], *gamma_conv1[NGPU], *beta_conv1[NGPU], 
  *gamma_conv6[NGPU], *beta_conv6[NGPU];

Tensor *input_device[NBATCH][NGPU];    
Tensor *output_device[NBATCH][NGPU];    

// Activations
Tensor *a_conv1[NGPU], *a_layernorm1[NGPU], *a_relu1[NGPU], *a_pool1[NGPU], *a_conv1_test[NGPU];
Tensor *a_conv2[NGPU], *a_relu2[NGPU], *a_pool2[NGPU];
Tensor *a_conv3[NGPU], *a_relu3[NGPU];
Tensor *a_conv4[NGPU], *a_relu4[NGPU];
Tensor *a_conv5[NGPU], *a_relu5[NGPU];
Tensor *a_conv6[NGPU], *a_layernorm6[NGPU], *a_relu6[NGPU], *a_pool6[NGPU];
Tensor *a_collapse[NGPU];
Tensor *a_linear1[NGPU], *a_relu7[NGPU];
Tensor *a_linear2[NGPU], *a_relu8[NGPU];
Tensor *a_linear3[NGPU];

// intermediate calculations
Tensor *p_sums[NGPU], *p_sqsums[NGPU], *mean[NGPU], *stdv[NGPU];

// Helper functions
void collapse(Tensor *input, Tensor *output);
void compare(float *t1, float *t2, int N);
void inspect(float *t, int N, string msg);

// functions for readability
void run_kernel(Tensor** input, Tensor** output, int batch_idx);
void non_root_work();

// pthread functions
void* scatter_worker(void *args);
void* gather_worker(void *args);

// Operations
__global__ void conv1d(
    float *input, float *weight, float *bias, float *output,
    int stride, int padding, int dilation, bool has_bias,
    int in_channels, int kernel_size, int input_length, int output_length, bool do_relu);
__global__ void conv1d2_1st(float *input, float *weight, float *bias, float *output);
__global__ void conv1d3_norelu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d3_relu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d4_norelu_7(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d4_relu_7(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d4_norelu_3(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d4_relu_3(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);
__global__ void conv1d5_norelu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length);

__global__ void relu(float *input, float *output, int N);

__global__ void maxpool1d(
  float *input, float *output, int kernel_size, int stride, int IL, int OL, int OC);
__global__ void maxpool1d_1(
    float *input, float *output, int IL, int OL, int in_per_thread, int out_per_thread,
    int channel_per_block, int thread_per_channel);
__global__ void maxpool1d_2(
    float *input, float *output, int IL, int OL, int in_per_thread, int out_per_thread,
    int channel_per_block, int thread_per_channel);

__global__ void linear(
    float *input, float *weight, float *bias, float *output, bool has_bias, int IC, int OC);
// relu at last
__global__ void linear_batch(
    float *input, float *weight, float *bias, float *output, int IC, int OC);
__global__ void linear_batch2(
    float *input, float *weight, float *bias, float *output, int IC, int OC);
// no relu
__global__ void linear_batch_last( 
    float *input, float *weight, float *bias, float *output, int IC, int OC);

__global__ void mean_n_var(float *input, float *mean_p, float *var_p, int N);
__global__ void mean_n_var_lv0(float *input, float *sums, float *vars, int N);
__global__ void mean_n_var_lv1(
    float *input1, float *input2, float *output1, float *output2, int N, int denominator
  );

__global__ void layernorm(
    float *input, float *gamma, float *beta, float *output,
    float *mean_p, float *stdv_p, int N);
__global__ void layernorm2(
    float *input, float *gamma, float *beta, float *output,
    float *mean_p, float *stdv_p, int batch_elems);

__global__ void max_idx(float *input, float *output, int N);


// Only the first process (root, mpi_rank == 0) has the input and output
// Parallelization method is totally up to you, but you should gather 
// the output at rank 0
void classifier(float *input_, float *output_, int N) {
  pthread_t sc_worker;
  Scatter_worker_args_t sc_args = {input_};
  pthread_create(&sc_worker, NULL, scatter_worker, (void*)&sc_args);

  pthread_t ga_worker;
  Gather_worker_args_t ga_args = {output_};
  pthread_create(&ga_worker, NULL, gather_worker, (void*)&ga_args);

  if (mpi_rank != 0) {
    non_root_work();    
    pthread_join(sc_worker, NULL);
    pthread_join(ga_worker, NULL);
    return;
  } 

  for (int b_idx = 0; b_idx < NBATCH; ++b_idx) {
    // Load batched input sentence from input    
    for (int i=0; i<NGPU; i++) {
      CHECK_ERROR(cudaSetDevice(i));
      input_device[b_idx][i]->set(
        input_ + NUM_BATCH_LOOP_ELEM * b_idx + NUM_GPU_ELEM * i, streams[i]);
      #ifdef BLOCK_KERNEL
        CHECK_ERROR(cudaStreamSynchronize(streams[i]));
      #else
        #ifdef ACTIVATE_ERROR_GUARD
          CHECK_ERROR(cudaGetLastError());
        #endif
      #endif
    }

    run_kernel(input_device[b_idx], output_device[b_idx], b_idx);

    for (int i=0; i<NGPU; i++) {
      output_device[b_idx][i]->get(
        output_host[b_idx] + n_begin[i], streams[i], d2h_evt[b_idx][i]);
      d2h_called[b_idx][i] = true;
      #ifdef BLOCK_KERNEL
        CHECK_ERROR(cudaStreamSynchronize(streams[i]));
      #else
        #ifdef ACTIVATE_ERROR_GUARD
          CHECK_ERROR(cudaGetLastError());
        #endif
      #endif
    }
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d kernel done\n", mpi_rank, b_idx);
    #endif

  }
  pthread_join(sc_worker, NULL);
  pthread_join(ga_worker, NULL);
  #ifdef PRINT_LOG
    printf("[rank %d] mpi worker joined\n", mpi_rank);
  #endif
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    CHECK_ERROR(cudaDeviceSynchronize());
  }
}

void* scatter_worker(void *args) {
  Scatter_worker_args_t *arg = (Scatter_worker_args_t*)args;
  float *input_ = arg->input;

  for (int b_idx = 0; b_idx < NBATCH; ++b_idx) {
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d scattering start\n", mpi_rank, b_idx);
    #endif
    MPI_Iscatter(
      input_ + NUM_BATCH_LOOP_ELEM * b_idx, NUM_BATCH_ELEM, MPI_FLOAT, 
      input_host[b_idx], NUM_BATCH_ELEM, MPI_FLOAT, 
      0, buf_scat[b_idx], &in_req[b_idx]);
    scatter_called[b_idx] = true;
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d scattering done\n", mpi_rank, b_idx);
    #endif
  }

  return NULL;
}

void* gather_worker(void *args) {
  Gather_worker_args_t *arg = (Gather_worker_args_t*)args;
  float *output_ = arg->output;

  for (int b_idx = 0; b_idx < NBATCH; ++b_idx) {
    for (int i=0; i<NGPU; i++) {
      while (d2h_called[b_idx][i] == false) {}
      #ifdef PRINT_LOG
        printf("[rank %d] batch %d gpu %d d2h waiting\n", mpi_rank, b_idx, i);
      #endif
      CHECK_ERROR(cudaEventSynchronize(d2h_evt[b_idx][i]));
      #ifdef PRINT_LOG
        printf("[rank %d] batch %d gpu %d d2h done\n", mpi_rank, b_idx, i);
      #endif
    }
    MPI_Igather(
      output_host[b_idx], WP_BATCH, MPI_FLOAT, 
      output_ + WP_BATCH_LOOP * b_idx, WP_BATCH, MPI_FLOAT, 
      0, buf_gath[b_idx], &out_req);
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d gathering done\n", mpi_rank, b_idx);
    #endif
  }
  MPI_Wait(&out_req, MPI_STATUS_IGNORE);
  return NULL;
}

void non_root_work() {
  for (int b_idx = 0; b_idx < NBATCH; ++b_idx) {
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d\n", mpi_rank, b_idx);
    #endif
    while(scatter_called[b_idx] == false) {}
    MPI_Wait(&in_req[b_idx], MPI_STATUS_IGNORE);
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d started\n", mpi_rank, b_idx);
    #endif

    // Load batched input sentence from input    
    for (int i=0; i<NGPU; i++) {
      CHECK_ERROR(cudaSetDevice(i));
      input_device[b_idx][i]->set(
        input_host[b_idx] + n_begin[i] * NUM_SINGLE_ELEM, streams[i]);
      #ifdef BLOCK_KERNEL
        CHECK_ERROR(cudaStreamSynchronize(streams[i]));
      #else
        #ifdef ACTIVATE_ERROR_GUARD
          CHECK_ERROR(cudaGetLastError());
        #endif
      #endif
    }

    run_kernel(input_device[b_idx], output_device[b_idx], b_idx);

    for (int i=0; i<NGPU; i++) {
      output_device[b_idx][i]->get(
        output_host[b_idx] + n_begin[i], streams[i], d2h_evt[b_idx][i]);
      d2h_called[b_idx][i] = true;
      #ifdef BLOCK_KERNEL
        CHECK_ERROR(cudaStreamSynchronize(streams[i]));
      #else
        #ifdef ACTIVATE_ERROR_GUARD
          CHECK_ERROR(cudaGetLastError());
        #endif
      #endif
    }
    #ifdef PRINT_LOG
      printf("[rank %d] batch %d kernel done\n", mpi_rank, b_idx);
    #endif
  }
}


/*
  Run kernel for given batch

  input and output are batched and for all gpus
  input[i]: tensor pointer for i-th gpu (batched input)
  output[i]: tensor pointer for i-th gpu (batched output)
*/
void run_kernel(Tensor** input, Tensor** output, int batch_idx) {
  int num_tb, OL, OC, denom, IL, IC, kernel_size, shmem_size, batch_elems;
  #ifdef TIME_MEASURE
    double st, et;
  #endif

  // Conv block 1 : Conv1d + LayerNorm + ReLU + MaxPool1d
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_conv1[i]->shape[1];
    OL = a_conv1[i]->shape[2];
    IC = input[i]->shape[1];
    kernel_size = w_conv1[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    conv1d4_norelu_7<<<OC, OL, shmem_size, streams[i]>>>(
      input[i]->buf, w_conv1[i]->buf, b_conv1[i]->buf, a_conv1[i]->buf, kernel_size,
      IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("\nconv1d3_norelu: %lf\n", et - st);
      st = get_time();
    #endif
    
    // conv1d5_norelu<<<OC, OL, shmem_size, streams[i]>>>(
    //   input[i]->buf, w_conv1[i]->buf, b_conv1[i]->buf, a_conv1[i]->buf, kernel_size,
    //   IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("conv1d4_norelu: %lf\n", et - st);
    #endif

    denom = a_conv1[i]->single_work_ofs();
    num_tb = denom / (SIZE_TB * 2);
    for (int mb_idx=0; mb_idx<WP_GPU; mb_idx++) {
      mean_n_var_lv0<<<num_tb, SIZE_TB, 0, streams[i]>>>(
        (a_conv1[i]->buf) + mb_idx * (a_conv1[i]->single_work_ofs()), 
        (p_sums[i]->buf) + mb_idx * (p_sums[i]->single_work_ofs()), 
        (p_sqsums[i]->buf) + mb_idx * (p_sqsums[i]->single_work_ofs()), denom);
    }
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    for (int mb_idx=0; mb_idx<WP_GPU; mb_idx++) {
      mean_n_var_lv1<<<1, SIZE_TB_PSUM, 0, streams[i]>>>(
        (p_sums[i]->buf) + mb_idx * (p_sums[i]->single_work_ofs()), 
        (p_sqsums[i]->buf) + mb_idx * (p_sqsums[i]->single_work_ofs()), 
        (mean[i]->buf) + mb_idx * (mean[i]->single_work_ofs()), 
        (stdv[i]->buf) + mb_idx * (stdv[i]->single_work_ofs()), num_tb, denom);
    }

    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    batch_elems = a_relu1[i]->single_work_ofs();
    num_tb = batch_elems / (SIZE_TB * WPT_LAYERN);
    layernorm2<<<num_tb, SIZE_TB, 0, streams[i]>>>(
      (a_conv1[i]->buf), gamma_conv1[i]->buf, beta_conv1[i]->buf, 
      (a_relu1[i]->buf), (mean[i]->buf), (stdv[i]->buf), batch_elems);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif    

    int out_per_thread = 21;
    int in_per_thread = out_per_thread * 3;
    int thread_per_channel = 16;
    int channel_per_block = SIZE_TB / thread_per_channel;

    IL = a_relu1[i]->shape[2];      
    OC = a_pool1[i]->shape[1];
    OL = a_pool1[i]->shape[2];
    num_tb = (OC / channel_per_block) * WP_GPU;
    maxpool1d_1<<<num_tb, SIZE_TB, 0, streams[i]>>>(
      (a_relu1[i]->buf), (a_pool1[i]->buf), IL, OL, in_per_thread, out_per_thread,
      channel_per_block, thread_per_channel);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }

  // Conv block 2 : Conv1d + ReLU + MaxPool1d
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_relu2[i]->shape[1];
    OL = a_relu2[i]->shape[2];
    IC = a_pool1[i]->shape[1];
    kernel_size = w_conv2[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    conv1d4_relu_7<<<OC, OL, shmem_size, streams[i]>>>(
      a_pool1[i]->buf, w_conv2[i]->buf, b_conv2[i]->buf, a_relu2[i]->buf, kernel_size,
      IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    int out_per_thread = 55;
    int in_per_thread = out_per_thread * 3;
    int thread_per_channel = 2;
    int channel_per_block = SIZE_TB / thread_per_channel;

    IL = a_relu2[i]->shape[2];
    OC = a_pool2[i]->shape[1];
    OL = a_pool2[i]->shape[2];
    num_tb = (OC / channel_per_block) * WP_GPU;
    maxpool1d_1<<<num_tb, SIZE_TB, 0, streams[i]>>>(
      (a_relu2[i]->buf), (a_pool2[i]->buf), IL, OL, in_per_thread, out_per_thread,
      channel_per_block, thread_per_channel);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }

  // Conv block 3 : Conv1d + ReLU
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_relu3[i]->shape[1];
    OL = a_relu3[i]->shape[2];
    IC = a_pool2[i]->shape[1];
    kernel_size = w_conv3[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    conv1d4_relu_3<<<OC, OL, shmem_size, streams[i]>>>(
      a_pool2[i]->buf, w_conv3[i]->buf, b_conv3[i]->buf, a_relu3[i]->buf, kernel_size,
      IC, OC, OL);  
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }

  // Conv block 4 : Conv1d + ReLU
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_relu4[i]->shape[1];
    OL = a_relu4[i]->shape[2];
    IC = a_relu3[i]->shape[1];
    kernel_size = w_conv4[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    conv1d4_relu_3<<<OC, OL, shmem_size, streams[i]>>>(
      a_relu3[i]->buf, w_conv4[i]->buf, b_conv4[i]->buf, a_relu4[i]->buf, kernel_size,
      IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }

  // Conv block 5 : Conv1d + ReLU
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_relu5[i]->shape[1];
    OL = a_relu5[i]->shape[2];
    IC = a_relu4[i]->shape[1];
    kernel_size = w_conv5[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    conv1d4_relu_3<<<OC, OL, shmem_size, streams[i]>>>(
      a_relu4[i]->buf, w_conv5[i]->buf, b_conv5[i]->buf, a_relu5[i]->buf, kernel_size,
      IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }

  // Conv block 6 : Conv1d + LayerNorm + ReLU + MaxPool1d
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    OC = a_conv6[i]->shape[1];
    OL = a_conv6[i]->shape[2];
    IC = a_relu5[i]->shape[1];
    kernel_size = w_conv6[i]->shape[2];
    shmem_size = kernel_size * IC * sizeof(float);
    conv1d4_norelu_3<<<OC, OL, shmem_size, streams[i]>>>(
      a_relu5[i]->buf, w_conv6[i]->buf, b_conv6[i]->buf, a_conv6[i]->buf, kernel_size,
      IC, OC, OL);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    denom = a_conv6[i]->single_work_ofs();
    num_tb = denom / (SIZE_TB * 2);
    for (int mb_idx=0; mb_idx<WP_GPU; mb_idx++) {
      mean_n_var_lv0<<<num_tb, SIZE_TB, 0, streams[i]>>>(
        (a_conv6[i]->buf) + mb_idx * (a_conv6[i]->single_work_ofs()), 
        (p_sums[i]->buf) + mb_idx * (p_sums[i]->single_work_ofs()), 
        (p_sqsums[i]->buf) + mb_idx * (p_sqsums[i]->single_work_ofs()), denom);
    }
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    for (int mb_idx=0; mb_idx<WP_GPU; mb_idx++) {
      mean_n_var_lv1<<<1, SIZE_TB_PSUM, 0, streams[i]>>>(
        (p_sums[i]->buf) + mb_idx * (p_sums[i]->single_work_ofs()), 
        (p_sqsums[i]->buf) + mb_idx * (p_sqsums[i]->single_work_ofs()), 
        (mean[i]->buf) + mb_idx * (mean[i]->single_work_ofs()), 
        (stdv[i]->buf) + mb_idx * (stdv[i]->single_work_ofs()), num_tb, denom);
    }

    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    batch_elems = a_relu6[i]->single_work_ofs();
    num_tb = batch_elems / (SIZE_TB * WPT_LAYERN);
    layernorm2<<<num_tb, SIZE_TB, 0, streams[i]>>>(
      (a_conv6[i]->buf), gamma_conv6[i]->buf, beta_conv6[i]->buf, 
      (a_relu6[i]->buf), (mean[i]->buf), (stdv[i]->buf), batch_elems);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif

    int out_per_thread = 17;
    int in_per_thread = out_per_thread * 3;
    int thread_per_channel = 2;
    int channel_per_block = SIZE_TB / thread_per_channel;

    IL = a_relu6[i]->shape[2];
    OC = a_pool6[i]->shape[1];
    OL = a_pool6[i]->shape[2];
    num_tb = (OC / channel_per_block) * WP_GPU;
    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    maxpool1d_1<<<num_tb, SIZE_TB, 0, streams[i]>>>(
      (a_relu6[i]->buf), (a_pool6[i]->buf), IL, OL, in_per_thread, out_per_thread,
      channel_per_block, thread_per_channel);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("\nmaxpool1d_1: %lf\n", et - st);
    #endif

    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    // maxpool1d_2<<<num_tb, SIZE_TB, 0, streams[i]>>>(
    //   (a_relu6[i]->buf), (a_pool6[i]->buf), IL, OL, in_per_thread, out_per_thread,
    //   channel_per_block, thread_per_channel);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("\nmaxpool1d_2: %lf\n", et - st);
    #endif

    // Collapse
    collapse(a_pool6[i], a_collapse[i]);
  }

  // FC block 1 : Linear + ReLU
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    IC = a_collapse[i]->shape[1];
    OC = a_relu7[i]->shape[1];
    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    linear_batch2<<<dim3(WP_GPU/BN, OC/BM), BS_LINEAR, 0, streams[i]>>>(
      a_collapse[i]->buf, w_fc1[i]->buf, b_fc1[i]->buf, a_relu7[i]->buf, 
      IC, OC);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("\nlinear_batch2: %lf\n", et - st);
    #endif
  }

  // FC block 2 : Linear + ReLU
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    IC = a_relu7[i]->shape[1];
    OC = a_relu8[i]->shape[1];
    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    linear_batch2<<<dim3(WP_GPU/BN, OC/BM), BS_LINEAR, 0, streams[i]>>>(
      a_relu7[i]->buf, w_fc2[i]->buf, b_fc2[i]->buf, a_relu8[i]->buf, 
      IC, OC);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("linear_batch1: %lf\n", et - st);
    #endif
  }

  // FC block 3 : Linear
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    IC = a_relu8[i]->shape[1];
    OC = a_linear3[i]->shape[1];
    num_tb = OC / LAST_LINEAR_WPT_N_BS;
    #ifdef TIME_MEASURE
      st = get_time();
    #endif
    linear_batch_last<<<num_tb, dim3(1, WP_GPU / LAST_LINEAR_WPT_N_BS), 
      0, streams[i]>>>(
        a_relu8[i]->buf, w_fc3[i]->buf, b_fc3[i]->buf, a_linear3[i]->buf, 
        IC, OC);
    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
    #ifdef TIME_MEASURE
      et = get_time();
      printf("linear_batch_last: %lf\n", et - st);
    #endif

    for (int mb_idx=0; mb_idx < WP_GPU; mb_idx++) {
      max_idx<<<1, 1, 0, streams[i]>>>(
        a_linear3[i]->buf + mb_idx * (a_linear3[i]->single_work_ofs()), 
        output[i]->buf + mb_idx * (output[i]->single_work_ofs()), 
        a_linear3[i]->single_work_ofs());
    }

    #ifdef BLOCK_KERNEL
      CHECK_ERROR(cudaStreamSynchronize(streams[i]));
    #else
      #ifdef ACTIVATE_ERROR_GUARD
        CHECK_ERROR(cudaGetLastError());
      #endif
    #endif
  }
}

/*
  [Gmem, non-batched]
  2D array access of Tensor 
  
  1. Each thread is responsible for each output item
  2. TB is responsible for each output channel

  blockIdx.x = output channel
  threadId.x = output item order

  input[ic, idx_item] * weight[oc, ic, idx_kernel] -> output[oc, idx_item]
  idx_item = ofs + ks * dilation

  num_tb = num_output_channel
  size_tb = output_length
  work_per_t = kernel_size * in_channels

  int in_channels = weight->shape[1];
  int kernel_size = weight->shape[2];
  int input_length = input->shape[2];
  int output_length =
      (input->shape[2] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
*/
__global__ void conv1d(
    float *input, float *weight, float *bias, float *output,
    int stride, int padding, int dilation, bool has_bias, int in_channels, 
    int kernel_size, int input_length, int output_length, bool do_relu
  ) {
  int ofs_item = stride * threadIdx.x - padding;
  int ofs_channel = blockIdx.x * in_channels * kernel_size;
  float val = 0.0f;
  for (int ic=0; ic<in_channels; ic++) {
    for (int ks=0; ks<kernel_size; ks++) {
      int idx_item = ofs_item + ks * dilation;
      if (idx_item >= 0 && idx_item < input_length) {
        val += input[ic * input_length + idx_item] * weight[ofs_channel + ic * kernel_size + ks];
      }
    }
  }
  if (has_bias) val += bias[blockIdx.x];
  output[blockIdx.x * output_length + threadIdx.x] = (do_relu) ? fmaxf(val, 0.0f) : val;
}

/*
  [Shmem, non-batched]
  Matrix multiplication & reduction

  1. TB is responsible for each output channel
  2. Each thread is responsible for n output item 
  3. sum by kernel( dot(input col, weight row) ) -> output
  
  num_tb = out_channels
  size_tb = 128

  int kernel_size = 7

  int in_channels = 70
  int out_channels = 256 (fixed)

  int input_length = 1014
  int output_length = 1008
*/
__global__ void conv1d2_1st(float *input, float *weight, float *bias, float *output) {
  const int kernel_size = 7;

  const int in_channels = 70;

  const int input_length = 1014;
  const int output_length = 1008;

  __shared__ float s_bias;
  __shared__ float s_weights[kernel_size * in_channels];

  int oc = blockIdx.x;

  // load bias
  if (threadIdx.x == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = threadIdx.x * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    // int transposed_idx = (i % kernel_size) * in_channels + (i / kernel_size);
    s_weights[i] = weight[i]; // weight is now (kernel_size, in_channels)
  }

  __syncthreads();

  // compute and load input
  int ol_per_th = CEIL(output_length, blockDim.x);
  int ol_begin = threadIdx.x * ol_per_th;
  int ol_end = fminf(ol_begin + ol_per_th, output_length);
  for (int ol=ol_begin; ol<ol_end; ol++) {
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      for (int ks=0; ks<kernel_size; ks++) {
        int idx_item = ol + ks;
        if (idx_item < input_length) {
          val += input[ic * input_length + idx_item] * s_weights[ks + ic * kernel_size];
        }
      }
    }
    output[ol + oc * output_length] = val + s_bias;
  }
}

/*
  [Shmem, batched]
  Matrix multiplication & reduction

  1. TB is responsible for each output channel
  2. Each thread is responsible for n output item 
  3. sum by kernel( dot(input col, weight row) ) -> output
  
  num_tb = out_channels
  size_tb = out_length
  shmemsize = kernel_size * in_channels
*/
__global__ void conv1d3_norelu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      for (int ks=0; ks<kernel_size; ks++) {
        val += input_batch[ic * input_length + ks] * s_weights[ks + ic * kernel_size];
      }
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = val + s_bias;  
  }
}

/*
  Read the explantion of conv1d3_norelu
*/
__global__ void conv1d3_relu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      for (int ks=0; ks<kernel_size; ks++) {
        val += input_batch[ic * input_length + ks] * s_weights[ks + ic * kernel_size];
      }
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = fmaxf(val + s_bias, 0.0f);
  }
}

__global__ void conv1d4_norelu_7(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      float a = input_batch[ic * input_length] * s_weights[ic * kernel_size];
      float b = input_batch[ic * input_length + 1] * s_weights[ic * kernel_size + 1];
      float c = input_batch[ic * input_length + 2] * s_weights[ic * kernel_size + 2];
      float d = input_batch[ic * input_length + 3] * s_weights[ic * kernel_size + 3];
      float e = input_batch[ic * input_length + 4] * s_weights[ic * kernel_size + 4];
      float f = input_batch[ic * input_length + 5] * s_weights[ic * kernel_size + 5];
      float g = input_batch[ic * input_length + 6] * s_weights[ic * kernel_size + 6];
      val += a + b + c + d + e + f + g;
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = val + s_bias;  
  }
}

__global__ void conv1d4_relu_7(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      float a = input_batch[ic * input_length] * s_weights[ic * kernel_size];
      float b = input_batch[ic * input_length + 1] * s_weights[ic * kernel_size + 1];
      float c = input_batch[ic * input_length + 2] * s_weights[ic * kernel_size + 2];
      float d = input_batch[ic * input_length + 3] * s_weights[ic * kernel_size + 3];
      float e = input_batch[ic * input_length + 4] * s_weights[ic * kernel_size + 4];
      float f = input_batch[ic * input_length + 5] * s_weights[ic * kernel_size + 5];
      float g = input_batch[ic * input_length + 6] * s_weights[ic * kernel_size + 6];
      val += a + b + c + d + e + f + g;
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = fmaxf(val + s_bias, 0.0f);
  }
}

__global__ void conv1d4_norelu_3(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      float a = input_batch[ic * input_length] * s_weights[ic * kernel_size];
      float b = input_batch[ic * input_length + 1] * s_weights[ic * kernel_size + 1];
      float c = input_batch[ic * input_length + 2] * s_weights[ic * kernel_size + 2];
      val += a + b + c;
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = val + s_bias;  
  }
}

__global__ void conv1d4_relu_3(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      float a = input_batch[ic * input_length] * s_weights[ic * kernel_size];
      float b = input_batch[ic * input_length + 1] * s_weights[ic * kernel_size + 1];
      float c = input_batch[ic * input_length + 2] * s_weights[ic * kernel_size + 2];
      val += a + b + c;
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = fmaxf(val + s_bias, 0.0f);
  }
}

__global__ void conv1d5_norelu(
    float *input, float *weight, float *bias, float *output, int kernel_size, 
    int in_channels, int out_channels, int output_length
  ) {
  __shared__ float s_bias;
  extern __shared__ float s_weights[];

  int input_length = output_length + kernel_size - 1;
  int oc = blockIdx.x;
  int ol = threadIdx.x;

  // load bias
  if (ol == 0) {
    s_bias = bias[oc];
  }

  // load weight
  weight += oc * in_channels * kernel_size; // offset by oc
  int num_weights = kernel_size * in_channels;
  int load_per_th = CEIL(num_weights, blockDim.x);
  int load_begin = ol * load_per_th;
  int load_end = fminf(load_begin + load_per_th, num_weights);
  for (int i=load_begin; i<load_end; i++) {
    s_weights[i] = weight[i]; // weight (in_channels, kernel_size)
  }

  __syncthreads();

  int in_elems = input_length * in_channels;
  int out_elems = output_length * out_channels;
  input += ol;
  // compute and load input
  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    float *input_batch = input + b_idx * in_elems; // offset by batch
    float val = 0.0f;
    for (int ic=0; ic<in_channels; ic++) {
      // for (int ks=0; ks<kernel_size; ks++) {
      //   val += input_batch[ic * input_length + ks] * s_weights[ks + ic * kernel_size];
      //   // val = fmaf(input_batch[ic * input_length + ks], s_weights[ks + ic * kernel_size], val);
      // }
      float a = input_batch[ic * input_length] * s_weights[ic * kernel_size];
      float b = input_batch[ic * input_length + 1] * s_weights[ic * kernel_size + 1];
      a += b;
      float c = input_batch[ic * input_length + 2] * s_weights[ic * kernel_size + 2];
      float d = input_batch[ic * input_length + 3] * s_weights[ic * kernel_size + 3];
      c += d;
      float e = input_batch[ic * input_length + 4] * s_weights[ic * kernel_size + 4];
      float f = input_batch[ic * input_length + 5] * s_weights[ic * kernel_size + 5];
      e += f;
      float g = input_batch[ic * input_length + 6] * s_weights[ic * kernel_size + 6];
      val += a + c + e + g;
    }
    float *output_batch = output + b_idx * out_elems; // offset by batch
    output_batch[ol + oc * output_length] = val + s_bias;  
  }
}

/*
  [Gmem, non-batched]
  1D array access of Tensor (ignore dimension)
  num_tb = ceil(input->num_elem() / (size_tb * work_per_t)) ~ 35
  size_tb = SIZE_TB
  work_per_t = WPT
*/
__global__ void relu(float *input, float *output, int N) {
  int ofs = (blockIdx.x * blockDim.x + threadIdx.x) * WPT;
  // int N = input->num_elem();
  for (int ol=0; ol<WPT; ol++){
    int idx = ofs + ol;
    if (idx < N){
      if (input[idx] > 0.0f)
        output[idx] = input[idx];
      else {
        output[idx] = 0.0f;
      }
    }
  }
}

/*
  [Gmem, non-batched]
  2D array access of Tensor 
  
  1. Each thread is responsible for each channel
  2. TB size is fixed

  num_tb = ceil(output_channel / size_tb)
  size_tb = SIZE_TB
  work_per_t = IL (input_length) ~ OL (output_length)

  int IL = input->shape[2];
  int OC = output->shape[1];
  int OL = output->shape[2];
*/
__global__ void maxpool1d(
    float *input, float *output, int kernel_size, int stride, 
    int IL, int OL, int OC
  ) {
  int oc = blockIdx.x * blockDim.x + threadIdx.x;
  int ic_ofs = oc * IL;
  int oc_ofs = oc * OL;
  if (oc >= OC) return;

  for (int ol=0; ol<OL; ol++) {
    int il_idx = ol * stride;
    float mx = -1e99;
    for (int j=0; j<kernel_size; j++) {
      if (il_idx + j < IL) {
        float val = input[il_idx + ic_ofs + j];
        mx = fmaxf(mx, val);
      }
    }
    output[oc_ofs + ol] = mx;
  }
}

/*
  [Gmem, batched]
  2D array access of Tensor 

  ex) for the first layer
  1. kernel, stride is fixed to 3
  2. IL is fiexd to 1008
  3. OL is fixed to 336
  4. IC = OC = 256
  5. Each thread is responsible for 21 output element (16 * 21 = 336)
  6. So that, each channel is handled by 16 threads (16 * 21 = 336)
  7. Each thread block is responsible for 16 channel
  7. there are 128 threads in a thread block (16 * 16 = 256, SIZE_TB)
  8. there are 16 * WP_GPU threadblocks

  int OC = 256 * NBATCH;
*/
__global__ void maxpool1d_1(
    float *input, float *output, int IL, int OL, int in_per_thread, int out_per_thread,
    int channel_per_block, int thread_per_channel
  ) {
  int ch = channel_per_block * blockIdx.x + threadIdx.x / thread_per_channel;
  int col = threadIdx.x % thread_per_channel;
  int col_out = col * out_per_thread;
  int col_in = col * in_per_thread;

  input += ch * IL + col_in;
  output += ch * OL + col_out;

  for(int i=0; i<out_per_thread; i++) {
    float tmp[3];
    for(int j=0; j<3; j++) {
      tmp[j] = input[j];
    }
    float mx = fmaxf(tmp[0], tmp[1]);
    mx = fmaxf(mx, tmp[2]);
    output[i] = mx;
    input += 3;
  }
}

/*
  [Gmem, batched]
  2D array access of Tensor 

  ex) for the first layer
  1. kernel, stride is fixed to 3
  2. IL is fiexd to 1008
  3. OL is fixed to 336
  4. IC = OC = 256
  5. Each thread is responsible for 21 output element (16 * 21 = 336)
  6. So that, each channel is handled by 16 threads (16 * 21 = 336)
  7. Each thread block is responsible for 16 channel
  7. there are 128 threads in a thread block (16 * 16 = 256, SIZE_TB)
  8. there are 16 * WP_GPU threadblocks

  int OC = 256 * NBATCH;
*/
__global__ void maxpool1d_2(
    float *input, float *output, int IL, int OL, int in_per_thread, int out_per_thread,
    int channel_per_block, int thread_per_channel
  ) {
  int ch = channel_per_block * blockIdx.x + threadIdx.x / thread_per_channel;
  int col = threadIdx.x % thread_per_channel;
  int col_out = col * out_per_thread;
  int col_in = col * in_per_thread;

  input += ch * IL + col_in;
  output += ch * OL + col_out;

  for(int i=0; i<out_per_thread; i++) {
    float tmp[3];
    tmp[0] = input[0];
    tmp[1] = input[1];
    tmp[2] = input[2];
    float mx = fmaxf(tmp[0], tmp[1]);
    mx = fmaxf(mx, tmp[2]);
    output[i] = mx;
    input += 3;
  }
}

/*
  Just copy the data pointer
*/
void collapse(Tensor *input, Tensor *output) {
  output->buf = input->buf; // TODO, previous output buffer is leaked
}

/*
  [Gmem, non-batched]
  1D array access of 1D input
  
  1. Each thread is responsible for each channel
  2. TB size is fixed

  num_tb = ceil(output_channel / size_tb)
  size_tb = SIZE_TB
  work_per_t = IC (input_length)

  int IC = input->shape[1];
  int OC = output->shape[1];
*/
__global__ void linear(
    float *input, float *weight, float *bias, float *output,
    bool has_bias, int IC, int OC
  ) {
  int oc = blockIdx.x * blockDim.x + threadIdx.x;
  if (oc >= OC) return;

  float val = 0.0f;  
  for (int ol=0; ol<IC; ol++){
    val += input[ol] * weight[oc * IC + ol];
  }
  if (has_bias) val += bias[oc];
  output[oc] = val;
}

/*
  [Gmem, batched]
  2D register optimization of maxtrix multiplication
  
  1. weight is OC x IC matrix
  2. input is WP_GPU x IC matrix
  3. output is WP_GPU x OC matrix / row <-> col reversion at last
  4. work per thead is WP_GPU x BS_LINEAR

  assert (output_channel % BS_LINEAR) == 0
  assert (BS_LINEAR % WPT) == 0
  assert (WP_GPU % WPT) == 0

  num_tb = (output_channel / BS_LINEAR)
  size_tb = (BS_LINEAR / WPT) * (WP_GPU / WPT)
  work_per_t = IC (input_length)

  int IC = input->shape[1];
  int OC = output->shape[1];
*/
__global__ void linear_batch(
    float *input, float *weight, float *bias, float *output, int IC, int OC) {
    #ifdef ACTIVATE_ASSERT
      assert (OC % BS_LINEAR == 0);
      assert (BS_LINEAR % WPT == 0);
      assert (WP_GPU % WPT == 0);
    #endif

    __shared__ float input_s[WP_GPU][BS_LINEAR]; // (batch_idx, input_channel)
    __shared__ float weight_s[BS_LINEAR][BS_LINEAR]; // (output_channel, input_channel)
    __shared__ float bias_s[BS_LINEAR];

    float acc[WPT][WPT]; // (output_channel, batch_idx)
    int gid_x_base = (blockIdx.x * blockDim.x + threadIdx.x) * WPT;
    int id_y_base = threadIdx.y * WPT;

    // load bias
    if (id_y_base == 0) {
      for(int i=0; i<WPT; i++) {
        bias_s[threadIdx.x * WPT + i] = bias[gid_x_base + i];
      }
    }

    __syncthreads();

    // store bias as default output
    for(int i=0; i<WPT; i++) {
      for(int j=0; j<WPT; j++) {
        acc[i][j] = bias_s[threadIdx.x * WPT + i];
        // acc[i][j] = 0.0f;
      }
    }

    // tiling among input channel
    int tile_num = IC / BS_LINEAR;
    for (int tile_idx=0; tile_idx<tile_num; tile_idx++) {
      // load input and weight
      for (int i=0; i<WPT; i++) { // iterate over batch_idx
        for (int j=0; j<WPT; j++) { // iterate over input channel
          input_s[id_y_base + i][threadIdx.x * WPT + j] = 
            input[(id_y_base + i) * IC + tile_idx * BS_LINEAR + threadIdx.x * WPT + j];
        }
      }
      for (int i=0; i<WPT; i++) { // iterate over output channel
        for (int j=0; j<BS_LINEAR; j++) { // iterate over input channel
          weight_s[threadIdx.x * WPT + i][j] = 
            weight[(gid_x_base + i) * IC + tile_idx * BS_LINEAR + j];
        }
      }

      __syncthreads();

      // compute
      for (int i=0; i<WPT; i++) { // iterate over output channel
        for (int j=0; j<BS_LINEAR; j++) { // iterate over input channel
          float w_temp = weight_s[threadIdx.x * WPT + i][j];
          for (int k=0; k<WPT; k++) { // iterate over batch_idx
            acc[i][k] += input_s[id_y_base + k][j] * w_temp;
          }
        }
      }

      __syncthreads();
    }

    // store output
    for (int i=0; i<WPT; i++) { // iterate over batch_idx
      for (int j=0; j<WPT; j++) { // iterate over output channel
        float val = acc[j][i]; // indices are reversed 
        output[(id_y_base + i) * OC + gid_x_base + j] = 
          fmaxf(0.0f, val);
          // val;
      }
    }
}

/*
  [Gmem, batched]
  Since the previous linear_batch does not handle the long IC effectively,
  Gemm is used instead of matrix multiplication
  
  1. weight is OC x IC matrix
  2. input is WP_GPU x IC matrix
  3. output is WP_GPU x OC matrix / row <-> col reversion at last
  4. work per thead is WP_GPU x BS_LINEAR

  assert (output_channel % BS_LINEAR) == 0
  assert (BS_LINEAR % WPT) == 0
  assert (WP_GPU % WPT) == 0

  num_tb = (output_channel / BS_LINEAR)
  size_tb = (BS_LINEAR / WPT) * (WP_GPU / WPT)
  work_per_t = IC (input_length)

  int IC = input->shape[1];
  int OC = output->shape[1];
*/
__global__ void linear_batch2(
    float *input, float *weight, float *bias, float *output, int IC, int OC) {
  #ifdef ACTIVATE_ASSERT
    assert (OC % BS_LINEAR == 0);
    assert (BS_LINEAR % WPT == 0);
    assert (WP_GPU % WPT == 0);
  #endif
  float *A = weight;
  float *B = input;
  float *C = output;
  int M = OC;
  int K = IC;

  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;

  const uint n_result = BM * BN;
  const uint n_tb = n_result / (TM * TN);

  const int threadCol = threadIdx.x % (BN / TN);
  const int threadRow = threadIdx.x / (BN / TN);

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  __shared__ float bias_s[BM];

  int bias_per_th = BM / blockDim.x;
  for (int i = 0; i < bias_per_th; ++i) {
    bias_s[threadIdx.x * bias_per_th + i] = bias[cRow * BM + threadIdx.x * bias_per_th + i];
  }

  A += cRow * BM * K;
  // B += cCol * BN; // ori
  B += cCol * BN * K; // rev
  // C += cRow * BM * N + cCol * BN; // ori
  C += cCol * BN * M + cRow * BM; // rev

  const uint rowA = threadIdx.x / BK;
  const uint colA = threadIdx.x % BK;
  const uint rowB = threadIdx.x / BN;
  const uint colB = threadIdx.x % BN;

  const uint strideA = n_tb / BK;
  const uint strideB = n_tb / BN;

  float t_ret[TM * TN] = {0.0};
  float rM[TM] = {0.0};
  float rN[TN] = {0.0};

  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (uint ofs = 0; ofs < BM; ofs += strideA) {
      As[(rowA + ofs) * BK + colA] =
          A[(rowA + ofs) * K + colA];
    }
    for (uint ofs = 0; ofs < BK; ofs += strideB) {
      // Bs[(rowB + ofs) * BN + colB] = // ori
      //     B[(rowB + ofs) * N + colB];
      Bs[colB * BK + rowB + ofs] = // rev
          B[colB * K + rowB + ofs];
    }
    __syncthreads();

    A += BK;     
    // B += BK * N; // ori
    B += BK; // rev

    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      for (uint i = 0; i < TM; ++i) {
        rM[i] = As[(threadRow * TM + i) * BK + dotIdx];
      }
      for (uint i = 0; i < TN; ++i) {
        // rN[i] = Bs[dotIdx * BN + threadCol * TN + i];
        rN[i] = Bs[(threadCol * TN + i) * BK + dotIdx];
      }
      for (uint idx = 0; idx < TM; ++idx) {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
          t_ret[idx * TN + resIdxN] +=
              rM[idx] * rN[resIdxN];
        }
      }
    }
    __syncthreads();
  }

  for (uint idx = 0; idx < TM; ++idx) {
    for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
      // C[(threadRow * TM + idx) * N + threadCol * TN + resIdxN] = // ori
      C[(threadCol * TN + resIdxN) * M + threadRow * TM + idx] = // rev
        fmaxf(
          // fmaxf(t_ret[idx * TN + resIdxN] + bias_s[threadRow * TM + idx], 0.0f); // ori
          t_ret[idx * TN + resIdxN] + // ori
          // t_ret[resIdxN * TM + idx]; // rev
          bias_s[threadRow * TM + idx], 0.0f); // rev
    }
  }
}

/*
  Almost same as "linear_batch", but no relu and WPT and BS_LINEAR are the same
  num_tb = (output_channel / LAST_LINEAR_WPT_N_BS) ~> 1 (recommended)
*/
__global__ void linear_batch_last(
    float *input, float *weight, float *bias, float *output, int IC, int OC) {
    #ifdef ACTIVATE_ASSERT
      assert (OC % LAST_LINEAR_WPT_N_BS == 0);
    #endif

    __shared__ float input_s[WP_GPU][LAST_LINEAR_WPT_N_BS]; // (batch_idx, input_channel)
    __shared__ float weight_s[LAST_LINEAR_WPT_N_BS][LAST_LINEAR_WPT_N_BS]; // (output_channel, input_channel)
    __shared__ float bias_s[LAST_LINEAR_WPT_N_BS];

    float acc[LAST_LINEAR_WPT_N_BS][LAST_LINEAR_WPT_N_BS]; // (output_channel, batch_idx)
    int id_y_base = threadIdx.y * LAST_LINEAR_WPT_N_BS;

    // load bias
    for(int i=0; i<LAST_LINEAR_WPT_N_BS; i++) {
      bias_s[i] = bias[i];
    }

    __syncthreads();

    // store bias as default output
    for(int i=0; i<LAST_LINEAR_WPT_N_BS; i++) {
      for(int j=0; j<LAST_LINEAR_WPT_N_BS; j++) {
        acc[i][j] = bias_s[i];
      }
    }

    // tiling among input channel
    int tile_num = IC / LAST_LINEAR_WPT_N_BS;
    for (int tile_idx=0; tile_idx<tile_num; tile_idx++) {
      // load input and weight
      for (int i=0; i<LAST_LINEAR_WPT_N_BS; i++) { // iterate over batch_idx
        for (int j=0; j<LAST_LINEAR_WPT_N_BS; j++) { // iterate over input channel
          input_s[id_y_base + i][threadIdx.x * LAST_LINEAR_WPT_N_BS + j] = 
            input[(id_y_base + i) * IC + 
              tile_idx * LAST_LINEAR_WPT_N_BS + threadIdx.x * LAST_LINEAR_WPT_N_BS + j];
        }
      }
      for (int i=0; i<LAST_LINEAR_WPT_N_BS; i++) { // iterate over output channel
        for (int j=0; j<LAST_LINEAR_WPT_N_BS; j++) { // iterate over input channel
          weight_s[threadIdx.x * LAST_LINEAR_WPT_N_BS + i][j] = 
            weight[i * IC + tile_idx * LAST_LINEAR_WPT_N_BS + j];
        }
      }

      __syncthreads();

      // compute
      for (int i=0; i<LAST_LINEAR_WPT_N_BS; i++) { // iterate over output channel
        for (int j=0; j<LAST_LINEAR_WPT_N_BS; j++) { // iterate over input channel
          float w_temp = weight_s[threadIdx.x * LAST_LINEAR_WPT_N_BS + i][j];
          for (int k=0; k<LAST_LINEAR_WPT_N_BS; k++) { // iterate over batch_idx
            acc[i][k] += input_s[id_y_base + k][j] * w_temp;
          }
        }
      }

      __syncthreads();
    }

    // store output
    for (int i=0; i<LAST_LINEAR_WPT_N_BS; i++) { // iterate over batch_idx
      for (int j=0; j<LAST_LINEAR_WPT_N_BS; j++) { // iterate over output channel
        output[(id_y_base + i) * OC + j] = acc[j][i];
      }
    }
}

/*
  [Gmem, non-batched]
  Sequential access of Tensor (ignore dimension)
  num_tb = 1
  size_tb = 1
  work_per_t = input->num_elem()

  int N = input->num_elem();
*/
__global__ void mean_n_var(float *input, float *mean_p, float *var_p, int N) {
  float sum1 = 0.0f, sum2 = 0.0f;
  for (int ol = 0; ol < N; ++ol) {
      sum1 += input[ol];
      sum2 += input[ol] * input[ol];
  }
  *mean_p = sum1 / (float)N;
  *var_p = sum2 / (float)N - (*mean_p) * (*mean_p);
}

__device__ void warpReduce(volatile float *sdata, int tid) {
  sdata[tid] += sdata[tid + 32];
  sdata[tid] += sdata[tid + 16];
  sdata[tid] += sdata[tid + 8];
  sdata[tid] += sdata[tid + 4];
  sdata[tid] += sdata[tid + 2];
  sdata[tid] += sdata[tid + 1];
}

/*
  Reference (implemented until kernel 4)
  https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf

  [Gmem, non-batched]
  1D array access of Tensor (ignore dimension)
  num_tb = N / (SIZE_TB * 2)
  size_tb = SIZE_TB
  work_per_t = log2(SIZE_TB)

  int N = input->num_elem();
*/
__global__ void mean_n_var_lv0(float *input, float *sums, float *vars, int N) {
  __shared__ float p_sum[SIZE_TB];
  __shared__ float p_var[SIZE_TB];

  int tid = threadIdx.x;
  int gid = blockIdx.x * (blockDim.x * 2) + threadIdx.x; // TODO: first add during load
  p_sum[tid] = (gid < N) ? input[gid] : 0.0f;
  p_var[tid] = (gid < N) ? (input[gid]) * (input[gid]) : 0.0f;
  p_sum[tid] += (gid + blockDim.x < N) ? input[gid + blockDim.x] : 0.0f;
  p_var[tid] += (gid + blockDim.x < N) ? (input[gid + blockDim.x]) * (input[gid + blockDim.x]) : 0.0f;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
    if (tid < s && gid + s < N) {
      p_sum[tid] += p_sum[tid + s];
      p_var[tid] += p_var[tid + s];
    }
    __syncthreads();
  }

  if (tid < 32) warpReduce(p_sum, tid);
  if (tid < 32) warpReduce(p_var, tid);

  if (tid == 0) {
    sums[blockIdx.x] = p_sum[0];
    vars[blockIdx.x] = p_var[0];
  }
}

/*
  [Gmem, non-batched]
  1D array access of partial sum
  num_tb = 1
  size_tb = SIZE_TB_PSUM
  work_per_t = ?

  output1 and output2 are mean of sum and var (float[1])
  int N = input->num_elem(); (# of threadblock of mean_n_var_lv0)
  int denominator = N of mean_n_var_lv0
*/
__global__ void mean_n_var_lv1(
    float *input1, float *input2, float *output1, float *output2, int N, int denominator
  ) {
  #ifdef ACTIVATE_ASSERT
    assert(N <= SIZE_TB_PSUM);
  #endif

  __shared__ float p_sum[SIZE_TB_PSUM];
  __shared__ float p_var[SIZE_TB_PSUM];

  int tid = threadIdx.x;
  p_sum[tid] = (tid < N) ? input1[tid] : 0.0f;
  p_var[tid] = (tid < N) ? input2[tid] : 0.0f;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s && tid + s < N) {
      p_sum[tid] += p_sum[tid + s];
      p_var[tid] += p_var[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    *output1 = p_sum[0] / denominator;
    *output2 = sqrtf(p_var[0] / denominator - (*output1) * (*output1));
  }
}

/*
  https://oneflow2020.medium.com/how-to-implement-an-efficient-layernorm-cuda-kernel-oneflow-performance-optimization-731e91a285b8
  
  [Gmem, non-batched]
  1D array access of Tensor (ignore dimension)
  num_tb = ceil(input->num_elem() / (size_tb * work_per_t)) ~ 35
  size_tb = SIZE_TB
  work_per_t = WPT

  relu is applied after layernorm

  int N = input->num_elem();
*/
__global__ void layernorm(
    float *input, float *gamma, float *beta, float *output,
    float *mean_p, float *stdv_p, int N
  ) {
  float mean = *mean_p;
  float stdv = *stdv_p;
  int ofs = (blockIdx.x * blockDim.x + threadIdx.x) * WPT;

  for (int ol=0; ol<WPT; ol++){
    int idx = ofs + ol;
    if (idx < N) {
      float temp = (input[idx] - mean) / stdv * gamma[idx] + beta[idx];
      output[idx] = fmaxf(0.0f, temp);
    }
  }
}

/*
  [Gmem, batched]
  1D array access of Tensor (ignore dimension)
  num_tb = (input->single_elem() / (SIZE_TB * WPT_LAYERN)) ~ 35
  size_tb = SIZE_TB
  work_per_t = WP_GPU * WPT_LAYERN

  relu is applied after layernorm

  int N = input->num_elem();
*/
__global__ void layernorm2(
    float *input, float *gamma, float *beta, float *output,
    float *mean_p, float *stdv_p, int batch_elems
  ) {
  float mean[WP_GPU];
  float stdv[WP_GPU];
  float r_beta[WPT_LAYERN];
  float r_gamma[WPT_LAYERN];

  int ol_begin = (blockIdx.x * blockDim.x + threadIdx.x) * WPT_LAYERN;

  for (int i=0; i<WP_GPU; i++) {
    mean[i] = mean_p[i];
    stdv[i] = stdv_p[i];
  }

  beta += ol_begin;
  gamma += ol_begin;
  for (int i=0; i<WPT_LAYERN; i++) {
    r_beta[i] = beta[i];
    r_gamma[i] = gamma[i];
  }

  for (int b_idx=0; b_idx < WP_GPU; b_idx++) {
    for (int ol=0; ol<WPT_LAYERN; ol++) {
      int idx = b_idx * batch_elems + ol + ol_begin;
      float temp = (input[idx] - mean[b_idx]) / stdv[b_idx] * r_gamma[ol] + r_beta[ol];
      output[idx] = fmaxf(0.0f, temp);
    }
  }
}

/*
  [Gmem, non-batched]
  1D array access of Tensor (ignore dimension)
  num_tb = 1
  size_tb = 1
  work_per_t = input->num_elem()

  int N = input->num_elem()
*/
__global__ void max_idx(float *input, float *output, int N) {
  float mx = -1e99;
  float mx_idx = 0.0f;
  for (int ol = 0; ol < N; ++ol) {
    if (input[ol] > mx) {
      mx = input[ol];
      mx_idx = ol;
    }
  }
  *output = mx_idx;
}

// load the parameter binary file and store parameters into Tensors
// Only the first process (root, mpi_rank == 0) has the parameter
// You must broadcast it to the others
void initialize_classifier(float *parameter, int N) {
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);

  for (int i=0; i<NBATCH; i++) {
    MPI_Comm_split(MPI_COMM_WORLD, i, mpi_rank, &buf_scat[i]);
    MPI_Comm_split(MPI_COMM_WORLD, i, mpi_rank, &buf_gath[i]);
  }

  if (mpi_rank == 0) {
    printf("printing paralellization paramters\n");
    printf("WP_NODE: %d\n", WP_NODE);
    printf("WP_BATCH_LOOP: %d\n", WP_BATCH_LOOP);
    printf("WP_BATCH: %d\n", WP_BATCH);
    printf("WP_GPU: %d\n", WP_GPU);
    printf("NBATCH: %d\n", NBATCH);
    printf("BM: %d\n", BM);
    printf("BN: %d\n", BN);
    printf("BK: %d\n", BK);
    printf("TM: %d\n", TM);
    printf("TN: %d\n", TN);
    printf("SIZE_TB: %d\n", SIZE_TB);
    printf("WPT: %d\n", WPT);
    printf("WPT_LAYERN: %d\n", WPT_LAYERN);
  }

  for (int j=0; j<NGPU; j++) {
    n_begin[j] = WP_GPU * j;
  }

  for (int i=0; i<NBATCH; i++) {
    scatter_called[i] = false;
    CHECK_ERROR(cudaMallocHost((void **)&input_host[i], sizeof(float) * NUM_BATCH_ELEM));
    CHECK_ERROR(cudaMallocHost((void **)&output_host[i], sizeof(float) * WP_BATCH));
  }

  if (mpi_rank != 0) {
    int parameter_size = OFFSET21 + 4;
    parameter_host = (float *)malloc(sizeof(float) * parameter_size);
  } else {
    parameter_host = parameter;
  }

  MPI_Bcast(parameter_host, OFFSET21 + 4, MPI_FLOAT, 0, MPI_COMM_WORLD);

  for(int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    CHECK_ERROR(cudaStreamCreate(&streams[i]));
    for (int j=0; j<NBATCH; j++) {
      CHECK_ERROR(cudaEventCreate(&d2h_evt[j][i]));
      input_device[j][i] = new Tensor({WP_GPU, VOCAB_SIZE, MAX_LENGTH});
      output_device[j][i] = new Tensor({WP_GPU});
      d2h_called[j][i] = false;
    }

    w_conv1[i] = new Tensor({256, 70, 7}, parameter_host + OFFSET0);
    b_conv1[i] = new Tensor({256}, parameter_host + OFFSET1);
    gamma_conv1[i] = new Tensor({256, 1008}, parameter_host + OFFSET2);
    beta_conv1[i] = new Tensor({256, 1008}, parameter_host + OFFSET3);
    w_conv2[i] = new Tensor({256, 256, 7}, parameter_host + OFFSET4);
    b_conv2[i] = new Tensor({256}, parameter_host + OFFSET5);
    w_conv3[i] = new Tensor({256, 256, 3}, parameter_host + OFFSET6);
    b_conv3[i] = new Tensor({256}, parameter_host + OFFSET7);
    w_conv4[i] = new Tensor({256, 256, 3}, parameter_host + OFFSET8);
    b_conv4[i] = new Tensor({256}, parameter_host + OFFSET9);
    w_conv5[i] = new Tensor({256, 256, 3}, parameter_host + OFFSET10);
    b_conv5[i] = new Tensor({256}, parameter_host + OFFSET11);
    w_conv6[i] = new Tensor({256, 256, 3}, parameter_host + OFFSET12);
    b_conv6[i] = new Tensor({256}, parameter_host + OFFSET13);
    gamma_conv6[i] = new Tensor({256, 102}, parameter_host + OFFSET14);
    beta_conv6[i] = new Tensor({256, 102}, parameter_host + OFFSET15);
    w_fc1[i] = new Tensor({1024, 8704}, parameter_host + OFFSET16);
    b_fc1[i] = new Tensor({1024}, parameter_host + OFFSET17);
    w_fc2[i] = new Tensor({1024, 1024}, parameter_host + OFFSET18);
    b_fc2[i] = new Tensor({1024}, parameter_host + OFFSET19);
    w_fc3[i] = new Tensor({4, 1024}, parameter_host + OFFSET20);
    b_fc3[i] = new Tensor({4}, parameter_host + OFFSET21);

    a_conv1[i] = new Tensor({WP_GPU, 256, 1008});
    a_conv1_test[i] = new Tensor({WP_GPU, 256, 1008});
    a_relu1[i] = new Tensor({WP_GPU, 256, 1008});
    a_pool1[i] = new Tensor({WP_GPU, 256, 336});
    a_relu2[i] = new Tensor({WP_GPU, 256, 330});
    a_pool2[i] = new Tensor({WP_GPU, 256, 110});
    a_relu3[i] = new Tensor({WP_GPU, 256, 108});
    a_relu4[i] = new Tensor({WP_GPU, 256, 106});
    a_relu5[i] = new Tensor({WP_GPU, 256, 104});
    a_conv6[i] = new Tensor({WP_GPU, 256, 102});
    a_relu6[i] = new Tensor({WP_GPU, 256, 102});
    a_pool6[i] = new Tensor({WP_GPU, 256, 34});
    a_collapse[i] = new Tensor({WP_GPU, 8704});
    a_relu7[i] = new Tensor({WP_GPU, 1024});
    a_relu8[i] = new Tensor({WP_GPU, 1024});
    a_linear3[i] = new Tensor({WP_GPU, 4});

    p_sums[i] = new Tensor({WP_GPU, SIZE_TB_PSUM});
    p_sqsums[i] = new Tensor({WP_GPU, SIZE_TB_PSUM});
    mean[i] = new Tensor({WP_GPU});
    stdv[i] = new Tensor({WP_GPU});
  }

  for(int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    CHECK_ERROR(cudaDeviceSynchronize());
  }
}

// Free all dynamically allocated variables
void finalize_classifier() {
  for (int i=0; i<NBATCH; i++) {
    CHECK_ERROR(cudaFreeHost(input_host[i]));
    CHECK_ERROR(cudaFreeHost(output_host[i]));
    MPI_Comm_free(&buf_scat[i]);
    MPI_Comm_free(&buf_gath[i]);
  }
  for (int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    CHECK_ERROR(cudaStreamDestroy(streams[i]));   
    for (int j=0; j<NBATCH; j++) {
      CHECK_ERROR(cudaEventDestroy(d2h_evt[j][i]));   
      delete input_device[j][i];
      delete output_device[j][i];
    }

    delete w_conv1[i];
    delete b_conv1[i];
    delete w_conv2[i];
    delete b_conv2[i];
    delete w_conv3[i];
    delete b_conv3[i];
    delete w_conv4[i];
    delete b_conv4[i];
    delete w_conv5[i];
    delete b_conv5[i];
    delete w_conv6[i];
    delete b_conv6[i];
    delete w_fc1[i];
    delete b_fc1[i];
    delete w_fc2[i];
    delete b_fc2[i];
    delete w_fc3[i];
    delete b_fc3[i];
    delete gamma_conv1[i];
    delete gamma_conv6[i];
    delete beta_conv1[i];
    delete beta_conv6[i];

    delete a_conv1[i];
    delete a_conv1_test[i];
    delete a_relu1[i];
    delete a_pool1[i];
    delete a_relu2[i];
    delete a_pool2[i];
    delete a_relu3[i];
    delete a_relu4[i];
    delete a_relu5[i];
    delete a_conv6[i];
    delete a_relu6[i];
    delete a_pool6[i];
    delete a_relu7[i];
    delete a_relu8[i];
    delete a_linear3[i];

    delete p_sums[i];
    delete p_sqsums[i];
    delete mean[i];
    delete stdv[i];
  }

  if (mpi_rank != 0) {
    free(parameter_host);
  }

  for(int i=0; i<NGPU; i++) {
    CHECK_ERROR(cudaSetDevice(i));
    CHECK_ERROR(cudaDeviceSynchronize());
  }
}

void compare(float *t1, float *t2, int N) {
  float _t1, _t2;
  for (int i=0; i<N; i++) {
    CHECK_ERROR(cudaMemcpy(&_t1, t1 + i, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_ERROR(cudaMemcpy(&_t2, t2 + i, sizeof(float), cudaMemcpyDeviceToHost));
    if (abs(_t1 - _t2) > 1e-5) {
      printf("Error on %dth item: %f != %f\n", i, _t1, _t2);
      exit(1);
    }  
  }
  printf("Correct: %f == %f\n", _t1, _t2);
}

void inspect(float *t, int N, string msg) {
  float *_t = (float *)malloc(sizeof(float) * N);
  CHECK_ERROR(cudaMemcpy(_t, t, sizeof(float) * N, cudaMemcpyDeviceToHost));
  printf("[%s]Inspect: ", msg.c_str());
  for (int i=0; i<N; i++) {
    printf("%.2f ", _t[i]);
  }
  printf("\n");
  free(_t);
}