#include <math.h>
#include <mpi.h>
#include <cassert>

#include "classifier.h"
#include "util.h"

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

static int mpi_rank, mpi_world_size;
#define MAX_SAMPLE_NUM 8192
#define NCLASSES 4
#define NSTREAM 4
#define NGPU 4
#define BATCH 1024
#define TOTAL_BATCH (MAX_SAMPLE_NUM/BATCH)
#define NUM_DISTRIBUTED_BATCH 2
#define MAX_INPUT_SIZE 8912896
#define NUM_OPERANDS 5

static int ngpu;
static cudaEvent_t read_events[NGPU];
static cudaStream_t streams[NGPU], read_streams[NGPU], compress_streams[NGPU][NSTREAM];
static float *gpu_mem[NUM_OPERANDS][NGPU];
static float *input_mem[NGPU][NSTREAM];
static int *compressed_mem[NGPU][NSTREAM];
static int Mbegin[NGPU], Mend[NGPU];

// Multi-dimensional matrix containing fp32 elements
struct Tensor {
  Tensor(std::vector<int> shape_, bool input_tensor);
  Tensor(std::vector<int> shape_, float *buf_, bool input_tensor);
  ~Tensor();
  int num_elem();
  void fill_zeros();
  void load_data(float* buf_);

  float *buf;
  float *gpu_buf[NGPU];
  
  int ndim = 0;
  int shape[4];
};

struct IntTensor {
  IntTensor(std::vector<int> shape_, bool input_tensor);
  IntTensor(std::vector<int> shape_, int *buf_, bool input_tensor);
  ~IntTensor();
  int num_elem();
  void fill_zeros();
  void load_data(int* buf_);

  int *buf;
  int *gpu_buf[NGPU];
  
  int ndim = 0;
  int shape[4];
};

Tensor::Tensor(std::vector<int> shape_, bool input_tensor = true) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  CHECK_CUDA(cudaMallocHost((void **)&buf, sizeof(float) * N_));
  if(input_tensor) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(float)));
    }
  }
  else {
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), N_ * sizeof(float)));
    }
  }
}

IntTensor::IntTensor(std::vector<int> shape_, bool input_tensor = true) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  CHECK_CUDA(cudaMallocHost((void **)&buf, sizeof(int) * N_));
  MPI_Bcast(buf, N_, MPI_INT, 0, MPI_COMM_WORLD);    
  if(input_tensor) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(int)));
    }
  }
  else {
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), N_ * sizeof(int)));
    }
  }
}

Tensor::Tensor(std::vector<int> shape_, float *buf_, bool input_tensor = false) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  CHECK_CUDA(cudaMallocHost((void **)&buf, sizeof(float) * N_));

  if(mpi_rank==0)
    for (int n = 0; n < N_; ++n) { buf[n] = buf_[n]; }
  MPI_Bcast(buf, N_, MPI_FLOAT, 0, MPI_COMM_WORLD);  

  if(input_tensor) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(float)));
        cudaMemcpyAsync(gpu_buf[i], &buf[Mbegin[i] * elem_per_batch], elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(float), cudaMemcpyHostToDevice, streams[i]);
    }
  }
  else {
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), N_ * sizeof(float)));
        cudaMemcpy(gpu_buf[i], buf, N_ * sizeof(float), cudaMemcpyHostToDevice);
    }
  }
}

IntTensor::IntTensor(std::vector<int> shape_, int *buf_, bool input_tensor = false) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  CHECK_CUDA(cudaMallocHost((void **)&buf, sizeof(int) * N_));

  if(mpi_rank==0)
    for (int n = 0; n < N_; ++n) { buf[n] = buf_[n]; }
  MPI_Bcast(buf, N_, MPI_INT, 0, MPI_COMM_WORLD);    

  if(input_tensor) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(int)));
        cudaMemcpyAsync(gpu_buf[i], &buf[Mbegin[i] * elem_per_batch], elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(int), cudaMemcpyHostToDevice, streams[i]);
    }
  }
  else {
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaMalloc((void **)&(this->gpu_buf[i]), N_ * sizeof(int)));
        cudaMemcpy(gpu_buf[i], buf, N_ * sizeof(int), cudaMemcpyHostToDevice);
    }
  }
}

Tensor::~Tensor() {
  if (buf != nullptr) cudaFreeHost(buf);
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    if (gpu_buf[i] != nullptr) cudaFree(gpu_buf[i]);
  }
}

IntTensor::~IntTensor() {
  if (buf != nullptr) cudaFreeHost(buf);
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    if (gpu_buf[i] != nullptr) cudaFree(gpu_buf[i]);
  }
}

void Tensor::load_data(float* buf_) {
    int elem_per_batch = num_elem() / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaMemcpyAsync(gpu_buf[i], &buf_[Mbegin[i] * elem_per_batch], elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(float), cudaMemcpyHostToDevice, read_streams[i]);
        cudaEventRecord(read_events[i], read_streams[i]);
        cudaStreamWaitEvent(streams[i], read_events[i]);
    }
}

void IntTensor::load_data(int* buf_) {
    int elem_per_batch = num_elem() / BATCH;
    for(int i=0; i<NGPU; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaMemcpyAsync(gpu_buf[i], &buf_[Mbegin[i] * elem_per_batch], elem_per_batch * (Mend[i] - Mbegin[i]) * sizeof(int), cudaMemcpyHostToDevice, read_streams[i]);
        cudaEventRecord(read_events[i], read_streams[i]);
        cudaStreamWaitEvent(streams[i], read_events[i]);
    }
}

int Tensor::num_elem() {
  int sz = 1;
  for (int i = 0; i < ndim; ++i) { sz *= shape[i]; }
  return sz;
}

int IntTensor::num_elem() {
  int sz = 1;
  for (int i = 0; i < ndim; ++i) { sz *= shape[i]; }
  return sz;
}

void Tensor::fill_zeros() {
  int N_ = num_elem();
  for (int n = 0; n < N_; ++n) { buf[n] = 0.0; }
}

void IntTensor::fill_zeros() {
  int N_ = num_elem();
  for (int n = 0; n < N_; ++n) { buf[n] = 0.0; }
}

// Parameters
IntTensor *inputs, *compressed;
Tensor *w_conv1, *w_conv2, *w_conv3, *w_conv4, *w_conv5, *w_conv6, *b_conv1,
    *b_conv2, *b_conv3, *b_conv4, *b_conv5, *b_conv6, *w_fc1, *w_fc2, *w_fc3,
    *b_fc1, *b_fc2, *b_fc3, *gamma_conv1, *beta_conv1, *gamma_conv6, *beta_conv6, *outputs;

// Activations
Tensor *a_conv1, *a_layernorm1, *a_relu1, *a_pool1;
Tensor *a_conv2, *a_relu2, *a_pool2;
Tensor *a_conv3, *a_relu3;
Tensor *a_conv4, *a_relu4;
Tensor *a_conv5, *a_relu5;
Tensor *a_conv6, *a_layernorm6, *a_relu6, *a_pool6;
Tensor *a_collapse;
Tensor *a_linear1, *a_relu7;
Tensor *a_linear2, *a_relu8;
Tensor *a_linear3;
float* output_tmp;
// Operations
void compress(float *input_buf, IntTensor *output, int N);
void conv1d_lookup(IntTensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int padding, int dilation, bool has_bias, int follow_relu, int offset);
void conv1d(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int padding, int dilation, bool has_bias, int follow_relu);
void conv1d_7(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int padding, int dilation, bool has_bias, int follow_relu);
void relu(Tensor *input, Tensor *output);
void maxpool1d(Tensor *input, Tensor *output, int kernel_size, int stride);
void collapse(Tensor *input, Tensor *output);
void linear(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            bool has_bias);
void layernorm(Tensor *input, Tensor *gamma, Tensor *beta, Tensor *output);
void argmax(Tensor* input, Tensor* output, int offset);

void sync_stream() {
    for (int i = 0; i < ngpu; i++) {
        cudaSetDevice(i);
        cudaStreamSynchronize(streams[i]);
    }
}

void sync_bufs(Tensor* t) {
    int elem_per_batch = t->num_elem() / BATCH;
    for(int i=0; i<ngpu; i++) {
        cudaSetDevice(i);
        CHECK_CUDA(cudaMemcpyAsync(&(t->buf[Mbegin[i] * elem_per_batch]),
                                    t->gpu_buf[i],
                                    (Mend[i] - Mbegin[i]) * elem_per_batch * sizeof(float),
                                    cudaMemcpyDeviceToHost, streams[i]));
    }
    sync_stream();
}

void sync_bufs_compress(IntTensor* t, int N) {
    int MbeginC[NGPU][NSTREAM], MendC[NGPU][NSTREAM];
    for (int i = 0; i < ngpu; i++) {
        for(int j=0; j<NSTREAM; j++) {
            MbeginC[i][j] = BATCH / (ngpu*NSTREAM) * (i*NSTREAM+j);
            MendC[i][j] = BATCH / (ngpu*NSTREAM) * (i*NSTREAM+j + 1);
            if (i*NSTREAM+j == (ngpu*NSTREAM) - 1) MendC[i][j] = BATCH;
        }
    }
    int elem_per_batch = N / BATCH;
    for(int i=0; i<ngpu; i++) {
        cudaSetDevice(i);
        for(int j=0; j<NSTREAM; j++) {
            CHECK_CUDA(cudaMemcpyAsync(&(t->buf[MbeginC[i][j] * elem_per_batch]),
                                        compressed_mem[i][j],
                                        (MendC[i][j] - MbeginC[i][j]) * elem_per_batch * sizeof(int),
                                        cudaMemcpyDeviceToHost, compress_streams[i][j]));
        }
    }
    for (int i = 0; i < ngpu; i++) {
        for(int j=0; j<NSTREAM; j++) {
            cudaSetDevice(i);
            cudaStreamSynchronize(compress_streams[i][j]);
        }
    }
}

void sync_bufs_custom(Tensor* t, int N_) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<ngpu; i++) {
        cudaSetDevice(i);
        CHECK_CUDA(cudaMemcpyAsync(&(t->buf[Mbegin[i] * elem_per_batch]),
                                    t->gpu_buf[i],
                                    (Mend[i] - Mbegin[i]) * elem_per_batch * sizeof(float),
                                    cudaMemcpyDeviceToHost, streams[i]));
    }
    sync_stream();
}


void sync_bufs_custom(IntTensor* t, int N_) {
    int elem_per_batch = N_ / BATCH;
    for(int i=0; i<ngpu; i++) {
        cudaSetDevice(i);
        CHECK_CUDA(cudaMemcpyAsync(&(t->buf[Mbegin[i] * elem_per_batch]),
                                    t->gpu_buf[i],
                                    (Mend[i] - Mbegin[i]) * elem_per_batch * sizeof(int),
                                    cudaMemcpyDeviceToHost, streams[i]));
    }
    sync_stream();
}

void classifier(float *input_, float *output_, int N) {
//   outputs->buf = output_;
  // input: N, MAX_LENGTH, VOCAB_SIZE
  if(mpi_rank == 0) {
    compress(input_, compressed, N);
    sync_bufs_compress(compressed, N * MAX_LENGTH);
  }

  if (mpi_rank == 0) {
    for (int n = 0; n < (TOTAL_BATCH - 3*NUM_DISTRIBUTED_BATCH)*BATCH; n+=BATCH) {  // N input sentences

        // Load one input sentence from input
        inputs->load_data(compressed->buf + n * MAX_LENGTH);

        // Conv block 1 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d_lookup(inputs, w_conv1, b_conv1, a_conv1, 1, 0, 1, true, 0, n);
        for(int i=0; i<ngpu; i++) {
            CHECK_CUDA(cudaSetDevice(i));
            cudaEventRecord(read_events[i], streams[i]);
            cudaStreamWaitEvent(read_streams[i], read_events[i]);
        }
        layernorm(a_conv1, gamma_conv1, beta_conv1, a_layernorm1);
        relu(a_layernorm1, a_relu1);
        maxpool1d(a_relu1, a_pool1, 3, 3);

        // Conv block 2 : Conv1d + ReLU + MaxPool1d
        conv1d_7(a_pool1, w_conv2, b_conv2, a_conv2, 1, 0, 1, true, 1);
        maxpool1d(a_conv2, a_pool2, 3, 3);

        // Conv block 3 : Conv1d + ReLU
        conv1d(a_pool2, w_conv3, b_conv3, a_conv3, 1, 0, 1, true, 1);

        // Conv block 4 : Conv1d + ReLU
        conv1d(a_conv3, w_conv4, b_conv4, a_conv4, 1, 0, 1, true, 1);

        // Conv block 5 : Conv1d + ReLU
        conv1d(a_conv4, w_conv5, b_conv5, a_conv5, 1, 0, 1, true, 1);

        // Conv block 6 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d(a_conv5, w_conv6, b_conv6, a_conv6, 1, 0, 1, true, 0);
        layernorm(a_conv6, gamma_conv6, beta_conv6, a_layernorm6);
        relu(a_layernorm6, a_relu6);
        maxpool1d(a_relu6, a_pool6, 3, 3);

        // Collapse
        collapse(a_pool6, a_collapse);

        // FC block 1 : Linear + ReLU
        linear(a_collapse, w_fc1, b_fc1, a_linear1, true);
        relu(a_linear1, a_relu7);

        // FC block 2 : Linear + ReLU
        linear(a_relu7, w_fc2, b_fc2, a_linear2, true);
        relu(a_linear2, a_relu8);

        // FC block 3 : Linear
        linear(a_relu8, w_fc3, b_fc3, a_linear3, true);

        argmax(a_linear3, outputs, n);
        
    }  // end N input sentences loop
  }    // if mpi_rank == 0
  int sendcount[4] = {0, NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH, NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH, NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH};
  const int displs[4] = {0, 0, NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH, 2*NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH};
  MPI_Scatterv(compressed->buf + (TOTAL_BATCH - 3*NUM_DISTRIBUTED_BATCH)*BATCH*MAX_LENGTH, sendcount, displs, MPI_INT, compressed->buf, NUM_DISTRIBUTED_BATCH*BATCH*MAX_LENGTH, MPI_INT, 0, MPI_COMM_WORLD);

  if (mpi_rank != 0) {
    for (int n = 0; n < NUM_DISTRIBUTED_BATCH*BATCH; n+=BATCH) {  // N input sentences

        // Load one input sentence from input
        inputs->load_data(compressed->buf + n * MAX_LENGTH);

        // Conv block 1 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d_lookup(inputs, w_conv1, b_conv1, a_conv1, 1, 0, 1, true, 0, n);
        for(int i=0; i<ngpu; i++) {
            CHECK_CUDA(cudaSetDevice(i));
            cudaEventRecord(read_events[i], streams[i]);
            cudaStreamWaitEvent(read_streams[i], read_events[i]);
        }
        layernorm(a_conv1, gamma_conv1, beta_conv1, a_layernorm1);
        relu(a_layernorm1, a_relu1);
        maxpool1d(a_relu1, a_pool1, 3, 3);

        // Conv block 2 : Conv1d + ReLU + MaxPool1d
        conv1d_7(a_pool1, w_conv2, b_conv2, a_conv2, 1, 0, 1, true, 1);
        maxpool1d(a_conv2, a_pool2, 3, 3);

        // Conv block 3 : Conv1d + ReLU
        conv1d(a_pool2, w_conv3, b_conv3, a_conv3, 1, 0, 1, true, 1);

        // Conv block 4 : Conv1d + ReLU
        conv1d(a_conv3, w_conv4, b_conv4, a_conv4, 1, 0, 1, true, 1);

        // Conv block 5 : Conv1d + ReLU
        conv1d(a_conv4, w_conv5, b_conv5, a_conv5, 1, 0, 1, true, 1);

        // Conv block 6 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d(a_conv5, w_conv6, b_conv6, a_conv6, 1, 0, 1, true, 0);
        layernorm(a_conv6, gamma_conv6, beta_conv6, a_layernorm6);
        relu(a_layernorm6, a_relu6);
        maxpool1d(a_relu6, a_pool6, 3, 3);

        // Collapse
        collapse(a_pool6, a_collapse);

        // FC block 1 : Linear + ReLU
        linear(a_collapse, w_fc1, b_fc1, a_linear1, true);
        relu(a_linear1, a_relu7);

        // FC block 2 : Linear + ReLU
        linear(a_relu7, w_fc2, b_fc2, a_linear2, true);
        relu(a_linear2, a_relu8);

        // FC block 3 : Linear
        linear(a_relu8, w_fc3, b_fc3, a_linear3, true);

        argmax(a_linear3, outputs, n);
        
    }
  }
    int Np = (mpi_rank==0) ? ((TOTAL_BATCH - 3*NUM_DISTRIBUTED_BATCH)*BATCH) : (NUM_DISTRIBUTED_BATCH*BATCH);
    sync_bufs_custom(outputs, Np);
    for (int i=0; i<ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaDeviceSynchronize();
    }
    // sync_stream();
    #pragma omp parallel num_threads(4)
    for(int i=0; i<Np; i+=BATCH) {
        for(int j=0; j<ngpu; j++) {
            for(int k=0; k<BATCH/ngpu; k++) {
                int idx = j * Np/ngpu + (i/ngpu) + k; // gpu 자리가 바뀌면 N/ngpu 만큼 앞으로, batch가 바뀌면 i/ngpu 만큼 앞으로, 거기에 K
                if(mpi_rank == 0)
                    output_[i + j*(BATCH/ngpu) + k] = outputs->buf[idx];
                else
                    output_tmp[i + j*(BATCH/ngpu) + k] = outputs->buf[idx];
            }
        }
    }
    int g_recvcount[4] = {0, NUM_DISTRIBUTED_BATCH*BATCH, NUM_DISTRIBUTED_BATCH*BATCH, NUM_DISTRIBUTED_BATCH*BATCH};
    const int g_displs[4] = {0, 0, NUM_DISTRIBUTED_BATCH*BATCH, 2*NUM_DISTRIBUTED_BATCH*BATCH};
    MPI_Gatherv(output_tmp, NUM_DISTRIBUTED_BATCH*BATCH, MPI_FLOAT, output_ + Np, g_recvcount, g_displs, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

__global__ void compress_kernel(const float* input_buf, int* output_buf, int N) {
    int l = blockDim.x * blockIdx.x + threadIdx.x;
    int b = blockDim.y * blockIdx.y + threadIdx.y;
    // input_buf: N, VOCAB_SIZE, MAX_LENGTH
    // output_buf: N, MAX_LENGTH
    if(b >= N || l >= MAX_LENGTH)
        return;
    int ans = -1;
    for(int i=0; i<VOCAB_SIZE; i++) {
        if(input_buf[b*VOCAB_SIZE*MAX_LENGTH + i * MAX_LENGTH + l] > 1e-7) {
            ans = i;
        }
    }
    output_buf[b*MAX_LENGTH + l] = ans;
}


void compress(float *input_buf, IntTensor *output, int N) {
  int MbeginC[NGPU][NSTREAM], MendC[NGPU][NSTREAM];
  for (int i = 0; i < ngpu; i++) {
    for(int j=0; j<NSTREAM; j++) {
        MbeginC[i][j] = N / (ngpu*NSTREAM) * (i*NSTREAM+j);
        MendC[i][j] = N / (ngpu*NSTREAM) * (i*NSTREAM+j+1);
        if (i*NSTREAM+j == (ngpu*NSTREAM) - 1) MendC[i][j] = N;
    }
  }
//   printf("%d\n", CONV_W);
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    for(int j=0; j<NSTREAM; j++) {
        CHECK_CUDA(cudaMemcpyAsync(input_mem[i][j], &input_buf[MbeginC[i][j] * VOCAB_SIZE * MAX_LENGTH], VOCAB_SIZE * MAX_LENGTH * (MendC[i][j] - MbeginC[i][j]) * sizeof(float), cudaMemcpyHostToDevice, compress_streams[i][j]));
        dim3 blockDim(8, 1);
        dim3 gridDim((MAX_LENGTH + 8 - 1) / 8, (MendC[i][j]-MbeginC[i][j]));
        compress_kernel<<<gridDim, blockDim, 0, compress_streams[i][j]>>>(
            input_mem[i][j], compressed_mem[i][j], (MendC[i][j]-MbeginC[i][j]));
    }
  }
}

__global__ void conv1d_lookup_kernel(const int* input_buf, const float* weight, const float* bias, float* output, int B, int IC, int IL, int OC, int OL, int offset, int follow_relu) {
    const int KS = 7;
    // input_buf: B, MAX_LENGTH(=IL)
    // weight: OC, 70(=IC), KS
    // bias: OC
    // output: B, OC, MAX_LENGTH-KS+1
    int ol = blockIdx.x * blockDim.x + threadIdx.x, oc = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z * blockDim.z + threadIdx.z;
    if(ol >= OL || oc >= OC || b >= B) return;
    
    float val = 0.0f;
    for (int ks = 0; ks < KS; ++ks) {
        if(input_buf[b*MAX_LENGTH+ol+ks] >= 0)
            val += weight[oc * IC * KS + input_buf[b*MAX_LENGTH+ol+ks] * KS + ks];
    }
    val += bias[oc];
    if(follow_relu)
        output[b * OC * OL + oc * OL + ol] = max(val,0.f);
    else
        output[b * OC * OL + oc * OL + ol] = val;
}

void conv1d_lookup(IntTensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride, int padding, int dilation, bool has_bias, int follow_relu, int offset) {
  int out_channels = weight->shape[0];
  int in_channels = weight->shape[1];
  int input_length = input->shape[1];
  int output_length = output->shape[2];

  int per_batch_elems = input->num_elem() / BATCH;
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    dim3 blockDim(8, 8, 1);
    dim3 gridDim((output_length + 8 - 1) / 8, (out_channels + 8 - 1) / 8, (Mend[i]-Mbegin[i]));
    conv1d_lookup_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
        input->gpu_buf[i], weight->gpu_buf[i], bias->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), in_channels, input_length, out_channels, output_length, offset, follow_relu);
  }
}

#define CONV7_T (CONV7_BLK*CONV7_BLK)
#define CONV7_BLK 8
#define CONV7_W (CONV7_T/CONV7_BLK)
#define CONV7_rK 4
#define CONV7_BLK_Z 1

__global__ void conv1d_7_kernel(const float* input_buf, const float* weight, const float* bias, float* output, int B, int IC, int IL, int OC, int follow_relu) {
    // input_buf: B, IC, IL
    // weight: OC, IC, KS
    // bias: OC
    // output: B, OC, OL
    const int KS = 7;
    const int OL = 330;
    int l0 = threadIdx.x * CONV7_W, l1 = threadIdx.y * CONV7_W;
    int g0 = blockIdx.x, g1 = blockIdx.y;
    int base0 = g0 * CONV7_T, base1 = g1 * CONV7_T;
    int id0 = g0 * CONV7_T + l0, id1 = g1 * CONV7_T + l1;
    int b = blockIdx.z * blockDim.z + threadIdx.z;

    __shared__ float lW[CONV7_T/CONV7_rK][CONV7_T+CONV7_rK], lI[CONV7_T/CONV7_rK][CONV7_T];
    float result[CONV7_W][CONV7_W] = {0,};
    float Wreg[CONV7_W] = {0.0,};
    float Ireg[CONV7_W] = {0.0,};

    for (int ks = 0; ks < KS; ++ks) {
        // matmul: weight[:OC][:IC][ks] @ input[b][:IC][ks:OL+ks]
        for (int ic = 0; ic < IC; ic+=CONV7_T/CONV7_rK) {
            int loop_base = threadIdx.y * blockDim.x + threadIdx.x;
            for(int w0 = 0; w0 < CONV7_T/CONV7_rK; w0++) {
                if(base1 + loop_base < OL)
                    lI[w0][loop_base] = input_buf[b*IC*IL + (ic + w0) * IL + base1 + loop_base + ks];
                else
                    lI[w0][loop_base] = 0;
            }
            int diff_y = loop_base / (CONV7_T/CONV7_rK), diff_x = loop_base % (CONV7_T/CONV7_rK); 
            for(int w0 = 0; w0 < CONV7_T/CONV7_rK; w0++) {
                lW[diff_x][diff_y + w0*CONV7_rK] = weight[(base0 + w0*CONV7_rK + diff_y) * IC * KS + (ic + diff_x) * KS + ks];
            }
            __syncthreads();

            for (int j = 0; j < CONV7_T/CONV7_rK; j++) {
                for (int jw0 = 0; jw0 < CONV7_W; jw0++) {
                    Wreg[jw0] = lW[j][l0+jw0];
                }
                for (int jw1 = 0; jw1 < CONV7_W; jw1++) {
                    Ireg[jw1] = lI[j][l1+jw1];
                }
                for (int jw0 = 0; jw0 < CONV7_W; jw0++) {
                    for (int jw1 = 0; jw1 < CONV7_W; jw1++) {
                        result[jw0][jw1] += Wreg[jw0] * Ireg[jw1];
                    }
                }
            }

            __syncthreads();
        }
    }


    for (int w0 = 0; w0 < CONV7_W; w0++) {
        for (int w1 = 0; w1 < CONV7_W; w1++) {
            int oc = id0 + w0;
            int ol = id1 + w1;
            if(oc >= OC || ol >= OL) continue;
            result[w0][w1] += bias[oc];
            if(follow_relu)
                output[b * OC * OL + oc * OL + ol] = max(result[w0][w1],0.f);
            else
                output[b * OC * OL + oc * OL + ol] = result[w0][w1];
        }
    }
}


void conv1d_7(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride = 1, int padding = 0, int dilation = 1,
            bool has_bias = true, int follow_relu=1) {
  int out_channels = weight->shape[0];
  int in_channels = weight->shape[1];
  int kernel_size = weight->shape[2];
  int input_length = input->shape[2];
  int output_length =
      (input->shape[2] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

  int per_batch_elems = input->num_elem() / BATCH;
//   printf("%d\n", CONV_W);
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    dim3 blockDim(CONV7_BLK, CONV7_BLK, CONV7_BLK_Z);
    dim3 gridDim((out_channels + CONV7_T - 1) / CONV7_T, (output_length + CONV7_T - 1) / CONV7_T, (Mend[i]-Mbegin[i]+CONV7_BLK_Z-1)/CONV7_BLK_Z);
    conv1d_7_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
        input->gpu_buf[i], weight->gpu_buf[i], bias->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), in_channels, input_length, out_channels, follow_relu);
  }
}

#define CONV_T 64
#define CONV_BLK 8
#define CONV_W (CONV_T/CONV_BLK)
#define rK 4
#define CONV_BLK_Z 1

__global__ void conv1d_kernel(const float* input_buf, const float* weight, const float* bias, float* output, int B, int IC, int IL, int OC, int OL, int follow_relu) {
    // input_buf: B, IC, IL
    // weight: OC, IC, KS
    // bias: OC
    // output: B, OC, OL
    const int KS = 3;
    int l0 = threadIdx.x * CONV_W, l1 = threadIdx.y * CONV_W;
    int g0 = blockIdx.x, g1 = blockIdx.y;
    int base0 = g0 * CONV_T, base1 = g1 * CONV_T;
    int id0 = g0 * CONV_T + l0, id1 = g1 * CONV_T + l1;
    int b = blockIdx.z * blockDim.z + threadIdx.z;

    int ICP = IC-IC%(CONV_T/rK);
    __shared__ float lW[CONV_T/rK][CONV_T+rK], lI[CONV_T/rK][CONV_T];
    float result[CONV_W][CONV_W] = {0,};
    float Wreg[CONV_W] = {0.0,};
    float Ireg[CONV_W] = {0.0,};

    for (int ks = 0; ks < KS; ++ks) {
        // matmul: weight[:OC][:IC][ks] @ input[b][:IC][ks:OL+ks]
        for (int ic = 0; ic < ICP; ic+=CONV_T/rK) {
            int loop_base = threadIdx.y * blockDim.x + threadIdx.x;
            for(int w0 = 0; w0 < CONV_T/rK; w0++) {
                if(base1 + loop_base < OL)
                    lI[w0][loop_base] = input_buf[b*IC*IL + (ic + w0) * IL + base1 + loop_base + ks];
                else
                    lI[w0][loop_base] = 0;
            }
            int diff_y = loop_base / (CONV_T/rK), diff_x = loop_base % (CONV_T/rK); 
            for(int w0 = 0; w0 < CONV_T/rK; w0++) {
                if(base0 + w0*rK + diff_y < OC)
                    lW[diff_x][diff_y + w0*rK] = weight[(base0 + w0*rK + diff_y) * IC * KS + (ic + diff_x) * KS + ks];
                else
                    lW[diff_x][diff_y + w0*rK] = 0;
            }
            __syncthreads();

            for (int j = 0; j < CONV_T/rK; j++) {
                for (int jw0 = 0; jw0 < CONV_W; jw0++) {
                    Wreg[jw0] = lW[j][l0+jw0];
                }
                for (int jw1 = 0; jw1 < CONV_W; jw1++) {
                    Ireg[jw1] = lI[j][l1+jw1];
                }
                for (int jw0 = 0; jw0 < CONV_W; jw0++) {
                    for (int jw1 = 0; jw1 < CONV_W; jw1++) {
                        result[jw0][jw1] += Wreg[jw0] * Ireg[jw1];
                    }
                }
            }

            __syncthreads();
        }
    }

    int ic = ICP;
    for (int ks = 0; ks < KS; ++ks) {
        int loop_base = threadIdx.y * blockDim.x + threadIdx.x;
        for(int w0 = 0; w0 < CONV_T/rK; w0++) {
            if(ic + w0 < IC && base1 + loop_base < OL)
                lI[w0][loop_base] = input_buf[b*IC*IL + (ic + w0) * IL + base1 + loop_base + ks];
            else
                lI[w0][loop_base] = 0;
        }
        int diff_y = loop_base / (CONV_T/rK), diff_x = loop_base % (CONV_T/rK); 
        for(int w0 = 0; w0 < CONV_T/rK; w0++) {
            if(ic + diff_x < IC && base0 + w0*rK + diff_y < OC)
                lW[diff_x][diff_y + w0*rK] = weight[(base0 + w0*rK + diff_y) * IC * KS + (ic + diff_x) * KS + ks];
            else
                lW[diff_x][diff_y + w0*rK] = 0;
        }
        __syncthreads();

        for (int j = 0; j < CONV_T/rK; j++) {
            for (int jw0 = 0; jw0 < CONV_W; jw0++) {
                Wreg[jw0] = lW[j][l0+jw0];
            }
            for (int jw1 = 0; jw1 < CONV_W; jw1++) {
                Ireg[jw1] = lI[j][l1+jw1];
            }
            for (int jw0 = 0; jw0 < CONV_W; jw0++) {
                for (int jw1 = 0; jw1 < CONV_W; jw1++) {
                    result[jw0][jw1] += Wreg[jw0] * Ireg[jw1];
                }
            }
        }

        __syncthreads();
    }

    for (int w0 = 0; w0 < CONV_W; w0++) {
        for (int w1 = 0; w1 < CONV_W; w1++) {
            int oc = id0 + w0;
            int ol = id1 + w1;
            if(oc >= OC || ol >= OL) continue;
            result[w0][w1] += bias[oc];
            if(follow_relu)
                output[b * OC * OL + oc * OL + ol] = max(result[w0][w1],0.f);
            else
                output[b * OC * OL + oc * OL + ol] = result[w0][w1];
        }
    }
}


void conv1d(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            int stride = 1, int padding = 0, int dilation = 1,
            bool has_bias = true, int follow_relu=1) {
  int out_channels = weight->shape[0];
  int in_channels = weight->shape[1];
  int kernel_size = weight->shape[2];
  int input_length = input->shape[2];
  int output_length =
      (input->shape[2] + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

  int per_batch_elems = input->num_elem() / BATCH;
//   printf("%d\n", CONV_W);
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    dim3 blockDim(CONV_BLK, CONV_BLK, CONV_BLK_Z);
    dim3 gridDim((out_channels + CONV_T - 1) / CONV_T, (output_length + CONV_T - 1) / CONV_T, (Mend[i]-Mbegin[i]+CONV_BLK_Z-1)/CONV_BLK_Z);
    conv1d_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
        input->gpu_buf[i], weight->gpu_buf[i], bias->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), in_channels, input_length, out_channels, output_length, follow_relu);
  }
}


__global__ void relu_kernel(const float* input_buf, float* output_buf, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx >= N)
        return;
    output_buf[idx] = max(input_buf[idx], 0.f);
}

void relu(Tensor *input, Tensor *output) {
  int per_batch_elems = input->num_elem() / BATCH;
  for(int i=0; i<ngpu; i++) {
    int this_size = (Mend[i]-Mbegin[i]) * per_batch_elems;
    CHECK_CUDA(cudaSetDevice(i));
    dim3 blockDim(64);
    dim3 gridDim((this_size + 64 -1)/64);
    relu_kernel<<<gridDim, blockDim, 0, streams[i]>>>(input->gpu_buf[i], output->gpu_buf[i], this_size);
  }
}

#define MAX_KS 3
__global__ void maxpool1d_kernel(const float* input_buf, float* output_buf, int B, int stride, int IC, int IL, int OC, int OL) {
    int ol = blockIdx.x * blockDim.x + threadIdx.x, oc = blockIdx.y * blockDim.y + threadIdx.y;
    if(ol >= OL || oc >= OC) return;
    for(int b=0; b<B; b++) {
        float mx = -1e99;
        for (int ks = 0; ks < MAX_KS; ++ks) {
            float val = input_buf[b * IC * IL + oc * IL + ks + ol * stride];
            if (val > mx) mx = val;
        }
        output_buf[b * OC * OL + oc * OL + ol] = mx;
    }
}


void maxpool1d(Tensor *input, Tensor *output, int kernel_size, int stride) {
  int IC = input->shape[1];
  int IL = input->shape[2];
  int OC = output->shape[1];
  int OL = output->shape[2];

  int per_batch_elems = input->num_elem() / BATCH;
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    dim3 blockDim(8, 8);
    dim3 gridDim((OL + 8 - 1) / 8, (OC + 8 - 1) / 8);
    maxpool1d_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
        input->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), stride, IC, IL, OC, OL);
  }
}


void collapse(Tensor *input, Tensor *output) {
    for(int i=0; i<ngpu; i++)
        output->gpu_buf[i] = (input->gpu_buf[i]);
    output->buf = input->buf;
//   for (int i = 0; i < input->num_elem(); ++i) {
//     output->buf[i] = input->buf[i];
//   }
}

#define LIN_T (LIN_BLK*LIN_BLK)
#define LIN_BLK 8
#define LIN_W (LIN_T/LIN_BLK)
#define LIN_rK 2

static __global__ void linear_kernel2(const float* input_buf, const float* weight_buf, const float* bias_buf, float* output_buf, int B, int IC, int OC) {
    int l0 = threadIdx.x * LIN_W, l1 = threadIdx.y * LIN_W;
    int g0 = blockIdx.x, g1 = blockIdx.y;
    int base0 = g0 * LIN_T, base1 = g1 * LIN_T;
    int id0 = g0 * LIN_T + l0, id1 = g1 * LIN_T + l1;

    __shared__ float lI[LIN_T/LIN_rK][LIN_T+LIN_rK], lW[LIN_T/LIN_rK][LIN_T+LIN_rK];
    float result[LIN_W][LIN_W] = {0,};
    float Ireg[LIN_W] = {0.0,};
    float Wreg[LIN_W] = {0.0,};
    // input: B, IC
    // weight: OC, IC
    for (int ic = 0; ic < IC; ic += LIN_T/LIN_rK) {
        int loop_base = threadIdx.y * blockDim.x + threadIdx.x;
        int diff_y = loop_base / (LIN_T/LIN_rK), diff_x = loop_base % (LIN_T/LIN_rK); 
        for(int w0 = 0; w0 < LIN_T/LIN_rK; w0++) {
            lW[diff_x][diff_y + w0*LIN_rK] = weight_buf[(base1 + w0*LIN_rK + diff_y) * IC + ic + diff_x];
        }
        for(int w0 = 0; w0 < LIN_T/LIN_rK; w0++) {
            lI[diff_x][diff_y + w0*LIN_rK] = input_buf[(base0 + w0*LIN_rK + diff_y) * IC + ic + diff_x];
        }

        __syncthreads();

        for (int j = 0; j < LIN_T/LIN_rK; j++) {
            for (int jw0 = 0; jw0 < LIN_W; jw0++) {
                Ireg[jw0] = lI[j][l0+jw0];
            }
            for (int jw1 = 0; jw1 < LIN_W; jw1++) {
                Wreg[jw1] = lW[j][l1+jw1];
            }
            for (int jw0 = 0; jw0 < LIN_W; jw0++) {
                for (int jw1 = 0; jw1 < LIN_W; jw1++) {
                    result[jw0][jw1] += Ireg[jw0] * Wreg[jw1];
                }
            }
        }

        __syncthreads();
    }
    for (int w0 = 0; w0 < LIN_W; w0++) {
        for (int w1 = 0; w1 < LIN_W; w1++) {
            int b = id0 + w0;
            int oc = id1 + w1;
            output_buf[b * OC + oc] = result[w0][w1] + bias_buf[oc];
        }
    }
}


__global__ void linear_kernel(const float* input_buf, const float* weight_buf, const float* bias_buf, float* output_buf, int B, int IC, int OC) {
    int oc = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if(b >= B || oc >= OC)
        return;
    float val = 0.0;
    for (int ic = 0; ic < IC; ++ic) {
        val += input_buf[b*IC + ic] * weight_buf[oc * IC + ic];
    }
    val += bias_buf[oc];
    output_buf[b*OC + oc] = val;
}

void linear(Tensor *input, Tensor *weight, Tensor *bias, Tensor *output,
            bool has_bias) {
  int IC = input->shape[1];
  int OC = output->shape[1];

  int per_batch_elems = input->num_elem() / BATCH;
  for(int i=0; i<ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    if(OC == 4) {
        dim3 blockDim(8, 8);
        dim3 gridDim((OC + 8 - 1)/8, (Mend[i]-Mbegin[i] + 8 -1)/8);
        linear_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
            input->gpu_buf[i], weight->gpu_buf[i], bias->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), IC, OC);
    }
    else {
        dim3 blockDim(LIN_BLK, LIN_BLK);
        dim3 gridDim((Mend[i]-Mbegin[i] + LIN_T -1) / LIN_T, (OC + LIN_T - 1)/LIN_T);
        linear_kernel2<<<gridDim, blockDim, 0, streams[i]>>>(
            input->gpu_buf[i], weight->gpu_buf[i], bias->gpu_buf[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), IC, OC);
    }
  }
}


template <unsigned int blockSize>
__device__ void warpReduce(volatile float *sdata, unsigned int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid + 8];
    if (blockSize >= 8) sdata[tid] += sdata[tid + 4];
    if (blockSize >= 4) sdata[tid] += sdata[tid + 2];
    if (blockSize >= 2) sdata[tid] += sdata[tid + 1];
}


#define LNBL 256
template <unsigned int blockSize>
__global__ void batch_reduce(float *g_idata, float *g_odata, int B, int n) {
    __shared__ float sdata[LNBL];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*blockDim.x + tid;
    int b = blockIdx.y*blockDim.y + threadIdx.y;

    sdata[tid] = 0;
    if(i < n) sdata[tid] = g_idata[b*n + i];
    __syncthreads();
    // if (blockDim.x >= 512) { if (tid < 256) { sdata[tid] += sdata[tid + 256]; } __syncthreads(); }
    if (tid < 128) { sdata[tid] += sdata[tid + 128]; } __syncthreads(); 
    if (tid < 64) { sdata[tid] += sdata[tid + 64]; } __syncthreads();
    if (tid < 32) warpReduce<LNBL>(sdata, tid);
    if (tid == 0) g_odata[b*gridDim.x + blockIdx.x] = sdata[0];
}


template <unsigned int blockSize>
__global__ void batch_reduce_square(float *g_idata, float *g_odata, int B, int n) {
    __shared__ float sdata[LNBL];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*blockDim.x + tid;
    int b = blockIdx.y*blockDim.y + threadIdx.y;

    sdata[tid] = 0;
    if(i < n) sdata[tid] = g_idata[b*n + i]*g_idata[b*n + i];
    __syncthreads();
    // if (blockDim.x >= 512) { if (tid < 256) { sdata[tid] += sdata[tid + 256]; } __syncthreads(); }
    if (tid < 128) { sdata[tid] += sdata[tid + 128]; } __syncthreads();
    if (tid < 64) { sdata[tid] += sdata[tid + 64]; } __syncthreads();
    if (tid < 32) warpReduce<LNBL>(sdata, tid);
    if (tid == 0) g_odata[b*gridDim.x + blockIdx.x] = sdata[0];
}


float* LNbuf1[NGPU]; // sum 1
float* LNbuf2[NGPU]; // sum 2
float* LNbuf3[NGPU]; // mean
float* LNbuf4[NGPU]; // var


void batch_reduce(float** input_gpu_buf, float** output_gpu_buf, int n, bool square=false) {
    int j=0, curr = n;
    for(;curr>1; j++, curr=(curr+LNBL-1)/LNBL) {
        for(int i=0; i<ngpu; i++) {
            CHECK_CUDA(cudaSetDevice(i));
            dim3 blockDim(LNBL, 1);
            dim3 gridDim((curr + LNBL -1)/LNBL, Mend[i]-Mbegin[i]);
            if(j==0) {
                if(square) {
                    batch_reduce_square<LNBL><<<gridDim, blockDim, 0, streams[i]>>>(input_gpu_buf[i], gpu_mem[j][i], Mend[i] - Mbegin[i], curr);
                }
                else {
                    batch_reduce<LNBL><<<gridDim, blockDim, 0, streams[i]>>>(input_gpu_buf[i], gpu_mem[j][i], Mend[i] - Mbegin[i], curr);
                }
            }         
            else {
                if((curr+LNBL-1)/LNBL <= 1)
                    batch_reduce<LNBL><<<gridDim, blockDim, 0, streams[i]>>>(gpu_mem[j-1][i], output_gpu_buf[i], Mend[i] - Mbegin[i], curr);
                else
                    batch_reduce<LNBL><<<gridDim, blockDim, 0, streams[i]>>>(gpu_mem[j-1][i], gpu_mem[j][i], Mend[i] - Mbegin[i], curr);
            }
        }
    }
}


__global__ void normalize_kernel(const float* input_buf, const float* gamma, const float* beta, const float* mean, const float* stddev, float* output_buf, int B, int L) {
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*blockDim.x + tid;
    for(int b=0; b<B; b++) {
        output_buf[b*L+i] = (input_buf[b*L+i]-mean[b]) / stddev[b] * gamma[i] + beta[i];
    }
}


__global__ void calc_moment_kernel(const float* sum1, const float* sum2, float* output_buf, float* output_buf2, int B, int L) {
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if(b >= B)
        return;
    float mean1 = sum1[b] / L;
    float mean2 = sum2[b] / L;
    output_buf[b] = mean1;
    output_buf2[b] = sqrt(mean2 - mean1*mean1 + 1e-5);
}


void layernorm(Tensor *input, Tensor *gamma, Tensor *beta, Tensor *output) {
    int elem_per_batch = input->num_elem() / BATCH;

    /* batch reduce */
    batch_reduce(input->gpu_buf, LNbuf1, elem_per_batch);
    batch_reduce(input->gpu_buf, LNbuf2, elem_per_batch, true);

    for(int i=0; i<ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        dim3 blockDim1(4);
        dim3 gridDim1((Mend[i] - Mbegin[i] + 4 - 1)/4);
        calc_moment_kernel<<<gridDim1, blockDim1, 0, streams[i]>>>(LNbuf1[i], LNbuf2[i], LNbuf3[i], LNbuf4[i], (Mend[i]-Mbegin[i]), elem_per_batch);
        dim3 blockDim(64);
        dim3 gridDim((elem_per_batch + 64 - 1)/64);
        normalize_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
            input->gpu_buf[i], gamma->gpu_buf[i], beta->gpu_buf[i], LNbuf3[i], LNbuf4[i], output->gpu_buf[i], (Mend[i]-Mbegin[i]), elem_per_batch);
    }
}


__global__ void argmax_kernel(const float* input, float* output, int B, int offset) {
    unsigned int tid = threadIdx.x;
    unsigned int b = blockIdx.x*blockDim.x + tid;
    float max_val = -1e99f, curr;
    int max_idx = 0;
    for (int i = 0; i < NCLASSES; ++i) {
        curr = input[b*NCLASSES + i];
        if (curr > max_val) {
            max_val = curr;
            max_idx = i;
        }
    }
    output[offset+b] = max_idx;
}


void argmax(Tensor* input, Tensor* output, int offset) {
    for(int i=0; i<ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        int dim_size = Mend[i]-Mbegin[i];
        dim3 blockDim(dim_size);
        dim3 gridDim(1);
        argmax_kernel<<<gridDim, blockDim, 0, streams[i]>>>(
            input->gpu_buf[i], output->gpu_buf[i], Mend[i]-Mbegin[i], offset/ngpu);
    }
}

// load the parameter binary file and store parameters into Tensors
// Only the first process (root, mpi_rank == 0) has the parameter
// You must broadcast it to the others
void initialize_classifier(float *parameter, int N) {
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);
  CHECK_CUDA(cudaGetDeviceCount(&ngpu));
  for (int i = 0; i < ngpu; i++) {
    Mbegin[i] = BATCH / ngpu * i;
    Mend[i] = BATCH / ngpu * (i + 1);
    if (i == ngpu - 1) Mend[i] = BATCH;
  }
    w_conv1 = new Tensor({256, 70, 7}, parameter + OFFSET0);
    b_conv1 = new Tensor({256}, parameter + OFFSET1);
    gamma_conv1 = new Tensor({256, 1008}, parameter + OFFSET2);
    beta_conv1 = new Tensor({256, 1008}, parameter + OFFSET3);
    w_conv2 = new Tensor({256, 256, 7}, parameter + OFFSET4);
    b_conv2 = new Tensor({256}, parameter + OFFSET5);
    w_conv3 = new Tensor({256, 256, 3}, parameter + OFFSET6);
    b_conv3 = new Tensor({256}, parameter + OFFSET7);
    w_conv4 = new Tensor({256, 256, 3}, parameter + OFFSET8);
    b_conv4 = new Tensor({256}, parameter + OFFSET9);
    w_conv5 = new Tensor({256, 256, 3}, parameter + OFFSET10);
    b_conv5 = new Tensor({256}, parameter + OFFSET11);
    w_conv6 = new Tensor({256, 256, 3}, parameter + OFFSET12);
    b_conv6 = new Tensor({256}, parameter + OFFSET13);
    gamma_conv6 = new Tensor({256, 102}, parameter + OFFSET14);
    beta_conv6 = new Tensor({256, 102}, parameter + OFFSET15);
    w_fc1 = new Tensor({1024, 8704}, parameter + OFFSET16);
    b_fc1 = new Tensor({1024}, parameter + OFFSET17);
    w_fc2 = new Tensor({1024, 1024}, parameter + OFFSET18);
    b_fc2 = new Tensor({1024}, parameter + OFFSET19);
    w_fc3 = new Tensor({4, 1024}, parameter + OFFSET20);
    b_fc3 = new Tensor({4}, parameter + OFFSET21);

    inputs = new IntTensor({BATCH, MAX_LENGTH});
    compressed = new IntTensor({MAX_SAMPLE_NUM, MAX_LENGTH});
    a_conv1 = new Tensor({BATCH, 256, 1008});
    a_layernorm1 = new Tensor({BATCH, 256, 1008});
    a_relu1 = new Tensor({BATCH, 256, 1008});
    a_pool1 = new Tensor({BATCH, 256, 336});
    a_conv2 = new Tensor({BATCH, 256, 330});
    a_relu2 = new Tensor({BATCH, 256, 330});
    a_pool2 = new Tensor({BATCH, 256, 110});
    a_conv3 = new Tensor({BATCH, 256, 108});
    a_relu3 = new Tensor({BATCH, 256, 108});
    a_conv4 = new Tensor({BATCH, 256, 106});
    a_relu4 = new Tensor({BATCH, 256, 106});
    a_conv5 = new Tensor({BATCH, 256, 104});
    a_relu5 = new Tensor({BATCH, 256, 104});
    a_conv6 = new Tensor({BATCH, 256, 102});
    a_layernorm6 = new Tensor({BATCH, 256, 102});
    a_relu6 = new Tensor({BATCH, 256, 102});
    a_pool6 = new Tensor({BATCH, 256, 34});
    a_collapse = new Tensor({BATCH, 8704});
    a_linear1 = new Tensor({BATCH, 1024});
    a_relu7 = new Tensor({BATCH, 1024});
    a_linear2 = new Tensor({BATCH, 1024});
    a_relu8 = new Tensor({BATCH, 1024});
    a_linear3 = new Tensor({BATCH, 4});
    outputs = new Tensor({MAX_SAMPLE_NUM});
    output_tmp = (float *) malloc(NUM_DISTRIBUTED_BATCH * BATCH * sizeof(float));
  printf("[rank %d] Number of devices: %d\n", mpi_rank, ngpu);
  cudaDeviceProp props[4];
  for (int i = 0; i < ngpu; ++i) {
    CHECK_CUDA(cudaGetDeviceProperties(&props[i], i));
    printf("[rank %d] device %d: %s\n", mpi_rank, i, props[i].name);
  }

  for (int i = 0; i < ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    CHECK_CUDA(cudaStreamCreate(&read_streams[i]));
    CHECK_CUDA(cudaEventCreate(&read_events[i]));
    CHECK_CUDA(cudaStreamCreate(&streams[i]));
    for(int j=0; j < NSTREAM; j++) {
        cudaStreamCreate(&compress_streams[i][j]);
    }
  }

  for (int i = 0; i < ngpu; i++) {
    CHECK_CUDA(cudaSetDevice(i));
    for (int j=0; j<NUM_OPERANDS; j++) {
        CHECK_CUDA(cudaMalloc(&gpu_mem[j][i], MAX_INPUT_SIZE * sizeof(float)));
    }
    for(int j=0; j<NSTREAM; j++) {
        CHECK_CUDA(cudaMalloc(&input_mem[i][j], MAX_SAMPLE_NUM/(NGPU*NSTREAM) * VOCAB_SIZE * MAX_LENGTH * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&compressed_mem[i][j], MAX_SAMPLE_NUM/(NGPU*NSTREAM) * MAX_LENGTH * sizeof(int)));
    }
    CHECK_CUDA(cudaMalloc(&LNbuf1[i], (Mend[i] - Mbegin[i]) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&LNbuf2[i], (Mend[i] - Mbegin[i]) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&LNbuf3[i], (Mend[i] - Mbegin[i]) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&LNbuf4[i], (Mend[i] - Mbegin[i]) * sizeof(float)));
  }
    for (int i=0; i<ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaDeviceSynchronize();
    }
}


// Free all dynamically allocated variables
void finalize_classifier() {
    delete inputs;
    delete compressed;
    delete w_conv1;
    delete b_conv1;
    delete w_conv2;
    delete b_conv2;
    delete w_conv3;
    delete b_conv3;
    delete w_conv4;
    delete b_conv4;
    delete w_conv5;
    delete b_conv5;
    delete w_conv6;
    delete b_conv6;
    delete w_fc1;
    delete b_fc1;
    delete w_fc2;
    delete b_fc2;
    delete w_fc3;
    delete b_fc3;
    delete gamma_conv1;
    delete gamma_conv6;
    delete beta_conv1;
    delete beta_conv6;
    delete a_conv1;
    delete a_layernorm1;
    delete a_relu1;
    delete a_pool1;
    delete a_conv2;
    delete a_relu2;
    delete a_pool2;
    delete a_conv3;
    delete a_relu3;
    delete a_conv4;
    delete a_relu4;
    delete a_conv5;
    delete a_relu5;
    delete a_conv6;
    delete a_layernorm6;
    delete a_relu6;
    delete a_pool6;
    delete a_collapse;
    delete a_linear1;
    delete a_relu7;
    delete a_linear2;
    delete a_relu8;
    delete a_linear3;
    delete outputs;
    delete output_tmp;
    for (int i = 0; i < ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
        CHECK_CUDA(cudaStreamDestroy(read_streams[i]));
        CHECK_CUDA(cudaEventDestroy(read_events[i]));
        for(int j=0; j<NUM_OPERANDS; j++) {
            CHECK_CUDA(cudaFree(gpu_mem[j][i]));
        }
        for(int j=0; j<NSTREAM; j++) {
            CHECK_CUDA(cudaFree(input_mem[i][j]));
            CHECK_CUDA(cudaFree(compressed_mem[i][j]));
        }
        cudaFree(LNbuf1[i]);
        cudaFree(LNbuf2[i]);
        cudaFree(LNbuf3[i]);
        cudaFree(LNbuf4[i]);
    }
    for (int i=0; i<ngpu; i++) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaDeviceSynchronize();
    }
}
