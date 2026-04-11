#include <math.h>
#include <mpi.h>
#include <cassert>

#include "classifier.h"
#include "util.h"

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "[rank: %d] CUDA error (%s:%d): %s\n", mpi_rank, __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

static int mpi_rank, mpi_world_size;
static int cgpu;  // current GPU

//// Multi-dimensional matrix containing fp32 elements ////
struct Tensor {
  Tensor(std::vector<int> shape_);  Tensor(std::vector<int> shape_, float *buf_);
  Tensor(std::vector<int> shape_, float *buf_, int kernel_size);
  ~Tensor();  int num_elem();    void fill_zeros();
  float *buf = nullptr;    int ndim = 0;    int shape[4];
};
Tensor::Tensor(std::vector<int> shape_) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  cudaMallocHost( &buf, N_ * sizeof(float) );
}
Tensor::Tensor(std::vector<int> shape_, float *buf_) {
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; }
  int N_ = num_elem();
  cudaMallocHost( &buf, N_ * sizeof(float) );
  for (int n = 0; n < N_; ++n) { buf[n] = buf_[n]; }
}
Tensor::Tensor(std::vector<int> shape_, float *buf_, int kernel_size) {  // memory padding
  ndim = shape_.size();
  for (int i = 0; i < ndim; ++i) { shape[i] = shape_[i]; } shape[ndim-1] = kernel_size+1;
  
  int N_before = num_elem() / (kernel_size+1) * kernel_size;
  int N_padded = num_elem();
  
  cudaMallocHost( &buf, N_padded * sizeof(float) );
  for (int n = 0; n < N_before / kernel_size; ++n) {
    for(int i = 0; i < kernel_size; i ++) 
      buf[n*(kernel_size+1) + i] = buf_[n*kernel_size + i];
     buf[n*(kernel_size+1) + kernel_size] = 0.0f; 
  }
}
Tensor::~Tensor() {    if (buf != nullptr) cudaFree(buf);    }
int Tensor::num_elem() {
  int sz = 1;
  for (int i = 0; i < ndim; ++i) { sz *= shape[i]; }
  return sz;
}
void Tensor::fill_zeros() {
  int N_ = num_elem();
  for (int n = 0; n < N_; ++n) { buf[n] = 0.0; }
}


//// gpuTensor Struct ////
struct gpuTensor {
  gpuTensor(Tensor *cpuTensor);    gpuTensor(std::vector<int> shape_);
  gpuTensor(Tensor *cpuTensor, int memory_padding);    ~gpuTensor();
  float *buf;    int ndim = 0;    int shape[4];  int num_elem;
};
gpuTensor::gpuTensor(Tensor *cpuTensor) {
  ndim = cpuTensor->ndim;
  for(int i = 0; i < ndim; i ++)  { shape[i] = cpuTensor->shape[i]; }
  
  int N_ = cpuTensor->num_elem();
  cudaMalloc( &buf, N_ * sizeof(float) );
  cudaMemcpy( buf, cpuTensor->buf, N_ * sizeof(float), cudaMemcpyHostToDevice ); 
  num_elem = N_;
}
gpuTensor::gpuTensor(std::vector<int> shape_) {
  int N_ = 1;
  ndim = shape_.size();
  for(int i = 0; i < ndim; i ++)  {  shape[i] = shape_[i];  N_ *= shape[i];  }
  cudaMalloc( &buf, N_ * sizeof(float) );
  num_elem = N_;
}
gpuTensor::~gpuTensor() {    cudaFree(buf);    }


// GPUs Parameters & Activations
#define NGPU 1
#define NBATCH 8
#define NSTREAM 4
#define MAX_N 8192
gpuTensor *g_w_conv1, *g_w_conv2, *g_w_conv3, *g_w_conv4, *g_w_conv5, *g_w_conv6, 
    *g_b_conv1, *g_b_conv2, *g_b_conv3, *g_b_conv4, *g_b_conv5, *g_b_conv6,
    *g_w_fc1, *g_w_fc2, *g_w_fc3, *g_b_fc1, *g_b_fc2, *g_b_fc3,
    *g_gamma_conv1, *g_beta_conv1, *g_gamma_conv6, *g_beta_conv6; 
gpuTensor *g_a_conv1[NSTREAM], *g_a_layernorm1[NSTREAM], *g_a_pool1[NSTREAM],
    *g_a_conv2[NSTREAM], *g_a_pool2[NSTREAM], *g_a_conv3[NSTREAM], *g_a_conv4[NSTREAM],
    *g_a_conv5[NSTREAM],*g_a_conv6[NSTREAM], *g_a_layernorm6[NSTREAM],  *g_a_pool6[NSTREAM],
    *g_a_linear1[NSTREAM], *g_a_linear2[NSTREAM], *g_a_linear3[NSTREAM], *g_a_maxidx[NSTREAM];
gpuTensor *g_input[NSTREAM], *means[NSTREAM];
    
// `stream1`: kernel execution,   `stream2`: H2D copy (input data),   `stream3`: D2H copy (results)    
static cudaStream_t stream1[NSTREAM], stream2[NSTREAM], stream3[NSTREAM];

// record event
static cudaEvent_t check_input_start[MAX_N], check_input_end[MAX_N], check_output_start[MAX_N], check_output_end[MAX_N];


// Parameters & Activations
Tensor *w_conv1, *w_conv2, *w_conv3, *w_conv4, *w_conv5, *w_conv6, *b_conv1,
    *b_conv2, *b_conv3, *b_conv4, *b_conv5, *b_conv6, *w_fc1, *w_fc2, *w_fc3,
    *b_fc1, *b_fc2, *b_fc3, *gamma_conv1, *beta_conv1, *gamma_conv6, *beta_conv6;
Tensor *a_conv1, *a_layernorm1, *a_relu1, *a_pool1, *a_conv2, *a_relu2, *a_pool2,
    *a_conv3, *a_relu3, *a_conv4, *a_relu4, *a_conv5, *a_relu5, *a_conv6, *a_layernorm6, *a_relu6, *a_pool6, 
    *a_collapse, *a_linear1, *a_relu7, *a_linear2, *a_relu8, *a_linear3;

// Operations
void conv1d_ks7_1(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str);
void conv1d_ks7_2(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str);
void conv1d_ks3_relu(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str);
void conv1d_ks3(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str);
void maxpool1d(gpuTensor *input, gpuTensor *output, int kernel_size, int stride, int str);
void linear1(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int in_channels, int str);
void linear2(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int in_channels, int str);
void layernorm(gpuTensor *input, gpuTensor *gamma, gpuTensor *beta, gpuTensor *output, int str);

static float *local_input, *local_output;

#define N_MPI_BL 5
static int BS[N_MPI_BL];
static int mpi_offset[N_MPI_BL+1];

static MPI_Request req[N_MPI_BL], req2[N_MPI_BL];
// Only the first process (root, mpi_rank == 0) has the input and output
// Parallelization method is totally up to you, but you should gather 
// the output at rank 0
void classifier(float *input_, float *output_, int N) {
  MPI_Iscatter(input_     ,   BS[0] * VOCAB_SIZE * MAX_LENGTH,    MPI_FLOAT,
               local_input,   BS[0] * VOCAB_SIZE * MAX_LENGTH,    MPI_FLOAT,
               0, MPI_COMM_WORLD, &req[0]);
               
  cudaSetDevice(cgpu);
  
  int igather_mpiblock_idx = 0;
  
  int prev_offset = -1;
  
  int tosend_mpiblock = 1;
  
  
  for(int mpi_block = 0; mpi_block < N_MPI_BL; mpi_block ++) {
    int offset_start = mpi_offset[mpi_block];
    int offset_end = mpi_offset[mpi_block] + BS[mpi_block];
    
    MPI_Wait(&req[mpi_block], NULL);
    
    // init : load first input
    for(int str = 0; str < NSTREAM; str ++) {
      if(prev_offset != -1)
        cudaStreamWaitEvent(stream2[str], check_input_start[prev_offset+str*NBATCH]);
      cudaMemcpyAsync(g_input[str]->buf,    local_input + (offset_start+str*NBATCH) * VOCAB_SIZE * MAX_LENGTH, 
                      NBATCH * VOCAB_SIZE * MAX_LENGTH * sizeof(float),    cudaMemcpyHostToDevice,     stream2[str]);
      cudaEventRecord(check_input_end[offset_start+str*NBATCH], stream2[str]);
    }
    
    // iterate each MPI BLOCK
    for (int n_offset = offset_start;   n_offset < offset_end;   n_offset += NSTREAM*NBATCH) {  // N input sentences
      
      // Run kernels :  Conv1 ~ Conv2
      for(int str = 0; str < NSTREAM; str ++) {
        cudaStreamWaitEvent(stream1[str], check_input_end[n_offset+str*NBATCH]);
        
        // Conv block 1 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d_ks7_1(g_input[str], g_w_conv1, g_b_conv1, g_a_conv1[str], str);
        cudaEventRecord(check_input_start[n_offset+str*NBATCH], stream1[str]);
        layernorm(g_a_conv1[str], g_gamma_conv1, g_beta_conv1, g_a_layernorm1[str], str);
        maxpool1d(g_a_layernorm1[str], g_a_pool1[str], 3, 3, str);
        
        // Copy  Next  inputs  H2D
        if(n_offset + NSTREAM*NBATCH < offset_end) {
          cudaStreamWaitEvent(stream2[str], check_input_start[n_offset+str*NBATCH]);
          cudaMemcpyAsync(g_input[str]->buf,    local_input + (n_offset+(str+NSTREAM)*NBATCH) * VOCAB_SIZE * MAX_LENGTH, 
                          NBATCH * VOCAB_SIZE * MAX_LENGTH * sizeof(float),    cudaMemcpyHostToDevice,     stream2[str]);
          cudaEventRecord(check_input_end[n_offset+(str+NSTREAM)*NBATCH], stream2[str]);
        }
        
        // Conv block 2 : Conv1d + ReLU + MaxPool1d
        conv1d_ks7_2(g_a_pool1[str], g_w_conv2, g_b_conv2, g_a_conv2[str], str);
        maxpool1d(g_a_conv2[str], g_a_pool2[str], 3, 3, str);
      }
      
      // Run kernels : Conv3 ~ FC3
      for(int str = 0; str < NSTREAM; str ++) {
      
        // Conv block 3 : Conv1d + ReLU
        conv1d_ks3_relu(g_a_pool2[str], g_w_conv3, g_b_conv3, g_a_conv3[str], str);
    
        // Conv block 4 : Conv1d + ReLU
        conv1d_ks3_relu(g_a_conv3[str] , g_w_conv4, g_b_conv4, g_a_conv4[str], str);
    
        // Conv block 5 : Conv1d + ReLU
        conv1d_ks3_relu(g_a_conv4[str] , g_w_conv5, g_b_conv5, g_a_conv5[str], str);
        
        // Conv block 6 : Conv1d + LayerNorm + ReLU + MaxPool1d
        conv1d_ks3(g_a_conv5[str] , g_w_conv6, g_b_conv6, g_a_conv6[str], str);
        layernorm(g_a_conv6[str], g_gamma_conv6, g_beta_conv6, g_a_layernorm6[str], str);
        maxpool1d(g_a_layernorm6[str] , g_a_pool6[str], 3, 3, str);
        
        // FC block 1 : Linear + ReLU
        linear1(g_a_pool6[str] , g_w_fc1, g_b_fc1, g_a_linear1[str], 8704, str);
    
        // FC block 2 : Linear + ReLU
        linear1(g_a_linear1[str] , g_w_fc2, g_b_fc2, g_a_linear2[str], 1024, str);
    
        // FC block 3 : Linear
        if(prev_offset != -1)
          cudaStreamWaitEvent(stream1[str], check_output_end[prev_offset+str*NBATCH]);
        linear2(g_a_linear2[str] , g_w_fc3, g_b_fc3, g_a_linear3[str], 1024, str);
        
        cudaEventRecord(check_output_start[n_offset+str*NBATCH], stream1[str]);
        
        // copy result D2H
        cudaStreamWaitEvent(stream3[str], check_output_start[n_offset+str*NBATCH]);  
        cudaMemcpyAsync( local_output + n_offset + str*NBATCH,  g_a_maxidx[str]->buf,  NBATCH * sizeof(float),  cudaMemcpyDeviceToHost,  stream3[str] );
        cudaEventRecord(check_output_end[n_offset+str*NBATCH], stream3[str]);
        
      }
      prev_offset = n_offset;
    }// end `n_offset` iteration

    // Scatter input data
    if(tosend_mpiblock < N_MPI_BL) {
      MPI_Iscatter(input_ +      mpi_offset[tosend_mpiblock] * VOCAB_SIZE * MAX_LENGTH,  BS[tosend_mpiblock] * VOCAB_SIZE * MAX_LENGTH,  MPI_FLOAT,
                   local_input + mpi_offset[tosend_mpiblock] * VOCAB_SIZE * MAX_LENGTH,  BS[tosend_mpiblock] * VOCAB_SIZE * MAX_LENGTH,  MPI_FLOAT,
                   0, MPI_COMM_WORLD, &req[tosend_mpiblock]);
      tosend_mpiblock ++;
    }
    
    // Igather
    for(; igather_mpiblock_idx < mpi_block; igather_mpiblock_idx ++) {
      int flag = 0;
      for(int str = 0; str < NSTREAM; str++) {
          if (cudaEventQuery(check_output_end[ mpi_offset[igather_mpiblock_idx] + BS[igather_mpiblock_idx] - NSTREAM*NBATCH + str*NBATCH]) == cudaSuccess)
            flag += 1;
      }
      if(flag < NSTREAM)
        break;
        
      MPI_Igather(local_output + mpi_offset[igather_mpiblock_idx], BS[igather_mpiblock_idx], MPI_FLOAT,    
                  output_      + mpi_offset[igather_mpiblock_idx], BS[igather_mpiblock_idx], MPI_FLOAT, 
                  0, MPI_COMM_WORLD, &req2[igather_mpiblock_idx]);
    } 
    
  }// end `mpi_block` iteration

  /////
  for(; igather_mpiblock_idx < N_MPI_BL-1; igather_mpiblock_idx ++) {
    for(int str = 0; str < NSTREAM; str ++)
      cudaEventSynchronize(check_output_end[ mpi_offset[igather_mpiblock_idx] + BS[igather_mpiblock_idx] - NSTREAM*NBATCH + str*NBATCH]);
            
    MPI_Igather(local_output + mpi_offset[igather_mpiblock_idx], BS[igather_mpiblock_idx], MPI_FLOAT,    
                output_      + mpi_offset[igather_mpiblock_idx], BS[igather_mpiblock_idx], MPI_FLOAT, 
                0, MPI_COMM_WORLD, &req2[igather_mpiblock_idx]);
  }
  
  cudaDeviceSynchronize();
  MPI_Gather(local_output + mpi_offset[N_MPI_BL-1], BS[N_MPI_BL-1], MPI_FLOAT,    
              output_     + mpi_offset[N_MPI_BL-1], BS[N_MPI_BL-1], MPI_FLOAT, 
              0, MPI_COMM_WORLD);
  
  
}

///// ##### conv1d_kernel ##### /////
//conv1d_ks7_1
static __global__ void conv1d_ks7_kernel_1(float *input, float *weight, float *bias, float *output,
                                    int out_channels, int input_length, int output_length) {
  int x = (blockDim.x-6) * blockIdx.x + threadIdx.x;
  int y = blockIdx.y;
  float sum[16] = {0.0, };
  __shared__ float sinput[512];
  
  input += blockIdx.z * 70 * input_length;
  
  if(x < input_length) {
    for(int ic = 0; ic < 70; ic ++) {
      sinput[threadIdx.x] = input[ic*input_length + x];
      __syncthreads();
  
      if( x < output_length && threadIdx.x < 506 ) {                                            
        
        for(int ks = 0; ks < 7; ks ++) {
          float tmp = sinput[ks + threadIdx.x];
          if(tmp != 0.0)                    
            for(int ts = 0; ts < 16; ts ++)
              sum[ts] += weight[(y*16+ts)*70*8 + ic*8 + ks] * tmp;
        }
        
      }
      __syncthreads();
    }  
    
    if( x < output_length && threadIdx.x < 506 ) {
      output += blockIdx.z * out_channels * output_length;
      for(int ts = 0; ts < 16; ts ++)
        output[(y*16+ts) * output_length + x] = sum[ts] + bias[y*16+ts];
    } 
  }
}
void conv1d_ks7_1(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str) {

  const int out_channels = weight->shape[0];
  // const int in_channels  = 70;  // weight->shape[1];
  // const int kernel_size  = 7;
  const int input_length = input->shape[2];
  const int output_length = input_length - 7 + 1;
  
  dim3 blockDim(512 , 1, 1);    // kernel execution  
  dim3 gridDim( 2 , out_channels / 16, NBATCH);
  
  conv1d_ks7_kernel_1<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf,
    out_channels, input_length, output_length);
}

// conv1d_ks7_2
static __global__ void conv1d_ks7_kernel_2(float *input, float *weight, float *bias, float *output,
                                    int out_channels, int input_length, int output_length) {
  int x = (blockDim.x-6) * blockIdx.x + threadIdx.x;
  int y = blockDim.y * blockIdx.y + threadIdx.y;
  float sum[16] = {0.0, };
  __shared__ float sinput[128];
  
  if(x < input_length) {
    input += blockIdx.z * out_channels * input_length;
    for(int ic = 0; ic < 256; ic ++) {
      sinput[threadIdx.x] = input[ic*input_length + x];
      __syncthreads();
      
      if( x < output_length && threadIdx.x < 122) {
        for(int ts = 0; ts < 16; ts ++) {   
          for(int ks = 0; ks < 7; ks ++)
            sum[ts] += weight[((y*16+ts)*256 + ic) * 8 + ks] * sinput[threadIdx.x + ks];
        }
      }
      __syncthreads();
    }
    if( x < output_length && threadIdx.x < 122) {
      output += blockIdx.z * out_channels * output_length;
      for(int ts = 0; ts < 16; ts ++)   
        output[(y*16+ts) * output_length + x] = fmaxf(   sum[ts] + bias[(y*16+ts)]   ,   0   );
    }
  }  
}
void conv1d_ks7_2(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str) {

  const int out_channels = weight->shape[0];
  // const int in_channels  = 256   // weight->shape[1];
  const int input_length = input->shape[2];
  const int output_length = input_length - 7 + 1;
  
  dim3 blockDim(128 , 1, 1);    // kernel execution  
  dim3 gridDim( 3 , out_channels / 1  /16, NBATCH);
  
  // CHECK_CUDA(cudaGetLastError());
  conv1d_ks7_kernel_2<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf,
    out_channels, input_length, output_length);
}

//conv1d_ks3_withrelu
static __global__ void conv1d_ks3_relu_kernel(float *input, float *weight, float *bias, float *output,
                                    int out_channels, int input_length, int output_length) {
  int x = (blockDim.x-2) * blockIdx.x + threadIdx.x;
  int y = blockIdx.y;
  float sum[16] = {0.0, 0.0};
  __shared__ float sinput[128];
  
  if( x < input_length ) {
    input += blockIdx.z * out_channels * input_length;
    for(int ic = 0; ic < 256; ic ++) {
      sinput[threadIdx.x] = input[ic*input_length + x];
      __syncthreads();
      
      if( x < output_length && threadIdx.x < blockDim.x-2) {
        for(int ts = 0; ts < 16; ts ++) {
          for(int ks = 0; ks < 3; ks ++)
            sum[ts] += weight[((y*16 + ts) * 256 + ic) * 4 + ks] * sinput[threadIdx.x + ks];
        }  
      }
      __syncthreads();
    }
    if(x < output_length && threadIdx.x < blockDim.x-2) {
      output += blockIdx.z * out_channels * output_length;
      for(int ts = 0; ts < 16; ts ++)
        output[(y*16+ts) * output_length + x] = fmaxf(sum[ts] + bias[y*16 + ts], 0);
    }
  }
}
void conv1d_ks3_relu(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str) {

  const int out_channels = weight->shape[0];
  const int input_length = input->shape[2];
  const int output_length = input_length - 3 + 1;
  
  dim3 blockDim(128 , 1, 1);  // kernel execution  
  dim3 gridDim( 1 , out_channels  / 16, NBATCH);
  
  conv1d_ks3_relu_kernel<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf,
    out_channels, input_length, output_length);
  
}
//conv1d_ks3    without relu
static __global__ void conv1d_ks3_kernel(float *input, float *weight, float *bias, float *output,
                                    int out_channels, int input_length, int output_length) {
  int x = (blockDim.x-2) * blockIdx.x + threadIdx.x;
  int y = blockIdx.y;
  float sum[16] = {0.0, 0.0};
  __shared__ float sinput[128];
  
  if( x < input_length ) {
    input += blockIdx.z * out_channels * input_length;
    for(int ic = 0; ic < 256; ic ++) {
      sinput[threadIdx.x] = input[ic*input_length + x];
      __syncthreads();
      
      if( x < output_length && threadIdx.x < blockDim.x-2) {
        for(int ts = 0; ts < 16; ts ++) {
          for(int ks = 0; ks < 3; ks ++)
            sum[ts] += weight[((y*16 + ts) * 256 + ic) * 4 + ks] * sinput[threadIdx.x + ks];
        }  
      }
      __syncthreads();
    }
    if(x < output_length && threadIdx.x < blockDim.x-2) {
      output += blockIdx.z * out_channels * output_length;
      for(int ts = 0; ts < 16; ts ++)
        output[(y*16+ts) * output_length + x] = sum[ts] + bias[y*16 + ts];
    }
  }
}
void conv1d_ks3(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int str) {

  const int out_channels = weight->shape[0];
  const int input_length = input->shape[2];
  const int output_length = input_length - 3 + 1;
  
  dim3 blockDim(128 , 1, 1);  // kernel execution  
  dim3 gridDim( 1 , out_channels  / 16, NBATCH);
  
  conv1d_ks3_kernel<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf,
    out_channels, input_length, output_length);
  
}

///// ##### maxpool1d_kernel ##### /////
static __global__ void maxpool1d_kernel(float *input, float *output,
    int out_channels, int output_length, int input_length, int kernel_size, int stride) {

  int x = blockDim.x * blockIdx.x + threadIdx.x;
  int y = blockDim.y * blockIdx.y + threadIdx.y;
  
  if (x < output_length && y < out_channels) {
    input +=  blockIdx.z * out_channels * input_length;
    output += blockIdx.z * out_channels * output_length;
    float3 tmp = reinterpret_cast<float3 *>(&input[y*input_length + x*stride])[0];
    output[y * output_length + x] = fmaxf(fmaxf(tmp.x, tmp.y), tmp.z);
  }
}
void maxpool1d(gpuTensor *input, gpuTensor *output, int kernel_size, int stride, int str) {
  int input_length = input->shape[2];
  int out_channels = output->shape[1];
  int output_length = output->shape[2];
  
  dim3 blockDim(8 , 8, 1);
  dim3 gridDim( (output_length-1)/8+1 , (out_channels-1)/8+1, NBATCH);
  maxpool1d_kernel<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, output->buf, out_channels, output_length, input_length, kernel_size, stride);
}


///// ##### linear_kernel ##### /////
static __device__ void inWarpReduction_linerKernel(volatile float *wdata, int wx) {
  wdata[wx] += wdata[wx + 32];  wdata[wx] += wdata[wx + 16];  wdata[wx] += wdata[wx + 8];
  wdata[wx] += wdata[wx + 4];   wdata[wx] += wdata[wx + 2];   wdata[wx] += wdata[wx + 1];
}
// linear_kernel1  : with relu
static __global__ void linear_kernel1(float *input, float *weight, float *bias, float *output, int in_channels, int out_channels) {
  int lx = threadIdx.x;
  int y = blockIdx.y;
  float sum = 0.0;
  __shared__ float sdata[256];
  
  weight += y * in_channels;
  input += blockIdx.z * in_channels;
  for(int i = lx; i < in_channels; i += 256)
    sum += input[i] * weight[i];
  sdata[lx] = sum;
  __syncthreads();
  
  if(lx < 128)  { sdata[lx] += sdata[lx+128]; }  __syncthreads();
  if(lx < 64)   { sdata[lx] += sdata[lx+64];  }  __syncthreads();
  if(lx < 32)   {
    inWarpReduction_linerKernel(sdata, lx); 
    if(lx == 0) {
      output[blockIdx.z * out_channels + y] = fmaxf(   sdata[0] + bias[y]   ,   0   );   // with relu
    }
  }
}
void linear1(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int in_channels, int str) {
  int out_channels = output->shape[1];
  
  dim3 blockDim(256, 1, 1);
  dim3 gridDim(1, out_channels, NBATCH);
  linear_kernel1<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf, in_channels, out_channels);
}


// linear_kernel2
static __global__ void linear_kernel2(float *input, float *weight, float *bias, float *output, int in_channels, int out_channels) {
  int lx = threadIdx.x;
  int y = blockIdx.y;
  float sum = 0.0;
  __shared__ float sdata[256];
  
  weight += y * in_channels;
  input += blockIdx.z * in_channels;
  for(int i = lx; i < in_channels; i += 256)
    sum += input[i] * weight[i];
  sdata[lx] = sum;
  __syncthreads();
  
  if(lx < 128)  { sdata[lx] += sdata[lx+128]; }  __syncthreads();
  if(lx < 64)   { sdata[lx] += sdata[lx+64];  }  __syncthreads();
  if(lx < 32)   {
    inWarpReduction_linerKernel(sdata, lx); 
    if(lx == 0)
      output[blockIdx.z * out_channels + y] = sdata[0] + bias[y];
  }
}
static __global__ void getMaxIdx_kernel(float *output, float *buffer_maxidx) {
  if(threadIdx.x < NBATCH) {
  
    int max_idx = 0;
    float4 tmp = reinterpret_cast<float4 *>(&output[threadIdx.x * 4])[0];
    if(tmp.x < tmp.y) { tmp.x = tmp.y; max_idx = 1; }
    if(tmp.x < tmp.z) { tmp.x = tmp.z; max_idx = 2; }
    if(tmp.x < tmp.w) { max_idx = 3; }
    
    buffer_maxidx[threadIdx.x] = max_idx;
  }
}
void linear2(gpuTensor *input, gpuTensor *weight, gpuTensor *bias, gpuTensor *output, int in_channels, int str) {
  int out_channels = output->shape[1];
  
  dim3 blockDim(256, 1, 1);
  dim3 gridDim(1, out_channels, NBATCH);
  linear_kernel2<<<gridDim, blockDim, 0, stream1[str]>>>(
    input->buf, weight->buf, bias->buf, output->buf, in_channels, out_channels);
  getMaxIdx_kernel<<<1, NBATCH, 0, stream1[str]>>>(output->buf, g_a_maxidx[str]->buf);
}


///// ##### layernorm_kernel ##### /////
static __device__ void inWarpReduction(volatile float *wdata, volatile float *wdata2, int wx) {
  wdata[wx] += wdata[wx + 32];  wdata[wx] += wdata[wx + 16];  wdata[wx] += wdata[wx + 8];
  wdata[wx] += wdata[wx + 4];   wdata[wx] += wdata[wx + 2];   wdata[wx] += wdata[wx + 1];
  
  wdata2[wx] += wdata2[wx + 32];  wdata2[wx] += wdata2[wx + 16];  wdata2[wx] += wdata2[wx + 8];
  wdata2[wx] += wdata2[wx + 4];   wdata2[wx] += wdata2[wx + 2];   wdata2[wx] += wdata2[wx + 1];
}
static __global__ void layernorm_reduction(float *input, float *means, int num_elem) {
  int lx = threadIdx.x;
  __shared__ float sdata[256];
  __shared__ float sdata2[256];
  sdata[lx] = 0;
  sdata2[lx] = 0;
  
  input += blockIdx.y * num_elem;
  for(int i = lx; i < num_elem; i += 256)  {
    float tmp = input[i];
    sdata[lx] += tmp;
    sdata2[lx] += tmp*tmp;  
  }
  __syncthreads();
  
  if(lx < 128)  { sdata[lx] += sdata[lx+128];  sdata2[lx] += sdata2[lx+128]; }  __syncthreads();
  if(lx < 64)   { sdata[lx] += sdata[lx+64];   sdata2[lx] += sdata2[lx+64];  }  __syncthreads();
  if(lx < 32) {
    inWarpReduction(sdata, sdata2, lx);
    means += blockIdx.y * 3;
    if(lx == 0) {
      means[0] = sdata[0] / num_elem;
      means[1] = sdata2[0] / num_elem;
      means[2] = sqrtf(means[1] - means[0] * means[0] + 1e-5);      
    }
  }
}
static __global__ void layernorm_norm(float *input, float *gamma, float *beta, float *output, 
                                      int num_elem, float *means) {
  int x = blockDim.x * blockIdx.x + threadIdx.x;
  input  += blockIdx.y * num_elem; 
  means  += blockIdx.y * 3; 
  output += blockIdx.y * num_elem; 
  output[x] = fmaxf(   (input[x] - means[0]) / means[2] * gamma[x] + beta[x]   ,   0   );  // with relu
}
void layernorm(gpuTensor *input, gpuTensor *gamma, gpuTensor *beta, gpuTensor *output, int str) {
  
  // `means[0]` : E[X],   `means[1]` : E[X^2],     `means[2]` : stdev
  dim3 blockDim(256, 1);
  dim3 gridDim(1, NBATCH);
  layernorm_reduction<<<gridDim, blockDim, 0, stream1[str]>>>(input->buf, means[str]->buf, input->num_elem / NBATCH);

  dim3 blockDim2(32, 1);
  dim3 gridDim2((input->num_elem / NBATCH) / 32, NBATCH);
  layernorm_norm<<< gridDim2, blockDim2, 0, stream1[str]>>>(
    input->buf, gamma->buf, beta->buf, output->buf, input->num_elem / NBATCH, means[str]->buf);
}



// load the parameter binary file and store parameters into Tensors
// Only the first process (root, mpi_rank == 0) has the parameter
// You must broadcast it to the others
void initialize_classifier(float *parameter, int N) {            //////// initialize ////////
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world_size);
         
  cgpu = mpi_rank % 4;   // % node
         
  if(mpi_rank != 0)
    parameter = (float *)malloc((4+OFFSET21) * sizeof(float));
  MPI_Bcast(parameter, 4+OFFSET21, MPI_FLOAT, 0, MPI_COMM_WORLD);
    
  // read parameters and activations
  w_conv1 = new Tensor({256, 70, 7}, parameter + OFFSET0,      7);
  b_conv1 = new Tensor({256}, parameter + OFFSET1);
  gamma_conv1 = new Tensor({256, 1008}, parameter + OFFSET2);
  beta_conv1 = new Tensor({256, 1008}, parameter + OFFSET3);
  w_conv2 = new Tensor({256, 256, 7}, parameter + OFFSET4,      7);
  b_conv2 = new Tensor({256}, parameter + OFFSET5);
  w_conv3 = new Tensor({256, 256, 3}, parameter + OFFSET6,      3);
  b_conv3 = new Tensor({256}, parameter + OFFSET7);
  w_conv4 = new Tensor({256, 256, 3}, parameter + OFFSET8,      3);
  b_conv4 = new Tensor({256}, parameter + OFFSET9);
  w_conv5 = new Tensor({256, 256, 3}, parameter + OFFSET10,      3);
  b_conv5 = new Tensor({256}, parameter + OFFSET11);
  w_conv6 = new Tensor({256, 256, 3}, parameter + OFFSET12,      3);
  b_conv6 = new Tensor({256}, parameter + OFFSET13);
  gamma_conv6 = new Tensor({256, 102}, parameter + OFFSET14);
  beta_conv6 = new Tensor({256, 102}, parameter + OFFSET15);
  w_fc1 = new Tensor({1024, 8704}, parameter + OFFSET16);
  b_fc1 = new Tensor({1024}, parameter + OFFSET17);
  w_fc2 = new Tensor({1024, 1024}, parameter + OFFSET18);
  b_fc2 = new Tensor({1024}, parameter + OFFSET19);
  w_fc3 = new Tensor({4, 1024}, parameter + OFFSET20);
  b_fc3 = new Tensor({4}, parameter + OFFSET21);

  a_conv1 = new Tensor({NBATCH, 256, 1008});
  a_layernorm1 = new Tensor({NBATCH, 256, 1008});
  a_relu1 = new Tensor({NBATCH, 256, 1008});
  a_pool1 = new Tensor({NBATCH, 256, 336});
  a_conv2 = new Tensor({NBATCH, 256, 330});
  a_relu2 = new Tensor({NBATCH, 256, 330});
  a_pool2 = new Tensor({NBATCH, 256, 110});
  a_conv3 = new Tensor({NBATCH, 256, 108});
  a_relu3 = new Tensor({NBATCH, 256, 108});
  a_conv4 = new Tensor({NBATCH, 256, 106});
  a_relu4 = new Tensor({NBATCH, 256, 106});
  a_conv5 = new Tensor({NBATCH, 256, 104});
  a_relu5 = new Tensor({NBATCH, 256, 104});
  a_conv6 = new Tensor({NBATCH, 256, 102});
  a_layernorm6 = new Tensor({NBATCH, 256, 102});
  a_relu6 = new Tensor({NBATCH, 256, 102});
  a_pool6 = new Tensor({NBATCH, 256, 34});
  a_collapse = new Tensor({NBATCH, 8704});
  a_linear1 = new Tensor({NBATCH, 1024});
  a_relu7 = new Tensor({NBATCH, 1024});
  a_linear2 = new Tensor({NBATCH, 1024});
  a_relu8 = new Tensor({NBATCH, 1024});
  a_linear3 = new Tensor({NBATCH, 4});
  
  char processor_name[20];
    int name_len;
    MPI_Get_processor_name(processor_name, &name_len);
    MPI_Barrier(MPI_COMM_WORLD);
/*    if(mpi_rank == 0) {
      printf("\n");
    }
    if(cgpu == 0)
      printf("(%s) Hello world, rank %d out of %d, device %d\n", processor_name, mpi_rank, mpi_world_size, cgpu);
  
    cudaDeviceProp prop;      cudaGetDeviceProperties(&prop, i);
    printf("\n[rank %d] device %d: %s\t", mpi_rank, i, prop.name);
  */
  
  // create stream
  cudaSetDevice(cgpu);
  for(int str = 0; str < NSTREAM; str++) {
    cudaStreamCreate(&stream1[str]);
    cudaStreamCreate(&stream2[str]);
    cudaStreamCreate(&stream3[str]);
  }  
  

  // cudamalloc parameters
  g_b_conv1 = new gpuTensor(b_conv1);    g_w_conv1 = new gpuTensor(w_conv1);  
  g_gamma_conv1 = new gpuTensor(gamma_conv1);  g_beta_conv1 = new gpuTensor(beta_conv1);
  g_w_conv2 = new gpuTensor(w_conv2);    g_b_conv2 = new gpuTensor(b_conv2);
  g_w_conv3 = new gpuTensor(w_conv3);    g_b_conv3 = new gpuTensor(b_conv3);
  g_w_conv4 = new gpuTensor(w_conv4);    g_b_conv4 = new gpuTensor(b_conv4);
  g_w_conv5 = new gpuTensor(w_conv5);    g_b_conv5 = new gpuTensor(b_conv5);
  g_w_conv6 = new gpuTensor(w_conv6);    g_b_conv6 = new gpuTensor(b_conv6);
  g_gamma_conv6 = new gpuTensor(gamma_conv6);  g_beta_conv6 = new gpuTensor(beta_conv6);
  g_w_fc1 = new gpuTensor(w_fc1);        g_b_fc1 = new gpuTensor(b_fc1);
  g_w_fc2 = new gpuTensor(w_fc2);        g_b_fc2 = new gpuTensor(b_fc2);
  g_w_fc3 = new gpuTensor(w_fc3);        g_b_fc3 = new gpuTensor(b_fc3);
  
  // cudamalloc activations
  for(int i = 0; i < NSTREAM; i ++) {
    g_a_conv1[i] = new gpuTensor(a_conv1);    g_a_layernorm1[i] = new gpuTensor(a_layernorm1);
    g_a_pool1[i]  = new gpuTensor(a_pool1);
    g_a_conv2[i] = new gpuTensor(a_conv2);  g_a_pool2[i] = new gpuTensor(a_pool2);
    g_a_conv3[i] = new gpuTensor(a_conv3);  
    g_a_conv4[i] = new gpuTensor(a_conv4);  
    g_a_conv5[i] = new gpuTensor(a_conv5); 
    g_a_conv6[i] = new gpuTensor(a_conv6);    g_a_layernorm6[i] = new gpuTensor(a_layernorm6);
    g_a_pool6[i]  = new gpuTensor(a_pool6);  
    g_a_linear1[i] = new gpuTensor(a_linear1);  
    g_a_linear2[i] = new gpuTensor(a_linear2);  
    g_a_linear3[i] = new gpuTensor(a_linear3);
    g_a_maxidx[i] = new gpuTensor({NBATCH, 1});
    
    // 
    g_input[i] = new gpuTensor({NBATCH, VOCAB_SIZE, MAX_LENGTH});
    means[i]   = new gpuTensor({NBATCH, 3});  
  }
  for(int i = 0; i < MAX_N; i ++) {
    cudaEventCreate(&check_input_start[i], cudaEventDisableTiming);
    cudaEventCreate(&check_input_end[i], cudaEventDisableTiming);
    cudaEventCreate(&check_output_start[i], cudaEventDisableTiming);
    cudaEventCreate(&check_output_end[i], cudaEventDisableTiming);
  }

  cudaMallocHost(&local_output, N * sizeof(float));
  cudaMallocHost(&local_input, N * sizeof(float) * VOCAB_SIZE * MAX_LENGTH);
    
  cudaFree(parameter);
  

  BS[0] = N/16 / 8;
  BS[1] = N/16 / 4;
  BS[2] = N/16 / 4;
  BS[3] = N/16 / 4;
  BS[4] = N/16 / 8;
   
  mpi_offset[0] = 0;
  mpi_offset[1] = BS[0] * 16;
  mpi_offset[2] = (BS[0] + BS[1]) * 16;
  mpi_offset[3] = (BS[0] + BS[1] + BS[2]) * 16;
  mpi_offset[4] = (BS[0] + BS[1] + BS[2] + BS[3]) * 16;
  mpi_offset[5] = (BS[0] + BS[1] + BS[2] + BS[3] + BS[4]) * 16;
  
  cudaDeviceSynchronize();
  MPI_Barrier(MPI_COMM_WORLD);
}

// Free all dynamically allocated variables
void finalize_classifier() {
  
  delete w_conv1;  delete b_conv1;  delete w_conv2;  delete b_conv2;  delete w_conv3;  delete b_conv3;
  delete w_conv4;  delete b_conv4;  delete w_conv5;  delete b_conv5;  delete w_conv6;  delete b_conv6;
  delete w_fc1;    delete b_fc1;    delete w_fc2;    delete b_fc2;    delete w_fc3;    delete b_fc3;
  delete gamma_conv1;  delete gamma_conv6;  delete beta_conv1;  delete beta_conv6;
  delete a_conv1;  delete a_layernorm1;  delete a_relu1;  delete a_pool1;
  delete a_conv2;  delete a_relu2;  delete a_pool2;  delete a_conv3;  delete a_relu3;
  delete a_conv4;  delete a_relu4;  delete a_conv5;  delete a_relu5;
  delete a_conv6;  delete a_layernorm6;  delete a_relu6;  delete a_pool6;
  delete a_collapse;  delete a_linear1;  delete a_relu7;  delete a_linear2;  delete a_relu8;
  delete a_linear3;
  
  cudaSetDevice(cgpu);
  delete g_w_conv1;  delete g_b_conv1;  delete g_gamma_conv1;  delete g_beta_conv1;
  delete g_w_conv2;  delete g_b_conv2;  delete g_w_conv3;  delete g_b_conv3;
  delete g_w_conv4;  delete g_b_conv4;  delete g_w_conv5;  delete g_b_conv5;
  delete g_w_conv6;  delete g_b_conv6;  delete g_gamma_conv6;  delete g_beta_conv6;
  delete g_w_fc1;  delete g_b_fc1;  delete g_w_fc2;  delete g_b_fc2;  delete g_w_fc3;  delete g_b_fc3;
  
  for(int i = 0; i < MAX_N; i ++) {
    cudaEventDestroy(check_input_start[i]);
    cudaEventDestroy(check_input_end[i]);
    cudaEventDestroy(check_output_start[i]);
    cudaEventDestroy(check_output_end[i]);
  }
  
  for(int i = 0; i < NSTREAM; i ++) {
    delete g_a_conv1[i];  delete g_a_layernorm1[i];  delete g_a_pool1[i];
    delete g_a_conv2[i];  delete g_a_pool2[i];  delete g_a_conv3[i];  delete g_a_conv4[i];   delete g_a_conv5[i];
    delete g_a_conv6[i];  delete g_a_layernorm6[i];  delete g_a_pool6[i];
    delete g_a_linear1[i];   delete g_a_linear2[i];  delete g_a_linear3[i];
    
    delete g_input[i];
    delete means[i];
    
    cudaStreamDestroy(stream1[i]);
    cudaStreamDestroy(stream2[i]);
    cudaStreamDestroy(stream3[i]);
  }
  cudaFree(local_input);
  cudaFree(local_output);
  
  cudaDeviceSynchronize();
  MPI_Barrier(MPI_COMM_WORLD);
}
