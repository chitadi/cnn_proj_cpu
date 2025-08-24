#include "consts.h"

int num_kernels_hidden_layer[4] = {32, 64, 128, 128};
int hidden_layers = 4;

int num_fcl = 3;
int num_neurons[3] = {512,256,10};

int stride = 1;
int window = 2;

float learning_rate = 0.01f;
int batch_size = 32;
int epochs = 90;
float momentum = 0.9f;
float CLIP_MIN = -10.0f;
float CLIP_MAX = 10.0f;
float lambda = 0.0001f;

// attempt 1 - proper fail
// 16,32,32
// 256,10
// 0.01 

// attempt 2 - 41.3%
// 16,32,32
// 256,128,10
// 0.001

// attempt 3 - less than 10% training accuracy in 2nd epoch bailed
// 16,32,64
// 256,128,10
// 0.001

// attempt 4 - 30%
// 16,32,32
// 512,128,10
// 0.001

// attempt 5 
// 16,32,32
// 256,128,10
// 0.005

// attempt 6 - will probably peak at 35 ish percent
// 16,32,32 
// 512, 10 
// 0.001

// attempt 7 - 
// same as attempt 2 but with the entire dataset

// attempt 8 - 
// same as attempt 2 but with the entire dataset and scheduled learning rate

// attempt 9 - 
// same as attempt 2 but with the entire dataset and scheduled learning rate and xavier initialisation of weights and kernels

// should try 
// 16,32,64
// 512, 10
// 0.001 on a larger dataset 