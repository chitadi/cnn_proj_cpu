#ifndef EXECUTE_H
#define EXECUTE_H

#include <vector>
#include <algorithm>
#include "consts.h"     // For global constants and structs
#include "hidden_layer.h"

using namespace std;

int argmax(std::vector<float> &vec);

void normalize_image(Image &img);

void augment_image(Image &img);

// Initialiser for kernels, biases, weights, etc.
int initialise(
    vector<vector<vector<vector<vector<float>>>>> &kernels_list,
    vector<vector<vector<vector<vector<float>>>>> &rotated_kernel_list,
    vector<vector<float>> &bias_list,
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    vector<vector<vector<vector<vector<float>>>>> &velocity_kernels,
    vector<vector<float>> &velocity_kernels_bias,
    vector<vector<vector<float>>> &velocity_fcl,
    vector<vector<float>> &velocity_fcl_bias
    // vector<Flat> &output
);

int initialise_accumulators(
    vector<vector<float>> &db_accum, 
    vector<vector<float>> &db_fcl_accum, 
    vector<vector<vector<vector<vector<float>>>>> &dK_accum, 
    vector<vector<vector<float>>> &dW_accum,
    const vector<vector<vector<float>>> &weights, 
    const vector<vector<vector<vector<vector<float>>>>> &kernel_list
);

int update_rotated_kernel(
    vector<vector<vector<vector<vector<float>>>>> &kernels_list,
    vector<vector<vector<vector<vector<float>>>>> &rotated_kernel_list
);

// Core training loop per batch
int process_batch(
    vector<Image> &batch,
    vector<vector<vector<vector<vector<float>>>>> &kernels_list,
    vector<vector<float>> &bias_list,
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    float &batch_loss,
    bool first_itr,
    vector<vector<vector<vector<vector<float>>>>> &rotated_kernel_list,
    vector<vector<vector<vector<vector<float>>>>> &velocity_kernels,
    vector<vector<float>> &velocity_kernels_bias,
    vector<vector<vector<float>>> &velocity_fcl,
    vector<vector<float>> &velocity_fcl_bias
    // vector<Flat> &output
);

// Forward pass through CNN + FCL
int forward_pass(
    Image &image,
    vector<vector<vector<vector<vector<float>>>>> &kernels_list, 
    vector<Image> &image_map,
    vector<Image> &pool,
    vector<vector<float>> &bias_list,
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    vector<vector<vector<float>>> &velocity_fcl,
    vector<vector<float>> &velocity_fcl_bias,
    float &batch_loss,
    bool first_itr,
    vector<Flat> &output,
    Flat &unpool,
    vector<Image> &conv_output);


// Backward pass through CNN + FCL
int backward_pass(
    Image &original_input,
    Flat &flat_input,
    vector<vector<vector<vector<vector<float>>>>> &kernel_list,
    vector<vector<vector<float>>> &weights, 
    vector<vector<float>> &weights_bias, 
    vector<Image> &image_map,  
    vector<Image> &pool,       
    vector<vector<float>> &db_fcl_accum,
    vector<vector<vector<float>>> &dW_accum,
    vector<vector<float>> &db_accum,
    vector<vector<vector<vector<vector<float>>>>> &dK_accum,
    vector<Flat> &flat_output,
    vector<Image> &conv_output,
    vector<vector<vector<vector<vector<float>>>>> &rotated_kernel_list,
    bool first_itr); 

// FCL backpropagation
int fcl_backward_pass(
    Flat &flat, 
    vector<Flat> &output,
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    vector<float> &delta_inner,
    vector<vector<float>> &db_accum,
    vector<vector<vector<float>>> &dW_accum);

// Convolutional backpropagation
int conv_backward_pass(
    Image &original_input,
    vector<vector<vector<float>>> &loss,
    vector<Image> &image_map,
    vector<Image> &pool,
    vector<vector<vector<vector<vector<float>>>>> &kernel_list,
    vector<vector<float>> &db_accum,
    vector<vector<vector<vector<vector<float>>>>> &dK_accum,
    vector<Image> &conv_output,
    vector<vector<vector<vector<vector<float>>>>> &rotated_kernel_list,
    bool first_itr
);

// Gradient update (FCL + Conv)
int update_weights(
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    vector<vector<vector<vector<vector<float>>>>> &kernel_list,
    vector<vector<float>> &bias_list,
    float batch_loss,
    vector<vector<vector<float>>> &dW_accum, 
    vector<vector<float>> &db_fcl_accum, 
    vector<vector<vector<vector<vector<float>>>>> &dK_accum, 
    vector<vector<float>> &db_accum,
    vector<vector<vector<vector<vector<float>>>>> &velocity_kernels,
    vector<vector<float>> &velocity_kernels_bias,
    vector<vector<vector<float>>> &velocity_fcl,
    vector<vector<float>> &velocity_fcl_bias
);

int update_weights_fcl(
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    vector<vector<vector<float>>> &dW_accum,
    vector<vector<float>> &db_fcl_accum,
    vector<vector<vector<float>>> &velocity_fcl,
    vector<vector<float>> &velocity_fcl_bias
);

int update_weights_conv(
    vector<vector<vector<vector<vector<float>>>>> &kernel_list,
    vector<vector<float>> &bias_list,
    vector<vector<vector<vector<vector<float>>>>> &dK_accum,
    vector<vector<float>> &db_accum,
    vector<vector<vector<vector<vector<float>>>>> &velocity_kernels,
    vector<vector<float>> &velocity_kernels_bias
);

// Test pass and accuracy evaluation
float process_test(
    vector<Image> &images,
    vector<vector<vector<vector<vector<float>>>>> &kernel_list,
    vector<vector<float>> &bias_list,
    vector<vector<vector<float>>> &weights,
    vector<vector<float>> &weights_bias,
    float &batch_loss
);

#endif // EXECUTE_H
