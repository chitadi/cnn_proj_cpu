#ifndef BACKPROP_CONV_H
#define BACKPROP_CONV_H

#include <vector>

using namespace std;

// Utility
int rotate_180(vector<vector<float>> &input, vector<vector<float>> &output);

// Unflatten a 1D vector into a 3D tensor
int unflatten(vector<float> &flattened, vector<vector<vector<float>>> &unflattened, int height, int width, int num_kernels);

// Backward pooling operation
int reverse_max_pool(vector<vector<vector<float>>> &loss, 
                     vector<vector<vector<float>>> &image_map, 
                     vector<vector<vector<float>>> &unpool, 
                     int stride, int dim);

// Backward pass through convolutional layer
int backpropagation_conv(vector<vector<vector<float>>> &loss, 
                         vector<vector<vector<float>>> &image_map, 
                         vector<vector<vector<vector<float>>>> &kernel_list, 
                         vector<float> &bias_accum, 
                         vector<vector<vector<vector<float>>>> &dK_accum,
                         vector<vector<vector<float>>> &loss_inner,
                         vector<vector<vector<vector<float>>>> &rotated_kernel,
                         bool first_itr);

// Gradient of convolutional kernel wrt input
int apply_kernel_backprop(vector<vector<vector<float>>> &image_map,
                          vector<vector<vector<vector<float>>>> &dK,
                          vector<vector<vector<float>>> &loss);

// Full convolution used for gradient wrt input image
int apply_full_kernel_backprop(
    vector<vector<vector<vector<float>>>> &kernel,
    vector<vector<vector<float>>> &loss,
    vector<vector<vector<float>>> &dX,
    vector<vector<vector<vector<float>>>> &rotated_kernel,
    bool first_itr);

#endif // BACKPROP_CONV_H
