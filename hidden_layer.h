#ifndef HIDDEN_LAYER_H
#define HIDDEN_LAYER_H

#include <vector>
#include <cstdint>
#include "consts.h" // for window, stride, and Flat/Image struct if you define them there

using namespace std;

// Function to initialize a convolution kernel
int initialise_kernel(vector<vector<vector<vector<float>>>> &velocity_kernels,vector<vector<vector<vector<float>>>> &kernel_list, int depth, int dim, int index);

// Function to initialize a bias vector for convolution kernels
int initialise_bias(vector<float> &velocity_bias_list,vector<float> &bias_list, int index);

// Forward declarations for convolution and pooling (commented versions you may later restore)

int apply_kernel(Image &input_image,
                 vector<vector<vector<vector<float>>>> &kernel_list,
                 Image &output_map,
                 vector<float> &bias_list);

int max_pool(Image &image_map, Image &pool);


#endif // HIDDEN_LAYER_H
