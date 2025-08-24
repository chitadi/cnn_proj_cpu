#ifndef FCL_LAYER_H
#define FCL_LAYER_H

#include <vector>
#include "consts.h"

using namespace std;

// Image flattening utilities
int flatten(Image &pool, Flat &flat);

// Weight initialization
int initialise_weights(vector<vector<float>> &velocity_fcl, vector<vector<float>> &weights, int num_output, Flat &flat);
int initialise_weights_bias(vector<float> &velocity_fcl_bias, vector<float> &weights_bias, int num_output);

// Fully connected layer forward pass
int fully_connected_layer(Flat &flat, vector<vector<float>> &weights, Flat &output, vector<float> &weights_bias, bool first_itr);

// Activation and output functions
int relu(vector<float> &output);
int softmax(vector<float> &output, vector<float> &softmax_output);
int cross_entropy(vector<float> &softmax_output, float &loss, int (&label)[10]);

// Full FCL pipeline
int output_layer(Flat &flat,
                 vector<vector<vector<float>>> &weights,
                 vector<vector<float>> &weights_bias,
                 vector<vector<vector<float>>> &velocity_fcl,
                 vector<vector<float>> &velocity_fcl_bias,
                 vector<Flat> &output,
                 float &loss,
                 bool first_itr);

#endif // FCL_LAYER_H
