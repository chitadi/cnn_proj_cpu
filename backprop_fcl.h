#ifndef BACKPROP_FCL_H
#define BACKPROP_FCL_H

#include <vector>

using namespace std;

// Function declarations
int transpose_matrix(vector<vector<float>> &weights, vector<vector<float>> &transposed_weights);

int outer_product(vector<vector<float>> &result, vector<float> &delta, vector<float> &input);

int matrix_vector_multiply(vector<float> &result, vector<vector<float>> &weights, vector<float> &input);

int backpropogation_outer_layer(vector<float> &delta_outer, 
                                 vector<vector<float>> &weights, 
                                 vector<float> &weights_bias, 
                                 vector<float> &input, 
                                 int (&label)[10], 
                                 vector<float> &delta_inner,
                                 vector<float> &db_accum,
                                 vector<vector<float>> &dW_accum);

int backpropogation_fcl(vector<float> &delta_outer, 
                        vector<vector<float>> &weights, 
                        vector<float> &weights_bias, 
                        vector<float> &input, 
                        vector<float> &delta_inner,
                        vector<float> &db_accum,
                        vector<vector<float>> &dW_accum);

#endif // BACKPROP_FCL_H
