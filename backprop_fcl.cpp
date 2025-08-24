#include <cstdint>
#include <vector>
#include <iostream>
#include <string>
#include <stdio.h>
#include <stdlib.h> 
#include <cmath>
#include <chrono>
#include "backprop_conv.h"
#include "backprop_fcl.h"
#include "consts.h"

using namespace std;

int transpose_matrix(vector<vector<float>> &weights, vector<vector<float>> &transposed_weights){
    transposed_weights.resize(weights[0].size(), vector<float>(weights.size()));
    for(int i=0;i<weights[0].size();i++){
        for(int j=0;j<weights.size();j++){
            transposed_weights[i][j] = weights[j][i];
        }
    }
    return 0;
}

int outer_product(vector<vector<float>> &result,   // this is specifically for 1D matrix
                  vector<float> &delta, 
                  vector<float> &input) 
{
    size_t m = delta.size();
    size_t n = input.size();
    result.resize(m, vector<float>(n));

    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            result[i][j] = delta[i] * input[j];
        }
    }
    return 0;
}

int matrix_vector_multiply(vector<float> &result, vector<vector<float>> &weights, vector<float> &input){ // only for mxn into nx1 matrices
    size_t m = weights.size();
    size_t n = weights[0].size();
    vector<float> temp(m,0.0f);
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            temp[i] += weights[i][j] * input[j];
        }
    }
    result = temp;
    return 0;
}

int backpropogation_outer_layer(vector<float> &delta_outer, 
                            vector<vector<float>> &weights, 
                            vector<float> &weights_bias, 
                            vector<float> &input, 
                            int (&label)[10], 
                            vector<float> &delta_inner,
                            vector<float> &db_accum,
                            vector<vector<float>> &dW_accum){

    // delta is the gradient wrt z or the change in loss with respect to the output of that layer = dL/dz
    // delta for the last layer = output - label
    // for z = Wx + b, we need to find dL/dW and dL/db
    // dL/dW = delta * x(transposed)
    // dL/db = delta

    // the sequence of passing is 
    // x(input) -> z1 -> h(1) which is after it becomes relu 
    // h(1) -> z2 -> h(2) which is after it becomes relu
    // h(2) -> z3 -> output
    // output -> loss

    // so when we go back as well we pass it on to h1 and h2 not directly the layers itself. so what we need to pass from layer 3 to layer 2 is 
    // dL/dh(2)
    // dL/dh(2) = W3(tranpose) * dL/dz
    if (delta_outer.size() < 10) {
        cerr << "ERROR: delta_outer size is " << delta_outer.size() << ", expected 10." << endl;
        exit(1);
    }
    // cout << "delta_outer size: " << delta_outer.size() << endl;
    //     cout << "[Debug] delta_outer before - label: ";
    // for (float val : delta_outer) cout << val << " ";
    // cout << endl;

    // cout << "[Debug] label: ";
    // for (int i = 0; i < 10; i++) cout << label[i] << " ";
    // cout << endl;

    delta_inner.resize(input.size(),0.0f);
    for(int i=0;i<10;i++){
        delta_outer[i] -= label[i]; // delta_outer is dL/dz
    }
    float norm = 0.0f;
for (float x : delta_outer) norm += x * x;
// cout << "[Monitor] delta_outer L2 norm: " << sqrt(norm) << endl;
    // for dL/dW
    vector<vector<float>> dW;
    outer_product(dW, delta_outer, input);
    float max_dw = -1e9, min_dw = 1e9;
    for (int i = 0; i < dW.size(); i++) {
        for (int j = 0; j < dW[i].size(); j++) {
            if (dW[i][j] > max_dw) max_dw = dW[i][j];
            if (dW[i][j] < min_dw) min_dw = dW[i][j];
        }
    }
    // cout << "[Monitor] dW range (outer layer): [" << min_dw << ", " << max_dw << "]" << endl;

 

    // cout<< "outer_product done"<<endl;
    // for dL/db
    vector<float> db = delta_outer;
    // cout<< "db done"<<endl;
    // cout<<"weights.size(): "<<weights.size()<<endl;
    for(int i=0;i<weights.size();i++){
        // cout << "dW_accum[" << i << "]: " << dW_accum.size() << "x" << dW_accum[0].size() << endl;
        // cout << "dW (outer product): " << dW.size() << "x" << dW[0].size() << endl;
        for(int j=0;j<weights[i].size();j++){
            dW_accum[i][j] += dW[i][j];
            // if (i == 0 && j == 0) {
            //     cout << "[Check] Accumulating: dW[" << i << "][" << j << "] = " << dW[i][j] << " -> dW_accum = " << dW_accum[i][j] << endl;
            // }
        }
    }
    for(int i=0;i<weights_bias.size();i++){
        db_accum[i] += db[i];
        }
    // cout<< "no crash"<<endl;
    // pass to h(2) i.e dL/dh(2)
    vector<vector<float>> weights_transposed;
    transpose_matrix(weights, weights_transposed);
    // cout<< "transpose_matrix done"<<endl;
    matrix_vector_multiply(delta_inner, weights_transposed, delta_outer);
    // cout<< "matrix_vector_multiply done"<<endl;

    // now multiply with derivative of activation function of the input of the previous layer to get
    // the derivative of relu is just put positive to 1 and negative to 0 
    // so take the input of the previous layer, apply the derivative and then multiply with delta_inner to get 
    // dL/dz(prev)
    vector<float> input_deriv(input.size(),0.0f);
    // Use pre-activation from the previous FCL layer for ReLU derivative
    for (int i = 0; i < input.size(); i++) {
        float z = input[i];  // <- this 'input' should now be pre_activation
        delta_inner[i] *= (z > 0.0f) ? 1.0f : 0.0f;
    }
    // now pass delta_inner to the previous layer just the same way we started with the difference as delta.
    return 0;
}

int backpropogation_fcl(vector<float> &delta_outer, 
                        vector<vector<float>> &weights, 
                        vector<float> &weights_bias, 
                        vector<float> &input, 
                        vector<float> &delta_inner,
                        vector<float> &db_accum,
                        vector<vector<float>> &dW_accum){
    
    // only difference between this function and outer layer is that we already have delta passed into the function
    // we dont need to subtract anything
    
    // for dL/dW
    vector<vector<float>> dW;
    outer_product(dW, delta_outer, input);
    float max_dw = -1e9, min_dw = 1e9;
    for (int i = 0; i < dW.size(); i++) {
        for (int j = 0; j < dW[i].size(); j++) {
            if (dW[i][j] > max_dw) max_dw = dW[i][j];
            if (dW[i][j] < min_dw) min_dw = dW[i][j];
        }
    }
    // cout << "[Monitor] dW range (FCL): [" << min_dw << ", " << max_dw << "]" << endl;

    // for dL/db
    vector<float> db = delta_outer;

    // // update weights
    // for(int i=0;i<weights.size();i++){
    //     for(int j=0;j<weights[i].size();j++){
    //         weights[i][j] -= learning_rate * dW[i][j];
    //     }
    // }
    // // update bias
    // for(int i=0;i<weights_bias.size();i++){
    //     weights_bias[i] -= learning_rate * db[i];
    // }
    // update weights
    for(int i=0;i<weights.size();i++){
        for(int j=0;j<weights[i].size();j++){
            dW_accum[i][j] += dW[i][j];
        }
    }
    // update bias
    for(int i=0;i<weights_bias.size();i++){
        db_accum[i] += db[i];
    }

    // pass to h(1) i.e dL/dh(1)
    vector<vector<float>> weights_transposed;
    transpose_matrix(weights, weights_transposed);
    matrix_vector_multiply(delta_inner, weights_transposed, delta_outer);

    // dL/dz(prev)
    vector<float> input_deriv(input.size(), 0.0f);
    // Use pre-activation from the previous FCL layer for ReLU derivative
for (int i = 0; i < input.size(); i++) {
    float z = input[i];  // <- this 'input' should now be pre_activation
    delta_inner[i] *= (z > 0.0f) ? 1.0f : 0.0f;
}

    // now pass delta_inner to the previous layer just the same way we started with the difference as delta.
    return 0;

}
