#ifndef CONSTS_H
#define CONSTS_H

#include <vector>

using namespace std;

//for the actual image itself
struct Image {
    vector<vector<vector<float>>> rgb;
    vector<vector<vector<float>>> pre_activation; // remove later if needed
    int label[10];
};

// Struct for flattened image data
struct Flat {
    vector<float> flattened;
    vector<float> pre_activation; // remove later if needed
    int label[10];
};

// Convolutional layer configuration
extern int num_kernels_hidden_layer[4];  // e.g., {16, 32, 64}
extern int hidden_layers;                // e.g., 3 layers

// Fully connected layer configuration
extern int num_fcl;
extern int num_neurons[3];               // e.g., {512, 10}

// Pooling config
extern int stride;
extern int window;

// Training config
extern float learning_rate;
extern int batch_size;
extern int epochs;
extern float momentum;
extern float lambda;
extern float CLIP_MIN;
extern float CLIP_MAX;
#endif 
