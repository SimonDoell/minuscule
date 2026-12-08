#include <time.h>
#include <stdio.h>
#include "minuscule.h"

static float relu(float x) {
    return (x > 0 ? x : 0);
}

static float relu_backward(float x) {
    return (x > 0 ? 1 : 0);
}

static float learn(float x) {
    return sinf(x * 2.0f * 3.1415f);
}

int main(void) {
    srand((unsigned int)time(0));
    
    MLP mlp = mlp_new();
    mlp.learning_rate = exponential_learning_rate(0.01f, 0.001f, 2.0f, 1000000);
    mlp.mini_batch = 32;

    OptimizerConfig config = adamw_new(0.9f, 0.999f, 0.001f);

    mlp_push_layer(&mlp, dense_new(1, 16, INIT_KAIMING, config), true);
    mlp_push_layer(&mlp, activation_new(16, relu, relu_backward), true);
    mlp_push_layer(&mlp, rmsnorm_new(16, config), true);

    for (int i = 0; i < 5; ++i) {
        mlp_push_layer(&mlp, dense_new(16, 16, INIT_KAIMING, config), true);
        mlp_push_layer(&mlp, activation_new(16, relu, relu_backward), true);
        mlp_push_layer(&mlp, rmsnorm_new(16, config), true);
    }

    mlp_push_layer(&mlp, dense_new(16, 1, INIT_KAIMING, config), true);
        
    
    Matrix input  = mat_new(1, 1);
    Matrix output = mat_new(1, 1);
    
    for (uint32_t i = 0; i < 1000000; ++i) {
        input .values[0] = (float)rand() / (float)RAND_MAX;
        output.values[0] = learn(input.values[0]);
        
        mlp_train(&mlp, &input, &output);

        if (i % 100 == 0) {
            float err = 0.0f;

            for (uint32_t j = 0; j < 1000; ++j) {
                input .values[0] = (float)rand() / (float)RAND_MAX;
                output.values[0] = learn(input.values[0]);
                mlp_forward(&mlp, &input);
                err += fabsf(input.values[0] - output.values[0]);
            }

            err /= (float)1000;

            printf("Error: %f\n", (double)err);
        }
    }

    mat_free(&input);
    mat_free(&output);

    mlp_free(&mlp);
    return 0;
}