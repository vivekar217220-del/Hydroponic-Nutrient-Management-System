#pragma once

#include <stdint.h>
#include <math.h>
#include "model_data.h"  // Trained weights, biases and scale factors from Colab.

// HydroPi image classifier. Start at classify() at the end of this file.
// All training is complete before upload. The ESP32 only runs the forward pass.
namespace tinyml {

// Two reusable work buffers hold the input and the output of each convolution.
// Buffer a uses 12,288 bytes and b uses 8,192 bytes, for 20,480 bytes in all.
// The original RGB upload in the sketch uses another 12,288 bytes.
// Shared buffers mean only one inference may run at a time.
static int8_t a[64 * 64 * 3];
static int8_t b[32 * 32 * 8];

// One convolution block. Each learned 3 x 3 filter produces one output channel.
// n is the input side length. ci and co count the input and output channels.
// A stride of two halves the side length at every layer in this model.
// Batch normalization is already folded into the exported weights and biases.
static void conv(
    const int8_t* in,
    int8_t* out,
    int n,
    int ci,
    int co,
    const int8_t* w,
    const int32_t* bias,
    float mul
) {
    const int m = n / 2;

    for (int y = 0; y < m; y++) {
        for (int x = 0; x < m; x++) {
            for (int o = 0; o < co; o++) {
                // Start with the learned offset. The larger INT32 accumulator
                // holds the sum of many products of small INT8 numbers.
                int32_t sum = bias[o];

                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        // Center the filter at input position (2*y, 2*x).
                        int iy = 2 * y + ky - 1;
                        int ix = 2 * x + kx - 1;

                        // Outside the image, zero padding contributes zero.
                        if (iy < 0 || ix < 0 || iy >= n || ix >= n) {
                            continue;
                        }

                        // p points to the pixel's first channel (H, W, C).
                        // q points to its filter weights (out, ky, kx, in).
                        const int8_t* p = in + (iy * n + ix) * ci;
                        const int8_t* q = w + ((o * 3 + ky) * 3 + kx) * ci;

                        for (int c = 0; c < ci; c++) {
                            sum += (int32_t)p[c] * q[c];
                        }
                    }
                }

                // Convert to the next layer's scale. ReLU removes negatives.
                // Round to the nearest integer and cap the result at 127.
                float v = sum * mul;
                out[(y * m + x) * co + o] = (int8_t)(
                    v <= 0 ? 0 : v >= 127 ? 127 : floorf(v + .5f)
                );
            }
        }
    }
}

// Produce four raw scores (logits) in the order N, P, K, FN.
// rgb contains exactly 64 x 64 pixels. Each pixel has three bytes in RGB order.
static void logits(const uint8_t* rgb, float out[4]) {
    // Integer division drops the fraction. Adding 127 before division
    // rounds the 0..255 byte to the nearest 0..127 activation (200 becomes 100).
    for (int i = 0; i < 64 * 64 * 3; i++) {
        a[i] = (int8_t)((rgb[i] * 127 + 127) / 255);
    }

    // Alternate buffers so the next block reads the previous block's output.
    conv(a, b, 64,  3,  8, W0, HYDROPI_BIAS_0, M0);  // 32 x 32 x  8
    conv(b, a, 32,  8, 12, W1, HYDROPI_BIAS_1, M1);  // 16 x 16 x 12
    conv(a, b, 16, 12, 16, W2, HYDROPI_BIAS_2, M2);  //  8 x  8 x 16
    conv(b, a,  8, 16, 24, W3, HYDROPI_BIAS_3, M3);  //  4 x  4 x 24

    // The last 4 x 4 x 24 map is already a flat array of 384 features.
    // Each class has 384 weights and one bias. The final scores can be negative.
    for (int o = 0; o < 4; o++) {
        int32_t s = HYDROPI_BIAS_4[o];

        for (int i = 0; i < 384; i++) {
            s += (int32_t)a[i] * W4[o * 384 + i];
        }

        out[o] = s * M4;
    }
}

// Return the winning index and fill prob with the four softmax scores.
// The winning score measures model confidence. It cannot measure deficiency severity.
static int classify(const uint8_t* rgb, float prob[4]) {
    logits(rgb, prob);

    // Find the largest raw score. The first class wins an exact tie.
    int best = 0;
    for (int i = 1; i < 4; i++) {
        if (prob[i] > prob[best]) {
            best = i;
        }
    }

    // Subtracting the same maximum from all logits keeps expf in range.
    // The common factor cancels when dividing by the total.
    const float mx = prob[best];
    float sum = 0;

    for (int i = 0; i < 4; i++) {
        prob[i] = expf(prob[i] - mx);
        sum += prob[i];
    }

    for (int i = 0; i < 4; i++) {
        prob[i] /= sum;
    }

    return best;
}

}  // namespace tinyml
