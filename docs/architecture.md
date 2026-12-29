# System architecture

[Overview](../README.md) · [Build and API](build.md) · [Validation](validation.md)

HydroPi separates training, inference and control. Colab learns weights from labelled images. The ESP32 uses those weights to classify one image at a time. A separate, readable set of rules decides what to return for a particular reservoir state.

![Training and runtime data paths](images/architecture.svg)

## From a trained model to a board

The [notebook](../training/README.md) uses 558 images for learning and 40 for checkpoint selection. Training runs for 35 epochs with weighted cross-entropy and AdamW. It folds the learned batch normalization into the four filters' weight tensors and biases. Calibration uses training activations only. The exporter changes the tensor layout and writes [model_data.h](../firmware/HydroPi_TinyML/model_data.h).

The Arduino toolchain compiles the exported arrays with the [forward pass](../firmware/HydroPi_TinyML/tinyml.h). A new model requires a new firmware build. The ESP32 never retrains from uploaded images.

| Operation | Output, height × width × channels | INT8 weights |
| --- | --- | ---: |
| RGB input | 64 × 64 × 3 | — |
| Convolution 1 + ReLU | 32 × 32 × 8 | 216 |
| Convolution 2 + ReLU | 16 × 16 × 12 | 864 |
| Convolution 3 + ReLU | 8 × 8 × 16 | 1,728 |
| Convolution 4 + ReLU | 4 × 4 × 24 | 3,456 |
| Flatten, then dense | 384 → 4 logits | 1,536 |
| **Total** | **N, P, K, FN** | **7,800** |

Each convolution uses a 3 × 3 kernel, stride 2 and one pixel of zero padding. Input bytes map to 0…127 using integer division of `(pixel × 127 + 127) / 255`. Each signed INT8 weight multiplies an activation. An INT32 accumulator starts at the bias, then the multiplier converts its sum to the next layer’s scale. ReLU, rounding and saturation keep the hidden outputs in 0…127. The final layer preserves negative logits. Subtracting the largest logit before softmax limits exponential overflow.

| Memory | Bytes | Reason |
| --- | ---: | --- |
| Input frame | 12,288 | 64 × 64 × 3 unsigned bytes |
| Work arrays `a` and `b` | 20,480 | 12,288 + 8,192 signed bytes, reused on alternate layers |
| **Static image and work buffers** | **32,768** | **32 KiB of RAM** |
| Raw model values | 8,076 | 7,800 weights + 64 four-byte biases + 5 four-byte multipliers |

These figures exclude executable code, alignment, HTML, Wi-Fi, HTTP, stack and heap. Optional camera capture needs additional frame and decode storage. The shared buffers support one inference at a time.

## Two HTTP transactions

```mermaid
sequenceDiagram
    participant UI as Browser
    participant Web as ESP32 server
    participant CNN as TinyML
    participant Rules as Controller
    UI->>Web: GET /
    Web-->>UI: Dashboard
    UI->>UI: Resize and remove alpha
    UI->>Web: POST /image with RGB bytes
    alt Exactly 12288 bytes
        Web->>CNN: Classify one frame
        CNN-->>Web: Four scores and top label
        Web->>Web: Save prediction and time
        Web-->>UI: Label, scores and acceptance
    else Incorrect length
        Web-->>UI: HTTP 400
    end
    UI->>Web: POST /run with six readings
    Web->>Rules: Readings and fresh prediction or UNKNOWN
    Rules-->>Web: First hold reason or simulated demand
    Web-->>UI: JSON with pump disabled
```

The [dashboard](../firmware/HydroPi_TinyML/dashboard.h) resizes the whole image to a square. It discards the alpha byte from every canvas pixel and uploads RGB in row-major order. No original photo is stored in a filesystem. The last frame remains in RAM. The server shares one prediction across clients, so a second user can replace it.

The [sketch](../firmware/HydroPi_TinyML/HydroPi_TinyML.ino) accepts a prediction for less than 600,000 ms. Each new upload invalidates the previous label. A failed camera request also clears it. The time since the last dose is a separate manual field. Running the controller starts no timer and changes no reservoir state.

## Controller decisions in execution order

The HTTP handler first rejects missing or non-finite numeric fields with HTTP 400. For parsed values, [decide()](../firmware/HydroPi_TinyML/fuzzy.h) returns the first matching status. Every row in this table returns **0% and 0 mL**.

| Order | Condition | Status |
| ---: | --- | --- |
| 1 | Non-finite value or outside EC 0–10, pH 0–14, temperature 0–60 °C, TDS 0–10,000 ppm, level 0–100%, minutes ≥ 0 or score 0–1 | `INVALID_INPUT` |
| 2 | Water level below 25% | `LOW_WATER` |
| 3 | EC ≥ 1.8 mS/cm | `HIGH_EC_STOP` |
| 4 | Less than 15 minutes since dose | `MIXING_WAIT` |
| 5 | pH outside 6.0–6.5 | `CHECK_PH` |
| 6 | Water temperature outside 18–26 °C | `CHECK_TEMP` |
| 7 | TDS differs from 500 × EC by more than the larger of 75 ppm and 15% of expected TDS | `EC_TDS_MISMATCH` |
| 8 | Missing, expired or invalid class, or score below 0.75 | `IMAGE_REVIEW` |
| 9 | 1.2 ≤ EC < 1.8 and class FN | `EC_IN_RANGE` |
| 10 | 1.2 ≤ EC < 1.8 and class N, P or K | `CHECK_NUTRIENT_BALANCE` |

## Fuzzy calculation below 1.2 mS/cm

Let `ramp(x, a, b)` increase linearly from zero at `a` to one at `b`, clamping outside that interval. Define `A = ramp(EC, 0.50, 0.85)` and `B = ramp(EC, 0.85, 1.20)`. The image trust factor is `ramp(score, 0.75, 0.95)`. Use that value as **s** for N, P and K, and use **s = 0** for FN.

| EC membership | Weight | Rule output in percent |
| --- | --- | --- |
| Very low | 1 − A | 70 + 30s |
| Low | min(A, 1 − B) | 30 + 15s |
| Normal | B | 0 |

The controller divides the sum of weighted outputs by the sum of the three memberships. The weights add to one. An accepted FN image can still produce a baseline demand when EC is low.

For EC 0.71, expected TDS is 355 ppm. The entered 325 ppm differs by 30 ppm, within tolerance. At a high N score, **s = 1**, so the demand is **0.4 × 100 + 0.6 × 45 = 67%**. At the same EC with FN, demand falls to **0.4 × 70 + 0.6 × 30 = 46%**.

The calculation uses a hypothetical 10 L tank, target EC 1.5 and response 0.10 mS/cm per mL/L. It chooses the smaller of `20 × demand / 100` and `max(0, (1.5 − EC) × 10 / 0.10)` mL. For eligible EC below 1.2 the second limit always exceeds 30 mL. The 20 mL scale therefore controls the result. Water level gates the calculation but never rescales the assumed tank size.

The final status is `SIM_BALANCED_STOCK`. These constants illustrate a control algorithm. No chemical formulation, element-specific amount or physical actuator has been validated.
