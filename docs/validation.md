# Validation and limitations

[Overview](../README.md) · [Build and run](build.md) · [Controller logic](architecture.md)

The reference measurement uses the supplied trained header and the archived labels. Images are decoded as RGB, resized to 64 × 64 using Pillow bilinear interpolation and evaluated in sorted path order. The reference model scored **15/17 (88.24%)** on the test split. That metric measures the top image label only. There are no ground-truth dosing volumes in this dataset.

## Test set confusion matrix

Rows are the dataset labels. Columns are the predictions before applying the controller’s score threshold.

| Actual ↓ / Predicted → | N | P | K | FN | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 2 | 0 | 0 | 0 | 2/2 |
| P | 0 | 4 | 0 | 0 | 4/4 |
| K | 0 | 1 | 5 | 0 | 5/6 |
| FN | 0 | 0 | 1 | 4 | 4/5 |

- **15 of 17** test images reached the 0.75 score threshold. Of those, **14** were classified correctly.
- The K photo `k_1` scored **99.51% for P** and passed the threshold. This is a high-confidence error.
- An FN image scored **47.73% for K**, and a correctly labelled K image scored **66.16%**. Both would trigger image review if earlier reservoir checks pass.

One test image changes accuracy by about **5.88 percentage points**. Only two test images represent N. The 558 training entries include ten byte-identical pairs and multiple augmented versions of source photographs. No exact image matches were found across splits. The number of independent plants is unknown. Future evaluation should group images by plant and capture session and reserve new plants for testing.

## Reproduce the software checks

Use Python 3.12, Pillow and a C++11 compiler such as g++ on your PATH. Run from the repository root. The tests work without an ESP32, PyTorch or a broker.

```sh
python -m pip install "Pillow>=9.1"
python -m unittest discover -s tests -v
python tests/verify.py
```

[Python checks](../tests/test_project.py) compare the notebook and script, verify the ZIP and example image, and exercise the client with mocked HTTP responses. [The host harness](../tests/verify.py) compiles [host.cpp](../tests/host.cpp) against the firmware’s own implementation. It checks controller boundaries and stop priority, then sends every preprocessed frame through the C++ classifier.

| Expected reference result | Correct | Accuracy |
| --- | ---: | ---: |
| Train | 558/558 | 100.00% |
| Validation | 39/40 | 97.50% |
| Test | 15/17 | 88.24% |

To evaluate different weights with the same dataset, use `python tests/verify.py --report-only`. It still runs the controller assertions and validates split sizes. The offline guide retains the original weights. Replacing the Arduino header alone will leave the guide unchanged.

[GitHub Actions](../.github/workflows/check.yml) also compiles the default ESP32 and optional AI Thinker camera builds. A successful compile cannot establish camera colour order, board memory headroom, latency or physical operation.

## Bench checklist

Use the [example JPEG](../data/n_58.jpg) and the six demo inputs. Restore the baseline values between checks. These are expected outcomes for an operator to verify on hardware.

| Change | Expected status | Simulated mL |
| --- | --- | ---: |
| Before any image, with valid reservoir inputs | `IMAGE_REVIEW` | 0 |
| Fresh N image with score ≥ 0.95 | `SIM_BALANCED_STOCK` | 13.40 |
| Set level to 24% | `LOW_WATER` | 0 |
| Set EC to 2 and TDS to 1,000 | `HIGH_EC_STOP` | 0 |
| Set elapsed time to 0 | `MIXING_WAIT` | 0 |
| Change only TDS to 600 | `EC_TDS_MISMATCH` | 0 |
| Wait ten minutes without reclassification | `IMAGE_REVIEW` | 0 |

Every successful JSON response must include `pump_enabled: false`. Check identical inputs on Serial Monitor and in the browser. Record the exact board, core version, free heap, latency and observed results when doing a bench test. No physical dosing, sensor calibration or crop response is demonstrated here.
