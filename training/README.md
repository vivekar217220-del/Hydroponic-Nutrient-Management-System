# Train the lettuce classifier and export it to ESP32

The [sketch](../firmware/HydroPi_TinyML/HydroPi_TinyML.ino) already includes a trained model. Retrain when you want to experiment with new images or compare checkpoints. Training changes the image classifier. The simulated dosing rules live separately in [fuzzy.h](../firmware/HydroPi_TinyML/fuzzy.h).

## Run the notebook

1. Download [HydroPi_Colab_Training.ipynb](HydroPi_Colab_Training.ipynb) and [lettuce-v1.zip](../data/lettuce-v1.zip). The ZIP is the original `Lettuce nutrient dataset.v1i.folder.zip` with a shorter filename.
2. Upload the notebook to [Google Colab](https://colab.research.google.com/). Start a fresh Python runtime and select **Runtime → Run all**. Either CPU or CUDA works.
3. At the prompt, select only `lettuce-v1.zip`. Keep it compressed. Cell 2 should print `Split sizes 558 40 17` and `Training tensor (558, 3, 64, 64)`. If it finds no images, check for an extra parent folder above `train`, `valid` and `test`.
4. Review the validation scores in cell 4 and the float and INT8 results in cell 7. Cell 10 downloads `model_data.h`. Before ending the session, save the other files you need from `/content/hydropi_export/`.

[train_colab.py](train_colab.py) contains the same ten code sections. It uses `google.colab.files` for upload and download, so running it directly in a desktop Python environment requires replacing that file handling.

## Data and class order

The folder name supplies the training label. Keep this order in the notebook, the ESP32 class names and the controller.

| Index | Folder | Display | Project interpretation | Train | Validation | Test |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 0 | `-N` | N | Nitrogen deficiency | 134 | 7 | 2 |
| 1 | `-P` | P | Phosphorus deficiency | 198 | 17 | 4 |
| 2 | `-K` | K | Potassium deficiency | 148 | 12 | 6 |
| 3 | `FN` | FN | Full nutrition | 78 | 4 | 5 |
| | | | **Total** | **558** | **40** | **17** |

The 615 JPEG files include ten identical pairs within training. The original split is preserved. No exact matches were found between splits in file bytes or resized RGB pixels. Rotated views can still resemble one another. For a new dataset, split by plant or capture session before augmentation.

With only 17 test images, one additional mistake changes accuracy by **5.88 percentage points**. Compare per-class results in `metrics.json` and keep the test set out of checkpoint selection. A high image score cannot establish the chemical composition of the solution.

## How the model reaches the board

| Cells | Operation |
| --- | --- |
| 1–2 | Read sorted paths, convert to RGB, resize to 64 × 64 with bilinear interpolation, scale channels to 0–1 and arrange each tensor as channels × height × width. |
| 3–4 | Apply four 3 × 3 convolutions with stride 2, padding 1, batch normalization and ReLU. Channel counts rise from 3 to 8, 12, 16 and 24. The final 24 × 4 × 4 tensor feeds a 384-to-4 linear layer. |
| 5–6 | Fold batch normalization into each convolution, calibrate on the training split and quantize weights to INT8 and biases to INT32. |
| 7–10 | Compare floating-point and emulated INT8 predictions. Reorder weights for the firmware’s channel-last layout, export the header and save test vectors. |

Training uses 35 epochs, batches of 32, class-weighted cross-entropy and AdamW with learning rate 0.002 and weight decay 0.003. Each batch has a 50% chance of horizontal flipping and a brightness multiplier from 0.9 to 1.1. The selected epoch maximizes `validation_accuracy − 0.01 × validation_loss`, with accuracy expressed as a fraction. Seed 21 helps repeat runs, but devices and software versions can change the result.

## Check a new export

Keep `model_float.pt` and `metrics.json` with the same run’s header. Back up [model_data.h](../firmware/HydroPi_TinyML/model_data.h), replace it with the download, then recompile and upload the sketch. The names `HYDROPI_BIAS_0` through `HYDROPI_BIAS_4` avoid Arduino’s `B0` and `B1` identifiers.

For a direct comparison, pass one 12,288-byte block from `reference_rgb.bin` to [tinyml::logits](../firmware/HydroPi_TinyML/tinyml.h). Compare its four raw outputs with the corresponding row of `reference_logits.txt` before softmax. Both files follow sorted test paths. Using the same bytes removes browser resizing differences. The offline guide retains its own copy of the original model.

## Dataset credit

[Lettuce nutrient dataset v1](https://universe.roboflow.com/ah-chong-lettuce-dataset/lettuce-nutrient-dataset), provided by a Roboflow user, 2 August 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive contents are unchanged. Its two README files describe the source, 640 × 640 resize and rotation augmentation.
