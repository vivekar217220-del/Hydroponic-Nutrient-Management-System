# Hydroponic Nutrient Management System

**HydroPi** runs a lettuce classifier and a fuzzy controller on an ESP32. A phone sends a leaf photo and six manually entered reservoir readings over local Wi-Fi. The board returns a predicted class, a confidence score and either a simulated volume of balanced nutrient stock or a reason to wait.

[**Download the interactive guide**](https://github.com/vivekar217220-del/Hydroponic-Nutrient-Management-System/raw/refs/heads/main/docs/HydroPi_Inside_ESP32.html) · [Build on ESP32](docs/build.md) · [Architecture and equations](docs/architecture.md) · [Train in Colab](training/README.md) · [Test results](docs/validation.md)

![How the Colab model, the ESP32 classifier and the fuzzy controller produce an example response](docs/images/architecture.svg)

> **Simulation only.** The six readings come from a form. No pump is connected or enabled. The calculated volume depends on assumed reservoir and stock properties. Do not use it to dose a real crop.

## Try it without a board

1. Download [the standalone HTML file](docs/HydroPi_Inside_ESP32.html) using **Download raw file** on GitHub. Open the saved file in a browser. All five sample images and the model are embedded.
2. In **10 · Live image lab**, select **N · n_58**. Inspect a pixel, then follow its image through the four convolution layers.
3. In **14 · Controller simulator**, choose **Use latest lab result**. Enter the six values below. Compare the result with the worked example in chapter 13.
4. Change the time since the last dose to **0**. The same photo now produces `MIXING_WAIT` and **0 mL**.

## One run from photo to result

| EC at 25 °C | pH | Water temperature | TDS, 500 scale | Water level | Last dose |
| --- | --- | --- | --- | --- | --- |
| 0.71 mS/cm | 6.1 | 22 °C | 325 ppm | 80% | 36 min ago |

With an **N** prediction and a score of at least **0.95**, the two active EC rules give 40% weight to “very low” and 60% to “low”. Their outputs are 100% and 45%.

**Demand** = 0.40 × 100 + 0.60 × 45 = **67%**  
**Simulated volume** = 20 mL × 0.67 = **13.40 mL**

| ESP32 dashboard | Response from the controller |
| --- | --- |
| ![Lettuce photo and six manually entered readings](docs/images/inputs.png) | ![JSON showing class N, 67 percent demand, 13.4 simulated mL and pump disabled](docs/images/result.png) |

The screenshots show `n_3`, a training photo. The [example photo](data/n_58.jpg) is from the test split and also reaches full diagnostic trust. A displayed score of 100% is a rounded model output. It says nothing about how severe a deficiency is.

## Run it on an ESP32

The default build needs a standard ESP32 development board, a USB data cable and a phone or laptop. The trained [model header](firmware/HydroPi_TinyML/model_data.h) ships with the sketch.

1. [Download the repository](https://github.com/vivekar217220-del/Hydroponic-Nutrient-Management-System/archive/refs/heads/main.zip) and extract it. In Arduino IDE, open [HydroPi_TinyML.ino](firmware/HydroPi_TinyML/HydroPi_TinyML.ino) with all four headers beside it.
2. Install **esp32 by Espressif Systems** version **3.3.11**. Select the matching board and port, then verify and upload.
3. Open Serial Monitor at **115200 baud** and reset the board. Join **HydroPi-TinyML** using the password printed at startup. It changes after every reset.
4. Open [http://192.168.4.1/](http://192.168.4.1/) or the printed IP. Select [n_58.jpg](data/n_58.jpg), click **Classify image**, enter the values above and click **Run fuzzy controller**.

The board serves its own web page and performs inference locally. The camera, Python client and MQTT broker are optional. See [setup, camera, API and MQTT](docs/build.md) for commands and troubleshooting.

## What the model can tell us

| Split | Correct | Accuracy |
| --- | ---: | ---: |
| Training | 558 / 558 | 100.00% |
| Validation | 39 / 40 | 97.50% |
| Test | 15 / 17 | **88.24%** |

These results describe the supplied INT8 classifier on resized lettuce images. One potassium example was labelled phosphorus with **99.51%** confidence. The controller therefore uses the same balanced-stock calculation for all three deficiency classes. EC measures total conductivity and cannot isolate a missing element. [See both errors, the confusion matrix and reproduction steps](docs/validation.md).

## Explore the implementation

| Start here | What to look for |
| --- | --- |
| [PyTorch notebook](training/HydroPi_Colab_Training.ipynb) · [Python source](training/train_colab.py) | Ten training and export steps, including batch normalization folding and INT8 conversion |
| [Dashboard](firmware/HydroPi_TinyML/dashboard.h) · [sketch](firmware/HydroPi_TinyML/HydroPi_TinyML.ino) | Browser resizing, raw RGB upload, HTTP handlers and the ten-minute prediction window |
| [TinyML](firmware/HydroPi_TinyML/tinyml.h) | Four convolutions, 384 features and softmax in plain C++ |
| [Fuzzy controller](firmware/HydroPi_TinyML/fuzzy.h) | Ordered checks, EC memberships, confidence weighting and simulated volume |
| [Python client](tools/run_demo.py) | Send a test photo and readings over HTTP, then optionally forward JSON to local MQTT |
| [Host tests](tests/verify.py) · [GitHub Actions](https://github.com/vivekar217220-del/Hydroponic-Nutrient-Management-System/actions/workflows/check.yml) | Run the actual C++ headers on all 615 files and compile both board profiles |

## Dataset and attribution

[Lettuce nutrient dataset v1](https://universe.roboflow.com/ah-chong-lettuce-dataset/lettuce-nutrient-dataset), provided by a Roboflow user in the Ah Chong Lettuce Dataset workspace, 2 August 2024. The [original ZIP](data/lettuce-v1.zip) and its images are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive was renamed without changing its contents. The demo JPEG is an unchanged copy, the guide uses resized images and derived feature maps, and the dashboard screenshot includes a thumbnail. The dataset license applies to the dataset.
