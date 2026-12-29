# Build and run HydroPi

[Overview](../README.md) · [System architecture](architecture.md) · [Training](../training/README.md) · [Validation](validation.md)

## Choose a route

| Goal | Requirements | Entry point |
| --- | --- | --- |
| Study the model and simulate readings offline | Modern browser | Download [the 17-chapter guide](HydroPi_Inside_ESP32.html) and open it locally |
| Classify photos on a board | ESP32, USB data cable, Arduino IDE, browser | [Default sketch](../firmware/HydroPi_TinyML/HydroPi_TinyML.ino) |
| Capture on board | AI Thinker ESP32-CAM with working PSRAM and a suitable programmer | [Camera option](#camera-option) |
| Train new weights | Colab and the labelled ZIP | [Training guide](../training/README.md) |

The default firmware uses HTTP over its own Wi-Fi network. It needs no sensor wiring, actuator, separate web server, broker or cloud account. Keep the hardware demonstration limited to the board and USB connection.

## Arduino IDE

1. Download and extract the repository. Under `firmware/HydroPi_TinyML/`, keep `HydroPi_TinyML.ino`, `dashboard.h`, `tinyml.h`, `fuzzy.h` and `model_data.h` together.
2. Follow the [Espressif installation instructions](https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html). If needed, add [the stable package index](https://espressif.github.io/arduino-esp32/package_esp32_index.json) to **Additional Boards Manager URLs** in Preferences. Install **esp32 by Espressif Systems** version **3.3.11** from Boards Manager.
3. Open the sketch. Leave `USE_AI_THINKER_CAMERA` at `0`. Select the matching board and port. The reference target for a generic classic ESP32 is **ESP32 Dev Module**.
4. Select **Verify**, then **Upload**. Open Serial Monitor at **115200 baud**. Press **EN / Reset** to see startup output. The sketch prints the password for this boot, its IP address and free heap.
5. Join **HydroPi-TinyML** on a phone or computer. Stay connected if the device reports no internet. Open the printed address over HTTP, usually [http://192.168.4.1/](http://192.168.4.1/).
6. Select [the example JPEG](../data/n_58.jpg) and click **Classify image**. Then enter EC **0.71**, pH **6.1**, water temperature **22**, TDS **325**, level **80** and minutes **36**. The dashboard starts at EC 0.65 and 30 minutes, so check those two fields.
7. Click **Run fuzzy controller**. For N with score ≥ 0.95 expect `SIM_BALANCED_STOCK`, 67% demand, 13.4 simulated mL and `pump_enabled: false`. The same JSON is printed to Serial.

After a reset, use the new password. Forget the saved network if your phone keeps trying the old one. This repository replaces the fixed demo password with a value generated at boot with [esp_random()](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/random.html). Do not share a live Serial Monitor capture containing the password. The web app has no individual logins. Run one client at a time on the isolated access point.

### Arduino CLI

From the repository root, run these commands with [Arduino CLI](https://arduino.github.io/arduino-cli/) installed.

```sh
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@3.3.11 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/HydroPi_TinyML
arduino-cli board list
```

Replace `COM5` with your board's port. Close other serial monitors first.

```sh
arduino-cli upload -p COM5 --fqbn esp32:esp32:esp32 firmware/HydroPi_TinyML
arduino-cli monitor -p COM5 --config baudrate=115200
```

### Camera option

Only select the AI Thinker profile for hardware matching the pin assignments in `initCamera()`. In the IDE, set `USE_AI_THINKER_CAMERA` to `1` and select **AI Thinker ESP32-CAM**. The CLI equivalent uses a build flag, leaving the original source unchanged.

```sh
arduino-cli compile --fqbn esp32:esp32:esp32cam --build-property "compiler.cpp.extra_flags=-DUSE_AI_THINKER_CAMERA=1" firmware/HydroPi_TinyML
```

The camera branch decodes a QQVGA JPEG into PSRAM and samples it into the input buffer. Compare colour channels and predictions against the browser path on physical hardware before relying on it. A capture failure clears the previous prediction. Upload an image again to continue.

## HTTP interface

| Method and path | Request | Response |
| --- | --- | --- |
| `GET /` | No body | HTML with embedded CSS and JavaScript |
| `POST /image` | Multipart binary file field `image` with exactly 12,288 RGB bytes | Label, acceptance, four scores, pump flag. Wrong length returns 400. |
| `POST /capture` | Empty body | Same result as image upload, or 503 if unavailable |
| `POST /run` | URL-encoded `ec`, `ph`, `temp`, `tds`, `level`, `minutes` | JSON decision or 400 for malformed input |

The browser handles JPEG decoding. The board’s upload endpoint expects raw **64 × 64 × 3 RGB**, with no JPEG header or alpha. Scores are rounded for display. The firmware compares unrounded values with the confidence thresholds. A result expires after ten minutes. See [the complete hold table](architecture.md#controller-decisions-in-execution-order).

### Python demo and optional MQTT

Install Pillow while your computer is online. Then connect to the ESP32 access point and run the client from the repository root. The first command below installs the dependency.

```sh
python -m pip install "Pillow>=9.1"
python tools/run_demo.py
python tools/run_demo.py --ec 2 --tds 1000
python tools/run_demo.py --minutes 0
```

The defaults send the example JPEG using Pillow bilinear resizing and the six demo readings. Expected statuses are `SIM_BALANCED_STOCK`, `HIGH_EC_STOP` and `MIXING_WAIT`. Override the board IP with `--host 192.168.4.1`, or pass your own photo with `--image path/to/photo.jpg`. Use `--help` for the other inputs.

For optional MQTT, install [Mosquitto](https://mosquitto.org/download/) and `python -m pip install "paho-mqtt>=2,<3"` before switching Wi-Fi. Start a broker listening on localhost port 1883. If a broker is already running, use that instance. Open a second terminal for the subscriber, then run the client with `--mqtt` in a third.

```sh
mosquitto_sub -h 127.0.0.1 -t "hydropi/esp32_01/#" -v
```

```sh
python tools/run_demo.py --mqtt
```

The [Python client](../tools/run_demo.py) posts to the ESP32 over HTTP and forwards the two JSON responses to the local broker on `hydropi/esp32_01/image` and `hydropi/esp32_01/telemetry`. Messages use QoS 0 with no retention. Photo bytes stay out of MQTT. Only requests made by this client are forwarded. Chapter 16 of the offline guide describes a separate design in which the ESP32 publishes directly. The included five-file firmware has no MQTT dependency.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Board never appears | Use a USB data cable, select the correct port and check the board’s USB-to-serial driver. |
| Missing `model_data.h` or `B0` conflict | Use all five files from this version. A new export must have `HYDROPI_BIAS_0` through `HYDROPI_BIAS_4`. |
| Page unavailable | Rejoin the board’s Wi-Fi, check the serial IP, use HTTP and pause automatic switching to another network. |
| Image upload returns 400 | Use **Classify image** or the Python client. A JPEG sent directly is the wrong payload. |
| `IMAGE_REVIEW` | Reclassify after ten minutes or use a clearer image. Check the top score against 0.75. |
| High EC persists when testing recent dosing | Restore EC to 0.71 and TDS to 325 first. The high-EC rule runs before the mixing timer. |
| Python and browser scores differ slightly | Pillow and browser Canvas can resize differently. Compare identical RGB bytes to isolate inference differences. |
