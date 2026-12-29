"""Send one leaf and six simulated inputs to HydroPi over the board's local Wi-Fi."""

import argparse
import http.client
import json
from pathlib import Path
import secrets
import urllib.parse

from PIL import Image

DEFAULT_LEAF = Path(__file__).resolve().parents[1] / "data/n_58.jpg"
DEFAULTS = {"ec": 0.71, "ph": 6.1, "temp": 22, "tds": 325, "level": 80, "minutes": 36}


def image_body(path):
    """Produce the multipart form used by the dashboard, with Colab's resize."""
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR).tobytes()
    boundary = secrets.token_hex(20)
    prefix = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="rgb.bin"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    return prefix + rgb + f"\r\n--{boundary}--\r\n".encode(), (
        f"multipart/form-data; boundary={boundary}"
    )


def post(host, route, body, content_type):
    conn = http.client.HTTPConnection(host, timeout=20)
    try:
        conn.request("POST", route, body, {"Content-Type": content_type})
        response = conn.getresponse()
        text = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f"{route} returned HTTP {response.status} — {text}")
        result = json.loads(text)
        if result.get("pump_enabled") is not False:
            raise ValueError("Unexpected response. Expected pump_enabled=false.")
        return result
    finally:
        conn.close()


def run(host, path, readings):
    prediction = post(host, "/image", *image_body(path))
    result = post(host, "/run", urllib.parse.urlencode(readings).encode(),
                  "application/x-www-form-urlencoded")
    if result.get("mode") != "SIMULATION_ONLY":
        raise ValueError("Unexpected controller mode")
    if prediction["label"] != result["label"]:
        raise ValueError("Prediction changed between requests. Retry with a single client.")
    return prediction, result


def relay(prediction, result):
    """Opt-in telemetry to a broker on this computer only. No photo is published."""
    import paho.mqtt.publish as publish

    publish.multiple([
        ("hydropi/esp32_01/image", json.dumps(prediction), 0, False),
        ("hydropi/esp32_01/telemetry", json.dumps(result), 0, False),
    ], hostname="127.0.0.1", port=1883)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.4.1", help="ESP32 address without http://")
    parser.add_argument("--image", type=Path, default=DEFAULT_LEAF)
    for key, default in DEFAULTS.items():
        parser.add_argument("--" + key, type=float, default=default)
    parser.add_argument("--mqtt", action="store_true",
                        help="also forward JSON to a local MQTT broker on port 1883")
    args = parser.parse_args()
    values = {key: getattr(args, key) for key in DEFAULTS}
    try:
        prediction, result = run(args.host, args.image, values)
        print(json.dumps({"image": prediction, "controller": result}, indent=2))
        if args.mqtt:
            relay(prediction, result)
    except (ImportError, OSError, http.client.HTTPException, KeyError,
            ValueError, RuntimeError) as exc:
        parser.exit(1, f"HydroPi demo failed — {exc}\n")


if __name__ == "__main__":
    main()
