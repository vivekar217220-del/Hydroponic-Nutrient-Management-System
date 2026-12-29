"""Verify the sketch headers with a host compiler and the supplied lettuce ZIP."""

import argparse
import io
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("-N", "-P", "-K", "FN")
SPLITS = {"train": (558, 558), "valid": (39, 40), "test": (15, 17)}
TEST_MATRIX = [[2, 0, 0, 0], [0, 4, 0, 0], [0, 1, 5, 0], [0, 0, 1, 4]]


def build(directory):
    exe = directory / ("host.exe" if os.name == "nt" else "host")
    subprocess.run([
        os.environ.get("CXX", "g++"), "-std=c++11", "-O2", "-Wall", "-Wextra",
        "-I", ROOT / "firmware/HydroPi_TinyML", ROOT / "tests/host.cpp", "-o", exe,
    ], check=True)
    return exe


def write_frames(path):
    """Match the Colab preprocessing, without extracting any archive members."""
    records = []
    with zipfile.ZipFile(ROOT / "data/lettuce-v1.zip") as archive, path.open("wb") as out:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if len(parts) != 3 or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            split, folder, _ = parts
            if split not in SPLITS or folder not in CLASSES:
                raise ValueError(f"Unexpected image path: {name}")
            with Image.open(io.BytesIO(archive.read(name))) as image:
                rgb = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                out.write(rgb.tobytes())
            records.append((split, CLASSES.index(folder)))
    return records


def report(records, predictions, compare):
    if len(predictions) != len(records):
        raise ValueError("Expected exactly one prediction per image")
    matrices = {key: [[0] * 4 for _ in CLASSES] for key in SPLITS}
    accepted = accepted_correct = 0
    for (split, actual), line in zip(records, predictions):
        label, score = line.split()
        pred = int(label)
        matrices[split][actual][pred] += 1
        if split == "test" and float(score) >= 0.75:
            accepted += 1
            accepted_correct += int(pred == actual)

    errors = []
    for split, matrix in matrices.items():
        correct = sum(row[i] for i, row in enumerate(matrix))
        total = sum(map(sum, matrix))
        if total != SPLITS[split][1]:
            raise ValueError(f"Unexpected {split} split size: {total}")
        print(f"{split:5}  {correct}/{total}  {correct/total:.2%}")
        if correct != SPLITS[split][0]:
            errors.append(f"{split} accuracy")
    print("Test matrix (rows = actual, columns = predicted)")
    print("        N   P   K  FN")
    for label, row in zip(CLASSES, matrices["test"]):
        print(f"{label.lstrip('-'):>4} " + "".join(f"{n:4}" for n in row))
    print(f"Test scores >= 0.75: {accepted} accepted, {accepted_correct} correct")
    if matrices["test"] != TEST_MATRIX:
        errors.append("test confusion matrix")
    if (accepted, accepted_correct) != (15, 14):
        errors.append("test confidence cutoff")
    if compare and errors:
        raise SystemExit("Differs from the supplied model: " + ", ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="allow a newly trained model to differ from the baseline")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        exe = build(directory)
        frames = directory / "lettuce.rgb"
        records = write_frames(frames)
        output = subprocess.check_output([exe, frames], text=True)
        report(records, output.splitlines(), compare=not args.report_only)


if __name__ == "__main__":
    main()
