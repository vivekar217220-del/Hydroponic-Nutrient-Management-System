# HydroPi | 01 | Model training and export for Google Colab
# Read this as a Python file in Notepad or use the matching .ipynb notebook.
# Each numbered section below is one Colab code cell. Run them in order.
# The only uploaded input is the original labelled lettuce ZIP.
# The resulting model_data.h works with the HYDROPI_BIAS_* firmware headers.
# This script trains the photo classifier. The fuzzy rules remain in fuzzy.h.

# %% 01 | Upload the dataset and import the training tools
# Google Colab provides the upload and download dialog used here.
from google.colab import files

import copy
import io
import json
import random
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.nn import functional as F

# Choose Lettuce nutrient dataset.v1i.folder.zip.
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("Upload the one dataset ZIP, with train, valid and test folders.")

dataset = Path(next(iter(uploaded)))
if not zipfile.is_zipfile(dataset):
    raise ValueError("The uploaded file must be a ZIP archive.")

# Use a separate folder for generated model files.
out = Path("/content/hydropi_export")
out.mkdir(parents=True, exist_ok=True)

# Reproduce the training settings in the supplied notebook.
# Repeating a seed does not guarantee identical GPU and CPU results.
random.seed(21)
np.random.seed(21)
torch.manual_seed(21)
torch.set_num_threads(3)

# The index in this list must match names[] in the ESP32 firmware.
labels = ["-N", "-P", "-K", "FN"]
epochs = 35
batch_size = 32
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device", dev)


# %% 02 | Decode the photographs and make labelled tensors
def load_split(archive, split):
    images = []
    targets = []

    # Sorting makes the order reproducible for reference tests.
    for name in sorted(archive.namelist()):
        parts = name.split("/")

        # Accept paths such as train/-K/example.jpg.
        if len(parts) != 3:
            continue
        if parts[0] != split:
            continue
        if parts[1] not in labels:
            continue
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        # Decode each image in memory. Do not extract the ZIP to disk.
        raw = archive.read(name)
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB")
            resized = rgb.resize((64, 64), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized)
            images.append(pixels)

        # Example: the folder -K has index 2.
        target = labels.index(parts[1])
        targets.append(target)

    if not images:
        raise ValueError(f"No usable images under {split}/<class>/ in the ZIP.")

    # Stack in batch, height, width, channel order.
    x = torch.tensor(np.stack(images))

    # PyTorch Conv2d expects batch, channel, height, width.
    x = x.permute(0, 3, 1, 2)

    # Map each channel from 0..255 into 0..1.
    x = x.float() / 255

    # Cross-entropy expects integer target indices.
    y = torch.tensor(targets, dtype=torch.long)
    return x, y


with zipfile.ZipFile(dataset) as archive:
    tr, ty = load_split(archive, "train")
    va, vy = load_split(archive, "valid")
    te, ey = load_split(archive, "test")

print("Split sizes", len(tr), len(va), len(te))
print("Training tensor", tuple(tr.shape))
print("Class order", labels)

counts = torch.bincount(ty, minlength=len(labels))
print("Training counts", counts.tolist())
if (counts == 0).any():
    raise ValueError("Every training class needs at least one example.")


# %% 03 | Build the compact four-block convolutional network
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        # The first block has 3 input channels for R, G, B.
        # The last block has 24 output channels.
        inputs = [3, 8, 12, 16]
        outputs = [8, 12, 16, 24]
        self.blocks = nn.ModuleList()

        for ci, co in zip(inputs, outputs):
            # Each 3 x 3 filter moves by two positions.
            # Padding one pixel halves the spatial dimension at each block.
            conv = nn.Conv2d(
                ci,
                co,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            )

            # Normalize the channels, then set negative values to zero.
            bn = nn.BatchNorm2d(co)
            relu = nn.ReLU()
            block = nn.Sequential(conv, bn, relu)
            self.blocks.append(block)

        # The last output is 4 x 4 x 24 = 384 features per image.
        self.fc = nn.Linear(384, 4)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)

        # Preserve the batch dimension and flatten all other dimensions.
        x = x.flatten(1)

        # Return raw scores. CrossEntropyLoss accepts these logits directly.
        return self.fc(x)


net = Net().to(dev)
print(net)


# %% 04 | Train with class weighting and select the best checkpoint
# AdamW adjusts weights using gradients and decoupled weight decay.
optimizer = torch.optim.AdamW(
    net.parameters(),
    lr=0.002,
    weight_decay=0.003,
)

# Give less frequent training classes more influence.
weights = (len(ty) / counts.float()).sqrt()
weights = weights / weights.mean()
loss_fn = nn.CrossEntropyLoss(weight=weights.to(dev))

best = float("-inf")
best_epoch = 0
best_state = None

for ep in range(epochs):
    # Training mode allows batch normalization to update running statistics.
    net.train()

    # 558 training images give 17 full batches and one batch of 14.
    order = torch.randperm(len(tr))
    for idx in order.split(batch_size):
        x = tr[idx].to(dev)
        y = ty[idx].to(dev)

        # Randomly mirror the batch horizontally.
        if random.random() < 0.5:
            x = x.flip(-1)

        # Apply a shared brightness factor to this batch.
        brightness = random.uniform(0.9, 1.1)
        x = (x * brightness).clamp(0, 1)

        # One optimization step.
        optimizer.zero_grad()
        logits = net(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

    # Measure validation performance without changing weights.
    net.eval()
    with torch.no_grad():
        val_logits = net(va.to(dev))
        predicted = val_logits.argmax(1).cpu()
        accuracy = (predicted == vy).float().mean().item()
        val_loss = F.cross_entropy(val_logits, vy.to(dev)).item()

    # Higher is better. Accuracy is a fraction, not a percentage.
    key = accuracy - 0.01 * val_loss
    if key > best:
        best = key
        best_epoch = ep + 1
        best_state = copy.deepcopy(net.state_dict())

    print(f"Epoch {ep + 1:02d}   validation {accuracy:.2%}   loss {val_loss:.4f}")

if best_state is None:
    raise RuntimeError("No valid checkpoint found. Inspect validation results.")

# Restore the chosen epoch, even if it was earlier than the final epoch.
net.load_state_dict(best_state)
net = net.cpu().eval()
torch.save(net.state_dict(), out / "model_float.pt")
print("Selected epoch", best_epoch)


# %% 05 | Fold batch normalization and calibrate activation ranges
# A real value is approximately equal to an integer times its scale.
# Training inputs are between 0 and 1, so one input step is 1/127.
scales = [1.0 / 127]
folded = []
x = tr

with torch.no_grad():
    for conv, bn, relu in net.blocks:
        # Combine the fixed normalization constants with each trained filter.
        # The convolution has no original bias.
        factor = bn.weight / (bn.running_var + bn.eps).sqrt()
        w = conv.weight * factor[:, None, None, None]
        b = bn.bias - bn.running_mean * factor
        folded.append((w, b))

        # Only training examples are used to set the activation scale.
        x = F.conv2d(x, w, b, stride=2, padding=1)
        x = x.relu()
        activation_scale = max(float(x.max()) / 127, 1e-8)
        scales.append(activation_scale)

    # The final dense layer has no batch normalization.
    folded.append((net.fc.weight, net.fc.bias))

print("Activation scales", scales)


# %% 06 | Quantize weights and biases for ESP32 inference
params = []

with torch.no_grad():
    for i, (w, b) in enumerate(folded):
        # The largest absolute weight sets the scale for this layer.
        sw = max(float(w.abs().max()) / 127, 1e-8)

        # Convert float weights to signed 8-bit integers.
        qw = torch.round(w / sw)
        qw = qw.clamp(-127, 127)
        qw = qw.to(torch.int8)

        # A product of input and weight uses scale Sx times Sw.
        # The bias must use the same units as the sum of products.
        bias_scale = scales[i] * sw
        qb = torch.round(b / bias_scale)
        qb = qb.to(torch.int32)

        # Convolution outputs feed another quantized layer.
        # The final layer instead produces floating-point logits.
        if i < 4:
            multiplier = bias_scale / scales[i + 1]
        else:
            multiplier = bias_scale

        params.append((qw, qb, multiplier))

print("Exported weight count", sum(w.numel() for w, b, m in params))


# %% 07 | Emulate the quantized network and check all three splits
@torch.no_grad()
def predict_quantized(x):
    # Simulate integer-valued activations in PyTorch.
    # The ESP32 uses INT32 sums. This notebook uses float operations
    # on integer-valued tensors to emulate the arithmetic.
    x = torch.round(x * 127).clamp(0, 127)

    for i, (w, b, multiplier) in enumerate(params):
        if i < 4:
            x = F.conv2d(x, w.float(), b.float(), stride=2, padding=1)
            x = torch.floor(x * multiplier + 0.5)
            x = x.clamp(0, 127)
        else:
            x = F.linear(x.flatten(1), w.float(), b.float())
            x = x * multiplier

    return x


results = {
    "best_epoch": best_epoch,
    "labels": labels,
    "splits": {},
}

splits = [
    ("train", tr, ty),
    ("valid", va, vy),
    ("test", te, ey),
]

with torch.no_grad():
    for name, x, y in splits:
        fp = net(x).argmax(1)
        q = predict_quantized(x).argmax(1)
        float_accuracy = float((fp == y).float().mean())
        int8_accuracy = float((q == y).float().mean())

        matrix = confusion_matrix(y.numpy(), q.numpy(), labels=range(4))
        report = classification_report(
            y.numpy(),
            q.numpy(),
            labels=range(4),
            target_names=labels,
            zero_division=0,
            output_dict=True,
        )

        results["splits"][name] = {
            "float_accuracy": float_accuracy,
            "int8_accuracy": int8_accuracy,
            "int8_confusion_matrix": matrix.tolist(),
            "int8_report": report,
        }

        print(f"{name}   float {float_accuracy:.2%}   INT8 {int8_accuracy:.2%}")

matrix_test = results["splits"]["test"]["int8_confusion_matrix"]
display_matrix = ConfusionMatrixDisplay(np.array(matrix_test), display_labels=labels)
display_matrix.plot()
plt.show()


# %% 08 | Write the Arduino-compatible model_data.h file
def make_array(name, tensor, c_type):
    # Lay out each tensor as a flat array of numbers in C++.
    values = tensor.contiguous().view(-1).tolist()
    rows = []

    for start in range(0, len(values), 24):
        row = values[start:start + 24]
        rows.append(", ".join(map(str, row)))

    declaration = f"static const {c_type} {name}[] = {{\n"
    body = ",\n".join(rows)
    return declaration + body + "\n};\n"


header = "#pragma once\n"
header += "#include <stdint.h>\n"
header += "// Generated model. Class order N, P, K, FN.\n\n"

for i, (w, b, multiplier) in enumerate(params):
    if i < 4:
        # PyTorch uses OIHW. tinyml.h reads OHWI.
        reordered = w.permute(0, 2, 3, 1)
    else:
        # Change the 384 dense inputs from CHW to HWC feature order.
        reordered = w.reshape(4, 24, 4, 4)
        reordered = reordered.permute(0, 2, 3, 1)

    header += make_array(f"W{i}", reordered, "int8_t")

    # B0 and B1 conflict with Arduino identifiers.
    # Use the same five unambiguous names as the attached tinyml.h.
    header += make_array(f"HYDROPI_BIAS_{i}", b, "int32_t")
    header += f"static constexpr float M{i} = {multiplier:.10e}f;\n\n"

header_path = out / "model_data.h"
header_path.write_text(header, encoding="utf-8")
print("Arduino header", header_path)


# %% 09 | Save the reference inputs, scores and evaluation report
# Reference bytes are test photographs in NHWC order, 12,288 bytes each.
ref_rgb = torch.round(te * 255).to(torch.uint8)
ref_rgb = ref_rgb.permute(0, 2, 3, 1).contiguous()
ref_rgb.numpy().tofile(out / "reference_rgb.bin")

# Four raw logits per test photograph, using the same order as above.
ref_logits = predict_quantized(te).numpy()
np.savetxt(out / "reference_logits.txt", ref_logits, fmt="%.7f")

metrics = json.dumps(results, indent=2)
(out / "metrics.json").write_text(metrics, encoding="utf-8")
print(json.dumps(results["splits"]["test"]["int8_report"], indent=2))


# %% 10 | Download the header and optionally keep the training records
# Only model_data.h has to be copied into the Arduino sketch folder.
# Keep a backup of the current header if comparing different model runs.
files.download(str(header_path))

# Uncomment individual lines below to download extra files.
# files.download(str(out / "metrics.json"))
# files.download(str(out / "model_float.pt"))
# files.download(str(out / "reference_rgb.bin"))
# files.download(str(out / "reference_logits.txt"))

