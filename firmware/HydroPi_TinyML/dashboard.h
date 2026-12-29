#pragma once

// HydroPi | Browser dashboard
// PAGE is a raw C++ string stored in flash. The ESP32 sends it on GET /.
// HTML builds the form, CSS styles it and JavaScript runs on the phone or laptop.
static const char PAGE[] PROGMEM = R"HTML(<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>HydroPi TinyML</title>
  <style>
    body {
      font: 16px system-ui;
      max-width: 650px;
      margin: 20px auto;
      padding: 0 15px;
      background: #f4f8f4;
      color: #183625;
    }

    section {
      background: white;
      padding: 15px;
      margin: 12px 0;
      border-radius: 10px;
    }

    label {
      display: block;
      margin: 8px 0;
    }

    input {
      max-width: 100%;
      padding: 6px;
    }

    button {
      padding: 10px;
      margin: 5px;
      background: #175e38;
      color: white;
      border: 0;
      border-radius: 6px;
    }

    pre {
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }

    img {
      max-width: 160px;
    }
  </style>
</head>
<body>
  <h1>HydroPi TinyML</h1>
  <p>ESP32 local inference. Simulation only; no pump is connected.</p>

  <!-- The file picker belongs to the browser. The separate camera button calls the board. -->
  <section>
    <h2>1. Plant image</h2>
    <input id="file" type="file" accept="image/*" capture="environment"><br>
    <img id="preview" alt=""><br>
    <button id="upload">Classify image</button>
    <button id="camera">ESP32-CAM capture (optional)</button>
  </section>

  <!-- Each input id is also the field name expected by onRun() on the ESP32. -->
  <section>
    <h2>2. Simulated sensors</h2>
    <label>EC at 25 C (mS/cm) <input id="ec" type="number" step=".01" value=".65"></label>
    <label>pH <input id="ph" type="number" step=".01" value="6.1"></label>
    <label>Water temperature C <input id="temp" type="number" step=".1" value="22"></label>
    <label>TDS ppm (500 scale) <input id="tds" type="number" step="1" value="325"></label>
    <label>Water level % <input id="level" type="number" step="1" value="80"></label>
    <label>Minutes since last dose <input id="minutes" type="number" step="1" value="30"></label>
    <button id="run">Run fuzzy controller</button>
    <button id="high">High EC test</button>
    <button id="mix">Simulate dose just added</button>
  </section>

  <section>
    <h2>Result</h2>
    <pre id="out">Upload image first.</pre>
  </section>

  <script>
    // 1. Look up an HTML element by its id and cache the result area.
    const $ = id => document.getElementById(id);
    const out = $('out');
    let busy = false;

    // 2. Send a POST request to the ESP32 that served this page.
    async function req(path, body) {
      const r = await fetch(path, {method: 'POST', body});
      const t = await r.text();

      // Errors arrive as plain text. Successful responses contain JSON.
      if (!r.ok) {
        throw Error(t);
      }
      return JSON.parse(t);
    }

    // 3. Handle one button action at a time and show any error in the result area.
    async function work(fn) {
      if (busy) {
        return;
      }
      busy = true;
      try {
        out.textContent = 'Processing...';
        await fn();
      } catch (e) {
        out.textContent = e.message;
      } finally {
        busy = false;
      }
    }

    // 4. Load the selected file into the browser and draw it on a 64 x 64 canvas.
    $('upload').onclick = () => work(async () => {
      const f = $('file').files[0];
      if (!f) {
        throw Error('Select image');
      }

      const u = URL.createObjectURL(f);
      try {
        let im = new Image();
        im.src = u;
        await im.decode();

        const c = document.createElement('canvas');
        c.width = 64;
        c.height = 64;
        const ctx = c.getContext('2d');
        ctx.drawImage(im, 0, 0, 64, 64);
        $('preview').src = c.toDataURL();

        // Canvas gives 4 bytes per pixel. Copy R, G and B and skip alpha.
        const d = ctx.getImageData(0, 0, 64, 64).data;
        const rgb = new Uint8Array(12288);
        for (let i = 0, j = 0; i < d.length; i += 4) {
          rgb[j++] = d[i];     // Red
          rgb[j++] = d[i + 1]; // Green
          rgb[j++] = d[i + 2]; // Blue
        }

        // Upload exactly 64 x 64 x 3 raw bytes in the image form field.
        const form = new FormData();
        form.append('image', new Blob([rgb], {type: 'application/octet-stream'}), 'rgb.bin');
        out.textContent = JSON.stringify(await req('/image', form), null, 2);
      } finally {
        URL.revokeObjectURL(u); // Release the temporary file URL.
      }
    });

    // 5. Optional ESP32-CAM capture. The standard board returns a message here.
    $('camera').onclick = () => work(async () => {
      out.textContent = JSON.stringify(await req('/capture', new URLSearchParams()), null, 2);
    });

    // 6. Send the six readings as text. The board keeps the last image result.
    async function run() {
      const f = new URLSearchParams();
      for (const k of ['ec', 'ph', 'temp', 'tds', 'level', 'minutes']) {
        f.set(k, $(k).value);
      }
      out.textContent = JSON.stringify(await req('/run', f), null, 2);
    }

    $('run').onclick = () => work(run);

    // 7. Test high conductivity with a matching TDS value on the 500 scale.
    $('high').onclick = () => work(async () => {
      $('ec').value = 2;
      $('tds').value = 1000;
      await run();
    });

    // 8. Set only elapsed time to zero. All other values stay as entered.
    $('mix').onclick = () => work(async () => {
      $('minutes').value = 0;
      await run();
    });
  </script>
</body>
</html>)HTML";
