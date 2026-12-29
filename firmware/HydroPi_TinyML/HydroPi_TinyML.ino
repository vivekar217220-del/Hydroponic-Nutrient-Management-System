// HydroPi | ESP32 local image classification and simulated nutrient demand
// Arduino starts at setup() and then calls loop() repeatedly.
// The web server calls the helper functions below when a browser sends a request.

#include <WiFi.h>       // Create a local Wi-Fi network.
#include <esp_random.h> // Generate a new local network password on each boot.
#include <WebServer.h>  // Receive HTTP requests and send responses.
#include <stdlib.h>     // Convert text to numbers with strtof().
#include "tinyml.h"     // Run the trained CNN using the weights in model_data.h.
#include "fuzzy.h"      // Check simulated readings and calculate the result.
#include "dashboard.h"  // Store the browser page as a constant named PAGE.

// 1. Board configuration and shared memory
// Keep this at 0 for the standard ESP32 and browser upload.
// Use 1 only for an AI Thinker ESP32-CAM with PSRAM and the correct board selection.
#ifndef USE_AI_THINKER_CAMERA
#define USE_AI_THINKER_CAMERA 0
#endif

#if USE_AI_THINKER_CAMERA
#include "esp_camera.h"
#include "img_converters.h"
#endif

WebServer server(80);                  // HTTP listens on TCP port 80.
static uint8_t rgb[12288];             // 64 x 64 pixels, three bytes per pixel.
static size_t received = 0;            // Bytes copied during this upload.
static bool uploadOK = false;          // Cleared on abort or incorrect size.
static int label = -1;                 // -1 means no usable prediction.
static float probs[4] = {};            // Four scores in the training label order.
static unsigned long imageAt = 0;      // Time in milliseconds when inference ended.
const char* names[] = {"N", "P", "K", "FN"};

// 2. Optional camera branch
// The compiler skips this entire block when USE_AI_THINKER_CAMERA is 0.
#if USE_AI_THINKER_CAMERA
static bool cameraReady = false;

bool initCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;

  // These GPIO assignments belong to the AI Thinker camera board.
  c.pin_d0 = 5;
  c.pin_d1 = 18;
  c.pin_d2 = 19;
  c.pin_d3 = 21;
  c.pin_d4 = 36;
  c.pin_d5 = 39;
  c.pin_d6 = 34;
  c.pin_d7 = 35;
  c.pin_xclk = 0;
  c.pin_pclk = 22;
  c.pin_vsync = 25;
  c.pin_href = 23;
  c.pin_sccb_sda = 26;
  c.pin_sccb_scl = 27;
  c.pin_pwdn = 32;
  c.pin_reset = -1;

  // Capture one JPEG frame in external memory.
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QQVGA;
  c.jpeg_quality = 12;
  c.fb_count = 1;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  return psramFound() && esp_camera_init(&c) == ESP_OK;
}

bool capture() {
  if (!cameraReady) {
    return false;
  }

  camera_fb_t* f = esp_camera_fb_get();
  if (!f) {
    return false;
  }

  // Reserve three bytes per source pixel and decode the JPEG.
  uint8_t* p = (uint8_t*)ps_malloc(f->width * f->height * 3);
  bool ok = p && fmt2rgb888(f->buf, f->len, f->format, p);

  if (ok) {
    // Sample one source pixel for each output location in the 64 x 64 grid.
    for (int y = 0; y < 64; y++) {
      for (int x = 0; x < 64; x++) {
        int sy = (2 * y + 1) * f->height / 128;
        int sx = (2 * x + 1) * f->width / 128;
        for (int c = 0; c < 3; c++) {
          rgb[(y * 64 + x) * 3 + c] = p[(sy * f->width + sx) * 3 + c];
        }
      }
    }
  }

  free(p);                 // Release the temporary decoded image.
  esp_camera_fb_return(f); // Return the frame to the camera driver.
  return ok;
}
#endif

// 3. Image classification and prediction lifetime
void classify() {
  label = tinyml::classify(rgb, probs); // Write the four scores and get the winner.
  imageAt = millis();                   // Start the ten-minute reuse period.
}

bool fresh() {
  // Unsigned subtraction works across the millis() counter rollover.
  return label >= 0 && (unsigned long)(millis() - imageAt) < 600000UL;
}

void sendImage() {
  char j[300];

  // Adjacent quoted strings join into one JSON format string at compile time.
  // A score of 0.75 or higher passes the image check. Sensor checks come later.
  snprintf(
    j, sizeof(j),
    "{\"label\":\"%s\","
    "\"accepted\":%s,"
    "\"scores\":{\"N\":%.4f,\"P\":%.4f,\"K\":%.4f,\"FN\":%.4f},"
    "\"pump_enabled\":false}",
    names[label],
    probs[label] >= .75f ? "true" : "false",
    probs[0], probs[1], probs[2], probs[3]
  );
  server.send(200, "application/json", j);
}

// 4. Receive POST /image in chunks. Each new upload replaces the last result.
void onUpload() {
  HTTPUpload& u = server.upload();

  if (u.status == UPLOAD_FILE_START) {
    received = 0;
    uploadOK = true;
    label = -1;
  } else if (u.status == UPLOAD_FILE_WRITE) {
    // Check remaining space before copying any bytes into the RGB buffer.
    if (!uploadOK || u.currentSize > sizeof(rgb) - received) {
      uploadOK = false;
    } else {
      memcpy(rgb + received, u.buf, u.currentSize);
      received += u.currentSize;
    }
  } else if (u.status == UPLOAD_FILE_ABORTED) {
    uploadOK = false;
    label = -1;
  } else if (u.status == UPLOAD_FILE_END) {
    // A short upload is invalid even if every individual chunk fit.
    uploadOK = uploadOK && received == sizeof(rgb);
  }
}

// 5. Parse one text form field into the caller's floating-point variable.
bool readFloat(const char* key, float& v) {
  if (!server.hasArg(key)) {
    return false;
  }

  String s = server.arg(key);
  char* end;
  v = strtof(s.c_str(), &end);

  // Require a number, no extra characters at the end, and a finite value.
  return end != s.c_str() && *end == 0 && isfinite(v);
}

// 6. POST /run combines manual readings with the most recent fresh prediction.
void onRun() {
  Sensors s;
  if (!readFloat("ec", s.ec) ||
      !readFloat("ph", s.ph) ||
      !readFloat("temp", s.temp) ||
      !readFloat("tds", s.tds) ||
      !readFloat("level", s.level) ||
      !readFloat("minutes", s.minutes)) {
    server.send(400, "text/plain", "All six sensor fields must be finite numbers");
    return;
  }

  // An expired image gets class -1 and score 0. Avoid indexing probs[-1].
  int cls = fresh() ? label : -1;
  float score = cls < 0 ? 0 : probs[cls];
  Result r = decide(s, cls, score); // The rules and equations live in fuzzy.h.

  // Each format specifier below consumes the next value in the argument list.
  char j[700];
  snprintf(
    j, sizeof(j),
    "{\"mode\":\"SIMULATION_ONLY\","
    "\"label\":\"%s\","
    "\"confidence\":%.4f,"
    "\"EC25\":%.3f,"
    "\"pH\":%.2f,"
    "\"temperature_C\":%.2f,"
    "\"TDS_ppm\":%.1f,"
    "\"level_pct\":%.1f,"
    "\"minutes_since_dose\":%.1f,"
    "\"status\":\"%s\","
    "\"very_low\":%.3f,"
    "\"low\":%.3f,"
    "\"normal\":%.3f,"
    "\"diagnostic_trust\":%.3f,"
    "\"demand_pct\":%.2f,"
    "\"sim_balanced_stock_mL\":%.2f,"
    "\"pump_enabled\":false}",
    cls < 0 ? "UNKNOWN" : names[cls],
    score,
    s.ec, s.ph, s.temp, s.tds, s.level, s.minutes,
    r.status,
    r.veryLow, r.low, r.normal,
    r.trust, r.demand, r.ml
  );

  Serial.println(j);                       // Show the calculation on the computer.
  server.send(200, "application/json", j); // Show the same result in the browser.
}

// 7. Arduino runs setup() once after power-on or reset.
void setup() {
  Serial.begin(115200); // Choose the same baud rate in Serial Monitor.

#if USE_AI_THINKER_CAMERA
  cameraReady = initCamera();
  Serial.printf("Camera ready: %d\n", cameraReady);
#endif

  // The ESP32 creates its own local access point. The phone or laptop joins it.
  if (!WiFi.mode(WIFI_AP)) {
    Serial.println("Cannot start Wi-Fi");
    return;
  }
  // Avoid publishing a shared Wi-Fi password with the sketch.
  char password[17];
  snprintf(password, sizeof(password), "%08lx%08lx",
           (unsigned long)esp_random(), (unsigned long)esp_random());
  if (!WiFi.softAP("HydroPi-TinyML", password)) {
    Serial.println("AP failed");
    return;
  }
  Serial.printf("HydroPi-TinyML password for this boot: %s\n", password);
  Serial.println(WiFi.softAPIP()); // Open the printed address over HTTP.

  // Register the handlers before starting the server. Each [] block is a callback.
  server.on("/", HTTP_GET, [] {
    server.send_P(200, "text/html", PAGE);
  });

  // onUpload processes chunks. The callback below handles the completed request.
  server.on("/image", HTTP_POST, [] {
    if (!uploadOK || received != sizeof(rgb)) {
      label = -1;
      server.send(400, "text/plain", "Expected exactly 12288 RGB bytes");
      return;
    }

    uploadOK = false;
    classify();
    sendImage();
  }, onUpload);

  // The standard ESP32 has this route too. It returns HTTP 503 with the camera off.
  server.on("/capture", HTTP_POST, [] {
    label = -1;
#if USE_AI_THINKER_CAMERA
    if (capture()) {
      classify();
      sendImage();
      return;
    }
#endif
    server.send(503, "text/plain", "Onboard camera not configured or capture failed; use image upload.");
  });

  server.on("/run", HTTP_POST, onRun);
  server.begin();
  Serial.printf("Free heap: %u\n", ESP.getFreeHeap());
}

// 8. Arduino repeats loop() so the server can process new browser requests.
void loop() {
  server.handleClient();
  delay(2);
}
