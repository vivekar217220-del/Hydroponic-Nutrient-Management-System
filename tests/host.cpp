// Compile on a desktop against the very same headers used by the ESP32 sketch.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fuzzy.h"
#include "tinyml.h"

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

static bool closeTo(float actual, float expected) {
    return fabsf(actual - expected) < 0.0001f;
}

static const Sensors demo = {0.71f, 6.1f, 22, 325, 80, 36};

static void checkDemo(int label, float score) {
    Result r = decide(demo, label, score);
    require(!std::strcmp(r.status, "SIM_BALANCED_STOCK"), "demo status");
    require(closeTo(r.veryLow, 0.4f) && closeTo(r.low, 0.6f)
            && r.normal == 0 && r.trust == 1, "demo memberships and trust");
    require(closeTo(r.demand, 67) && closeTo(r.ml, 13.4f), "demo volume");
}

static void checkHold(const char* expected, Sensors s, int label = 0, float score = 1) {
    Result r = decide(s, label, score);
    if (std::strcmp(r.status, expected) != 0) {
        std::fprintf(stderr, "Expected %s, got %s (EC %.8g, TDS %.8g)\n",
                     expected, r.status, s.ec, s.tds);
        std::exit(EXIT_FAILURE);
    }
    require(r.ml == 0 && r.demand == 0, "hold must have zero output");
}

static void checkController() {
    checkDemo(0, 1);
    checkDemo(1, 0.95f);
    checkDemo(2, 1);
    require(closeTo(decide(demo, 0, 0.75f).demand, 46), "acceptance boundary");
    require(closeTo(decide(demo, 0, 0.85f).demand, 56.5f), "partial trust");
    require(closeTo(decide(demo, 3, 1).demand, 46), "FN baseline");

    // Multiple failed conditions verify that the first applicable stop wins.
    checkHold("INVALID_INPUT", {NAN, 6, 22, 300, 0, 0});
    checkHold("INVALID_INPUT", {0.71f, 6, 22, 300, 101, 0});
    checkHold("INVALID_INPUT", demo, 0, INFINITY);
    checkHold("LOW_WATER", {1.8f, 6, 22, 900, 24, 0});
    checkHold("HIGH_EC_STOP", {1.8f, 6, 22, 900, 25, 0});
    checkHold("MIXING_WAIT", {0.71f, 5.9f, 22, 325, 25, 14});
    checkHold("CHECK_PH", {0.71f, 5.9f, 27, 325, 25, 15});
    checkHold("CHECK_PH", {0.71f, 6.6f, 22, 325, 25, 15});
    checkHold("CHECK_TEMP", {0.71f, 6, 27, 0, 25, 15});
    checkHold("CHECK_TEMP", {0.71f, 6, 17, 325, 25, 15});
    checkHold("EC_TDS_MISMATCH", {0.5f, 6, 18, 326, 25, 15}, -1, 0);
    checkHold("EC_TDS_MISMATCH", {1.4f, 6, 18, 806, 25, 15});
    checkHold("IMAGE_REVIEW", demo, -1, 0);
    checkHold("IMAGE_REVIEW", demo, 4, 1);
    checkHold("IMAGE_REVIEW", demo, 0, 0.749f);
    checkHold("CHECK_NUTRIENT_BALANCE", {1.2f, 6.5f, 26, 600, 25, 15});
    // Keep the decimal boundary case that exposed compiler-dependent rounding.
    checkHold("EC_IN_RANGE", {1.4f, 6.5f, 26, 805, 25, 15}, 3);
    checkHold("EC_TDS_MISMATCH", {1.4f, 6.5f, 26, 805.01f, 25, 15}, 3);
    // Use exactly representable floats for the inclusive 15% limit.
    // 1.5 * 500 = 750 ppm, so the allowed interval is [637.5, 862.5].
    checkHold("EC_IN_RANGE", {1.5f, 6.5f, 26, 862.5f, 25, 15}, 3);
    checkHold("EC_IN_RANGE", {1.5f, 6.5f, 26, 637.5f, 25, 15}, 3);
    checkHold("EC_TDS_MISMATCH", {1.5f, 6.5f, 26, 863, 25, 15}, 3);
    checkHold("EC_TDS_MISMATCH", {1.5f, 6.5f, 26, 637, 25, 15}, 3);

    // At the inclusive limits the simulated calculation must still run.
    require(closeTo(decide({0.5f, 6, 18, 325, 25, 15}, 0, 1).ml, 20), "maximum");
    require(closeTo(decide({0.85f, 6.5f, 26, 425, 25, 15}, 0, 1).ml, 9), "low peak");
    float previous = 20;
    for (int i = 0; i < 120; ++i) {
        float ec = i / 100.0f;
        Result r = decide({ec, 6.1f, 22, ec * 500, 80, 36}, 0, 1);
        require(closeTo(r.veryLow + r.low + r.normal, 1), "membership sum");
        require(r.ml >= 0 && r.ml <= previous + 0.0001f, "volume vs. rising EC");
        previous = r.ml;
    }
}

int main(int argc, char** argv) {
    checkController();
    std::fprintf(stderr, "Controller checks passed. Demo: 67%% demand, 13.40 mL simulated.\n");
    if (argc == 1) return 0;
    require(argc == 2, "usage: host [frames.rgb]");
    std::FILE* input = std::fopen(argv[1], "rb");
    require(input != nullptr, "open RGB frames");
    uint8_t rgb[64 * 64 * 3];
    while (std::size_t bytes = std::fread(rgb, 1, sizeof(rgb), input)) {
        require(bytes == sizeof(rgb), "truncated RGB frame");
        float p[4];
        int best = tinyml::classify(rgb, p);
        require(best >= 0 && best < 4, "class index");
        float total = 0;
        for (float v : p) {
            require(v >= 0 && v <= 1 && v <= p[best], "softmax ordering or range");
            total += v;
        }
        require(closeTo(total, 1), "softmax sum");
        if (best == 0 && p[best] >= 0.95f) checkDemo(best, p[best]);
        std::printf("%d %.9g\n", best, p[best]);
    }
    require(!std::ferror(input), "read RGB frames");
    std::fclose(input);
    return 0;
}
