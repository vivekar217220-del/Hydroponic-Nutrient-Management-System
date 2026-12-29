#pragma once

#include <math.h>
#include <float.h>

// HydroPi simulation. These six values come from the web form.
// All thresholds and stock response values below are prototype assumptions.
// The controller only calculates a result. It never activates a pump.
struct Sensors {
    float ec;       // Conductivity in mS/cm, already compensated to 25 C.
    float ph;       // Acidity or alkalinity of the solution.
    float temp;     // Water temperature in degrees Celsius.
    float tds;      // Total dissolved solids in ppm, on the 500 scale.
    float level;    // Water level in percent.
    float minutes;  // Manually entered elapsed time since the last dose.
};

struct Result {
    const char* status;  // First reason for holding, or SIM_BALANCED_STOCK.
    float veryLow;       // Degree of membership in the very low EC range.
    float low;           // Degree of membership in the low EC range.
    float normal;        // Degree of membership in the normal EC range.
    float trust;         // Image confidence mapped onto a 0..1 scale.
    float demand;        // Percentage of one simulated 20 mL maximum.
    float ml;            // Hypothetical volume of balanced stock, in mL.
};

// Limit a number to the interval [0, 1].
static inline float clamp01(float x) {
    return fmaxf(0, fminf(1, x));
}

// A rising ramp is zero at and below a, one at and above b,
// and increases linearly in between. Each call uses b > a.
static inline float up(float x, float a, float b) {
    return clamp01((x - a) / (b - a));
}

// cls is 0 for N, 1 for P, 2 for K, 3 for FN, or -1 for no fresh image.
// confidence is the winning softmax score, expressed as a fraction.
static inline Result decide(const Sensors &s, int cls, float confidence) {
    // Every early return leaves the calculated volume at zero.
    // Order matters. The first failed condition determines the status.
    Result r = {"HOLD", 0, 0, 0, 0, 0, 0};

    // 1. Reject non-finite values and numbers outside the input limits.
    if (!isfinite(s.ec) || !isfinite(s.ph) || !isfinite(s.temp) ||
        !isfinite(s.tds) || !isfinite(s.level) || !isfinite(s.minutes) ||
        !isfinite(confidence) ||
        s.ec < 0 || s.ec > 10 ||
        s.ph < 0 || s.ph > 14 ||
        s.temp < 0 || s.temp > 60 ||
        s.tds < 0 || s.tds > 10000 ||
        s.level < 0 || s.level > 100 ||
        s.minutes < 0 ||
        confidence < 0 || confidence > 1) {
        r.status = "INVALID_INPUT";
        return r;
    }

    // 2. Check the reservoir before considering the image.
    if (s.level < 25) {
        r.status = "LOW_WATER";
        return r;
    }

    // High EC can have several causes. Time since dosing is a separate input.
    if (s.ec >= 1.8f) {
        r.status = "HIGH_EC_STOP";
        return r;
    }

    if (s.minutes < 15) {
        r.status = "MIXING_WAIT";
        return r;
    }

    if (s.ph < 6.0f || s.ph > 6.5f) {
        r.status = "CHECK_PH";
        return r;
    }

    if (s.temp < 18 || s.temp > 26) {
        r.status = "CHECK_TEMP";
        return r;
    }

    // On the selected meter scale, expected TDS = 500 * EC.
    // Allow the larger of 75 ppm and 15 percent of expected TDS.
    // Allow floating-point roundoff at equality. For EC 1.4 and TDS 805,
    // a fused multiply-subtract can yield 105.000015 instead of 105 ppm.
    const float expected = 500.0f * s.ec;
    const float tolerance = fmaxf(75.0f, .15f * expected);
    const float roundoff = 2.0f * FLT_EPSILON * fmaxf(expected, s.tds);
    if (fabsf(s.tds - expected) > tolerance + roundoff) {
        r.status = "EC_TDS_MISMATCH";
        return r;
    }

    // 3. Require a valid, fresh class and at least 75 percent confidence.
    if (cls < 0 || cls > 3 || confidence < .75f) {
        r.status = "IMAGE_REVIEW";
        return r;
    }

    // In this EC band even a strong visual symptom leads to a review.
    // EC reports total conductivity. It cannot identify a single nutrient.
    if (s.ec >= 1.2f) {
        r.status = cls == 3 ? "EC_IN_RANGE" : "CHECK_NUTRIENT_BALANCE";
        return r;
    }

    // 4. For EC below 1.2, blend neighboring ranges instead of switching
    // abruptly between them. At EC 0.71, the memberships are 0.4, 0.6, 0.
    r.veryLow = 1 - up(s.ec, .5f, .85f);
    r.low = fminf(up(s.ec, .5f, .85f), 1 - up(s.ec, .85f, 1.2f));
    r.normal = up(s.ec, .85f, 1.2f);

    // 5. Map confidence from 0.75..0.95 to 0..1, then cap it.
    // N, P and K receive the same boost. FN keeps the baseline EC response.
    // This trust factor describes the image score, never deficiency severity.
    r.trust = up(confidence, .75f, .95f);
    float suspect = cls == 3 ? 0 : r.trust;

    // 6. Weighted mean of three rule outputs, expressed in percent.
    // Very low EC contributes 70..100, low EC 30..45, and normal EC zero.
    // The zero term drops out of the numerator. Its weight stays in the sum.
    float sum = r.veryLow + r.low + r.normal;
    r.demand = (
        r.veryLow * (70 + 30 * suspect) +
        r.low * (30 + 15 * suspect)
    ) / sum;

    // 7. Compare the demand-based amount with a hypothetical EC-gap limit.
    // Assume 10 L, a target of 1.5 mS/cm, and an EC rise of 0.10 mS/cm
    // for every 1 mL of stock per liter. The water level only gates step 2.
    // At eligible EC values below 1.2, the gap limit exceeds 30 mL,
    // so the 20 mL demand scale determines the result in this version.
    r.ml = fminf(
        20 * r.demand / 100,
        fmaxf(0, (1.5f - s.ec) * 10 / .10f)
    );

    // Example with accepted N, confidence >= 0.95 and EC 0.71
    // 0.4 * 100 + 0.6 * 45 = 67 percent, giving 13.4 simulated mL.
    r.status = "SIM_BALANCED_STOCK";
    return r;
}
