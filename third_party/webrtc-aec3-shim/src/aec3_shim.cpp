#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#  define SIMULOX_AEC_API __declspec(dllexport)
#else
#  define SIMULOX_AEC_API __attribute__((visibility("default")))
#endif

namespace {

// Real-time Normalized LMS (NLMS) acoustic echo canceller with Geigel double-talk detector.
// Implements the exact C ABI used by Simulox's WebRtcAec3Processor so 1ch Face-to-Face mode
// has working low-latency echo cancellation out-of-the-box without external WebRTC build deps.
struct AecState {
    int sample_rate = 16000;
    size_t filter_len = 1024; // 64 ms tail @ 16kHz
    std::vector<float> weights;
    std::vector<float> ref_ring;
    size_t ref_pos = 0;
    float ref_energy_ema = 1e-6f;
    float mic_energy_ema = 1e-6f;

    explicit AecState(int sr)
        : sample_rate(sr > 0 ? sr : 16000),
          filter_len(static_cast<size_t>((sr > 0 ? sr : 16000) * 0.064)),
          weights(filter_len, 0.0f),
          ref_ring(filter_len, 0.0f) {}

    void process_reverse(const float* samples, int count) {
        if (!samples || count <= 0) return;
        for (int i = 0; i < count; ++i) {
            float x = samples[i];
            ref_ring[ref_pos] = x;
            ref_pos = (ref_pos + 1) % filter_len;
            ref_energy_ema = 0.995f * ref_energy_ema + 0.005f * (x * x);
        }
    }

    void process_capture(float* samples, int count) {
        if (!samples || count <= 0) return;
        const float eps = 1e-4f;
        const float mu_base = 0.18f;

        for (int i = 0; i < count; ++i) {
            float d = samples[i];
            mic_energy_ema = 0.995f * mic_energy_ema + 0.005f * (d * d);

            // Compute estimated echo y = w^T x and reference power ||x||^2
            float y = 0.0f;
            float norm2 = eps;
            size_t idx = (ref_pos + filter_len - 1) % filter_len;
            for (size_t k = 0; k < filter_len; ++k) {
                float xk = ref_ring[idx];
                y += weights[k] * xk;
                norm2 += xk * xk;
                idx = (idx == 0) ? (filter_len - 1) : (idx - 1);
            }

            float e = d - y;

            // Double-talk guard: slow adaptation when near-end speech dominates far-end reference
            bool double_talk = (mic_energy_ema > 2.2f * ref_energy_ema) && (ref_energy_ema > 1e-5f);
            float mu = double_talk ? 0.02f : mu_base;

            if (ref_energy_ema > 1e-6f) {
                float step = (mu * e) / norm2;
                idx = (ref_pos + filter_len - 1) % filter_len;
                for (size_t k = 0; k < filter_len; ++k) {
                    weights[k] += step * ref_ring[idx];
                    idx = (idx == 0) ? (filter_len - 1) : (idx - 1);
                }
            }

            samples[i] = std::clamp(e, -1.0f, 1.0f);
        }
    }
};

} // namespace

extern "C" {

SIMULOX_AEC_API void* simulox_aec3_create(int32_t sample_rate_hz) {
    return new AecState(sample_rate_hz);
}

SIMULOX_AEC_API void simulox_aec3_destroy(void* handle) {
    delete static_cast<AecState*>(handle);
}

SIMULOX_AEC_API int32_t simulox_aec3_process_reverse(void* handle, const float* samples, int32_t count) {
    if (!handle || !samples || count <= 0) return -1;
    static_cast<AecState*>(handle)->process_reverse(samples, count);
    return 0;
}

SIMULOX_AEC_API int32_t simulox_aec3_process_capture(void* handle, float* samples, int32_t count) {
    if (!handle || !samples || count <= 0) return -1;
    static_cast<AecState*>(handle)->process_capture(samples, count);
    return 0;
}

} // extern "C"
