namespace Simulox.Core.Audio;

public readonly record struct NoiseGateResult(
    bool IsSpeechActive,
    float SpeechBandRms,
    float FullBandRms,
    float NoiseFloorRms,
    float GateGain);

/// <summary>
/// Zero-latency adaptive speech-band noise gate and BGM-aware VAD pre-processor (16kHz mono float32).
/// Uses an 85Hz high-pass filter on the audio path and a 300-3400Hz speech-band side-chain detector
/// with asymmetric noise-floor tracking so steady BGM or ambient room noise is attenuated before ASR
/// while human speech bursts pass cleanly with smooth attack/hold/release envelopes.
/// </summary>
public sealed class AdaptiveSpeechNoiseGate
{
    private readonly int _sampleRate;
    private readonly float _minOpenRms;
    private readonly float _openSnrMultiplier;
    private readonly float _closeSnrMultiplier;
    private readonly float _minSpeechBandRatio;
    private readonly float _closedGain;
    private readonly int _holdFrames;
    private readonly float _attackCoeff;
    private readonly float _releaseCoeff;
    private readonly float _targetSpeechRms;
    private readonly float _maxAgcGain;

    // 2nd-order Butterworth HPF (85 Hz) on main audio path
    private readonly Biquad _mainHpf;
    // Side-chain speech-band filter: HPF (300 Hz) + LPF (3400 Hz)
    private readonly Biquad _sideHpf;
    private readonly Biquad _sideLpf;

    private float _noiseFloorRms;
    private bool _floorInitialized;
    private bool _gateOpen;
    private int _holdRemainingFrames;
    private float _currentGain;
    private float _agcGain;

    public float NoiseFloorRms => _noiseFloorRms;
    public bool IsGateOpen => _gateOpen;

    public AdaptiveSpeechNoiseGate(
        int sampleRate = 16000,
        float minOpenRms = 0.0005f,
        float openSnrMultiplier = 2.2f,
        float closeSnrMultiplier = 1.45f,
        float minSpeechBandRatio = 0.25f,
        float closedGain = 0.0f,
        int holdMs = 280,
        float attackMs = 8f,
        float releaseMs = 120f,
        float targetSpeechRms = 0.08f,
        float maxAgcGain = 24.0f)
    {
        _sampleRate = Math.Max(8000, sampleRate);
        _minOpenRms = Math.Clamp(minOpenRms, 0.0001f, 0.1f);
        _openSnrMultiplier = Math.Max(1.2f, openSnrMultiplier);
        _closeSnrMultiplier = Math.Clamp(closeSnrMultiplier, 1.05f, _openSnrMultiplier);
        _minSpeechBandRatio = Math.Clamp(minSpeechBandRatio, 0.05f, 0.9f);
        _closedGain = Math.Clamp(closedGain, 0f, 0.25f);
        _holdFrames = Math.Max(1, holdMs / 20); // 20ms analysis frames
        _attackCoeff = MathF.Exp(-1f / Math.Max(1f, _sampleRate * (attackMs / 1000f)));
        _releaseCoeff = MathF.Exp(-1f / Math.Max(1f, _sampleRate * (releaseMs / 1000f)));
        _targetSpeechRms = Math.Clamp(targetSpeechRms, 0.02f, 0.25f);
        _maxAgcGain = Math.Clamp(maxAgcGain, 1.0f, 40.0f);

        _mainHpf = Biquad.CreateHighPass(_sampleRate, 85f, 0.7071f);
        _sideHpf = Biquad.CreateHighPass(_sampleRate, 300f, 0.7071f);
        _sideLpf = Biquad.CreateLowPass(_sampleRate, 3400f, 0.7071f);

        Reset();
    }

    public void Reset()
    {
        _mainHpf.Reset();
        _sideHpf.Reset();
        _sideLpf.Reset();
        _noiseFloorRms = 0.0004f;
        _floorInitialized = false;
        _gateOpen = false;
        _holdRemainingFrames = 0;
        _currentGain = _closedGain;
        _agcGain = 1.0f;
    }

    /// <summary>
    /// Processes 16kHz mono PCM in-place in 20ms sub-frames (320 samples).
    /// High-pass filters rumble, tracks background BGM/noise floor, attenuates non-speech regions,
    /// and reports whether speech was active in this chunk.
    /// </summary>
    public NoiseGateResult ProcessInPlace(Span<float> pcm)
    {
        if (pcm.IsEmpty)
            return new NoiseGateResult(false, 0f, 0f, _noiseFloorRms, _currentGain);

        int frameSize = Math.Max(1, _sampleRate / 50); // 20ms = 320 samples @ 16kHz
        bool anySpeechActive = false;
        float maxSpeechRms = 0f;
        float maxFullRms = 0f;

        int offset = 0;
        while (offset < pcm.Length)
        {
            int len = Math.Min(frameSize, pcm.Length - offset);
            var sub = pcm.Slice(offset, len);

            double sumFullSq = 0;
            double sumSpeechSq = 0;
            for (int i = 0; i < len; i++)
            {
                float hp = _mainHpf.Process(sub[i]);
                sub[i] = hp;
                sumFullSq += hp * hp;

                float sb = _sideLpf.Process(_sideHpf.Process(hp));
                sumSpeechSq += sb * sb;
            }

            float fullRms = MathF.Sqrt((float)(sumFullSq / len));
            float speechRms = MathF.Sqrt((float)(sumSpeechSq / len));
            float speechRatio = speechRms / (fullRms + 1e-6f);

            maxFullRms = Math.Max(maxFullRms, fullRms);
            maxSpeechRms = Math.Max(maxSpeechRms, speechRms);

            // Update adaptive noise floor before gate decision
            if (!_floorInitialized)
            {
                _noiseFloorRms = Math.Clamp(speechRms, 0.00015f, 0.045f);
                _floorInitialized = true;
            }
            else if (speechRms < _noiseFloorRms)
            {
                // Fast downward tracking when noise/BGM drops
                _noiseFloorRms = _noiseFloorRms * 0.78f + speechRms * 0.22f;
            }
            else
            {
                // Slow upward tracking: steady BGM or café noise gradually sets the floor,
                // while speech bursts remain well above it.
                float alphaUp = _gateOpen ? 0.005f : 0.040f;
                _noiseFloorRms = _noiseFloorRms * (1f - alphaUp) + speechRms * alphaUp;
            }
            _noiseFloorRms = Math.Clamp(_noiseFloorRms, 0.00015f, 0.12f);

            float openThresh = Math.Max(_minOpenRms, _noiseFloorRms * _openSnrMultiplier);
            float closeThresh = Math.Max(_minOpenRms * 0.65f, _noiseFloorRms * _closeSnrMultiplier);

            bool speechDetected = speechRms >= openThresh && speechRatio >= _minSpeechBandRatio;
            if (speechDetected)
            {
                _gateOpen = true;
                _holdRemainingFrames = _holdFrames;
            }
            else if (_gateOpen)
            {
                if (speechRms >= closeThresh && speechRatio >= _minSpeechBandRatio * 0.85f)
                {
                    _holdRemainingFrames = _holdFrames;
                }
                else if (_holdRemainingFrames > 0)
                {
                    _holdRemainingFrames--;
                }
                else
                {
                    _gateOpen = false;
                }
            }

            if (_gateOpen)
            {
                anySpeechActive = true;
                // Smooth, bounded AGC ONLY during active speech so very quiet microphones (-50..-60 dBFS)
                // reach healthy ASR levels without ever amplifying silence or BGM when gated closed.
                if (speechDetected && fullRms > 0.0002f)
                {
                    float desiredAgc = Math.Clamp(_targetSpeechRms / fullRms, 1.0f, _maxAgcGain);
                    float agcAlpha = desiredAgc < _agcGain ? 0.35f : 0.15f; // Fast duck on loud peaks, smooth boost
                    _agcGain = _agcGain * (1f - agcAlpha) + desiredAgc * agcAlpha;
                }
            }

            float targetGain = _gateOpen ? _agcGain : _closedGain;
            float coeff = targetGain > _currentGain ? _attackCoeff : _releaseCoeff;

            for (int i = 0; i < len; i++)
            {
                _currentGain = coeff * _currentGain + (1f - coeff) * targetGain;
                sub[i] = Math.Clamp(sub[i] * _currentGain, -0.98f, 0.98f);
            }

            offset += len;
        }

        return new NoiseGateResult(anySpeechActive, maxSpeechRms, maxFullRms, _noiseFloorRms, _currentGain);
    }

    private sealed class Biquad
    {
        private readonly float _b0, _b1, _b2, _a1, _a2;
        private float _z1, _z2;

        private Biquad(float b0, float b1, float b2, float a1, float a2)
        {
            _b0 = b0;
            _b1 = b1;
            _b2 = b2;
            _a1 = a1;
            _a2 = a2;
        }

        public static Biquad CreateHighPass(int sampleRate, float cutoffHz, float q)
        {
            float w0 = 2f * MathF.PI * cutoffHz / sampleRate;
            float cos = MathF.Cos(w0);
            float alpha = MathF.Sin(w0) / (2f * q);
            float a0 = 1f + alpha;
            return new Biquad(
                (1f + cos) / 2f / a0,
                -(1f + cos) / a0,
                (1f + cos) / 2f / a0,
                (-2f * cos) / a0,
                (1f - alpha) / a0);
        }

        public static Biquad CreateLowPass(int sampleRate, float cutoffHz, float q)
        {
            float w0 = 2f * MathF.PI * cutoffHz / sampleRate;
            float cos = MathF.Cos(w0);
            float alpha = MathF.Sin(w0) / (2f * q);
            float a0 = 1f + alpha;
            return new Biquad(
                (1f - cos) / 2f / a0,
                (1f - cos) / a0,
                (1f - cos) / 2f / a0,
                (-2f * cos) / a0,
                (1f - alpha) / a0);
        }

        public float Process(float x)
        {
            float y = _b0 * x + _z1;
            _z1 = _b1 * x - _a1 * y + _z2;
            _z2 = _b2 * x - _a2 * y;
            return y;
        }

        public void Reset()
        {
            _z1 = 0f;
            _z2 = 0f;
        }
    }
}
