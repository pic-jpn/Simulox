# Third-Party Licenses & Model Terms

Simulox links or integrates the following open-source libraries and tools. Model weights and external runtime binaries are **not** redistributed in this repository; users obtain them separately under their respective licenses.

## Libraries & Runtime Components

### 1. llama.cpp / ggml (`llama.dll`, `mtmd.dll`, `ggml*.dll`)
- **Project**: https://github.com/ggml-org/llama.cpp
- **License**: MIT License
- **Copyright**: Copyright (c) 2023-present The ggml authors

### 2. duplex.cpp (`duplex.dll`)
- **License**: MIT License

### 3. speech.cpp (`speech.exe`)
- **Role**: External local process for GGUF ASR and streaming PCM TTS
- **License**: MIT License (subject to the upstream `speech.cpp` release terms)

### 4. sherpa-onnx & ONNX Runtime (`sherpa-onnx.dll`, `onnxruntime.dll`)
- **Project**: https://github.com/k2-fsa/sherpa-onnx
- **License**: Apache License 2.0 (sherpa-onnx) / MIT License (ONNX Runtime)

### 5. NAudio
- **Project**: https://github.com/naudio/NAudio
- **License**: MIT License

### 6. Microsoft.Web.WebView2
- **Project**: https://developer.microsoft.com/en-us/microsoft-edge/webview2/
- **License**: BSD-3-Clause License (Microsoft Edge WebView2 SDK)

### 7. WebRTC Audio Processing (AEC3 Shim)
- **License**: BSD-3-Clause License

---

## AI Models (Downloaded Separately by Users)

The MIT License of Simulox applies **only** to Simulox's source code. Each AI model used with Simulox is governed by its own upstream license / terms of use:

- **Gemma 4 E4B IT (GGUF)**: Google Gemma Terms of Use (includes prohibited-use provisions and attribution requirements).
- **NVIDIA Nemotron 3.5 ASR Streaming 0.6B**: NVIDIA Open Model License (`LicenseRef-OpenMDW-1.1`).
- **Qwen3-TTS 0.6B CustomVoice**: Apache License 2.0.
