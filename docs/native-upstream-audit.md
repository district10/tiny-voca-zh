# C++ upstream audit

对 `n4ze3m/tiny-voca` 及其 README 里列出的 C++ 项目做了检查。

## 找到的实现

- 原仓库本身没有 C++ 推理目录。`js/tiny-voca.js` 是一个纯 JavaScript
  GGUF 推理器，包含 transformer、source-filter 和 GGUF 读取代码。
- [audio.cpp](https://github.com/0xShug0/audio.cpp) 有完整的
  `src/community_models/tiny_voca`。它把 tiny-voca 权重转成 GGUF，使用
  ggml 执行三个 transformer stack，并在 C++ 端实现 source-filter 和
  dizione 文本前端。它依赖 audio.cpp 自己的 runtime/framework，代码仓库是
  Apache-2.0。
- [tiny-voca-hindi](https://huggingface.co/RL10x/tiny-voca-hindi) 有一个更小的
  `cpp/src/tts.cpp`、`synth.cpp` 和 `scripts/to_gguf.py`。它使用 ggml
  0.29，C++ 网络执行部分与本项目的模型结构相近，但配置、声学层数量、
  Hindi 前端和 GGUF 元数据都是它自己的。该项目的 `NOTICE` 要求保留原始
  tiny-voca 和第三方归属信息。

## 当前取舍

当前实现借鉴了这些项目的输入输出边界和 source-filter 设计，但没有复制它们
的 runtime 源码。`native/` 直接执行本项目导出的 ONNX 图，使用 vendored 的
ONNX Runtime C API 头文件，并在运行时动态加载 ONNX Runtime。这使得核心只需
一个 C++17/CMake 构建，不需要引入 audio.cpp 的大型 framework，也不会把 Hindi
专用代码误用到中文模型上。

如果后续需要完全移除 ONNX Runtime 动态库，最合适的下一步是把当前中文
checkpoint 按 `tiny-voca-hindi/scripts/to_gguf.py` 的方式导出成 GGUF，再把
`tts.cpp` 的 ggml stack 和 `synth.cpp` 的 host source-filter 适配到中文配置。
那会是一个独立的 GGUF backend，需要同时处理 ggml 版本、权重转换、模型
许可证和 NOTICE，暂时没有混入最小核心。

