# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

按建议实施优先级排序，先从上面的任务开始。点击芯片状态查看已测配置与结果。

[验证记录](validation.md) · [测试与验收规则](testing.md)

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [ROUGE 文本生成评估](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/rouge.py) | [部分验证](validation.md#examples-text-rouge-py) | [部分验证](validation.md#examples-text-rouge-py) | [未验证](validation.md#examples-text-rouge-py) | [未验证](validation.md#examples-text-rouge-py) |
| [语言模型困惑度](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/perplexity.py) | [部分验证](validation.md#examples-text-perplexity-py) | [部分验证](validation.md#examples-text-perplexity-py) | [未验证](validation.md#examples-text-perplexity-py) | [未验证](validation.md#examples-text-perplexity-py) |
| [BERTScore 语义相似度](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/text/bertscore.py) | [部分验证](validation.md#examples-text-bertscore-py) | [未验证](validation.md#examples-text-bertscore-py) | [未验证](validation.md#examples-text-bertscore-py) | [未验证](validation.md#examples-text-bertscore-py) |
| [CLIP 图文匹配](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/clip_score.py) | [部分验证](validation.md#examples-image-clip-score-py) | [部分验证](validation.md#examples-image-clip-score-py) | [未验证](validation.md#examples-image-clip-score-py) | [未验证](validation.md#examples-image-clip-score-py) |
| [图像空间相关性](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/image/spatial_correlation_coef.py) | [部分验证](validation.md#examples-image-spatial-correlation-coef-py) | [部分验证](validation.md#examples-image-spatial-correlation-coef-py) | [未验证](validation.md#examples-image-spatial-correlation-coef-py) | [未验证](validation.md#examples-image-spatial-correlation-coef-py) |
| [音频信噪比](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/signal_to_noise_ratio.py) | [部分验证](validation.md#examples-audio-signal-to-noise-ratio-py) | [部分验证](validation.md#examples-audio-signal-to-noise-ratio-py) | [未验证](validation.md#examples-audio-signal-to-noise-ratio-py) | [未验证](validation.md#examples-audio-signal-to-noise-ratio-py) |
| [PESQ 语音质量评估](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/pesq.py) | [部分验证](validation.md#examples-audio-pesq-py) | [部分验证](validation.md#examples-audio-pesq-py) | [未验证](validation.md#examples-audio-pesq-py) | [未验证](validation.md#examples-audio-pesq-py) |
| [语音合成评估](https://github.com/Lightning-AI/torchmetrics/blob/986eb900b8bc660ff8174c95ec8f702e0e5cb6ca/examples/audio/text_to_speech.py) | [部分验证](validation.md#examples-audio-text-to-speech-py) | [未验证](validation.md#examples-audio-text-to-speech-py) | [未验证](validation.md#examples-audio-text-to-speech-py) | [未验证](validation.md#examples-audio-text-to-speech-py) |
