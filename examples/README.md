# 官方 API 示例

[中文](README.md) · [English](README.en.md)

[metrics.py](metrics.py)

以下脚本是 [支持任务](../support/tasks.json) 的代表配置，均由 `tools/run_example.py` 执行并输出 `RESULT_JSON` 断言：

- [text/rouge.py](text/rouge.py)：ROUGE 文本生成评估
- [text/perplexity.py](text/perplexity.py)：语言模型困惑度
- [text/bertscore.py](text/bertscore.py)：BERTScore 语义相似度
- [image/clip_score.py](image/clip_score.py)：CLIP 图文匹配
- [image/spatial_correlation_coef.py](image/spatial_correlation_coef.py)：图像空间相关性
- [audio/signal_to_noise_ratio.py](audio/signal_to_noise_ratio.py)：音频信噪比
- [audio/pesq.py](audio/pesq.py)：PESQ 语音质量评估
- [audio/text_to_speech.py](audio/text_to_speech.py)：语音合成评估

模型脚本使用 `HF_HOME` 中的本地缓存，不访问网络。示例执行本身不代表已记录硬件验收；验收证据按[测试说明](../docs/testing.md)生成。

按[快速开始](../docs/quickstart.md) 配置前端后运行脚本。示例使用官方 API 并检查运行时身份，不下载模型；有示例不代表已记录硬件验收。
