# MedSigLIP 本地部署说明

按照 `quick_start_with_hugging_face.ipynb` 的流程在本地运行 MedSigLIP 模型。

## 1. 环境准备

建议使用 Python 3.10 或 3.11，并创建虚拟环境（可选但推荐）：

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS
```

安装依赖：

```bash
pip install -r requirements.txt
```

如需使用与官方评估一致的图像 resize（可选单元），可额外安装：

```bash
pip install tensorflow>=2.14.0
```

## 2. Hugging Face 访问

首次从 Hugging Face 拉取 `google/medsiglip-448` 时可能需要登录：

- 在 [Hugging Face](https://huggingface.co/) 注册并创建 Access Token。
- 在 notebook 第一个代码单元中运行后会提示登录，或在本机配置 token：
  - 命令行：`huggingface-cli login`
  - 或设置环境变量：`HF_TOKEN=你的token`

## 3. 运行 Notebook

在项目目录下用 Jupyter 或 VS Code / Cursor 打开并运行：

```bash
jupyter notebook quick_start_with_hugging_face.ipynb
```

或直接用 VS Code / Cursor 打开 `quick_start_with_hugging_face.ipynb`，从上到下依次运行各单元。

## 4. 流程概览

| 步骤 | 说明 |
|------|------|
| 认证 | 按需完成 Hugging Face 登录 |
| 下载图片 | 使用 Python 下载 SCIN 样本图（已适配 Windows，无需 wget） |
| 可选 resize | 若已装 TensorFlow，可运行该单元以与官方评估一致 |
| Zero-shot 分类 | 加载 `google/medsiglip-448`，对图像做多标签零样本分类 |
| 图像嵌入 | 使用 `SiglipVisionModel` 提取并可视化 embedding |

## 5. 注意事项

- **显存**：模型会下载到本地，GPU 显存约 1–2GB；无 GPU 时会在 CPU 上运行，速度较慢。
- **首次运行**：`from_pretrained("google/medsiglip-448")` 会从 Hugging Face 下载权重，需保证网络可访问 huggingface.co。
- **可选 resize 单元**：依赖 TensorFlow；若未安装，可跳过该单元，后续由 Transformers 的 processor 自动做 resize。

完成上述步骤后，即可在本地完成 MedSigLIP 的快速体验与嵌入提取。
