# GPT_lab

**从零理解 Transformer、GPT、LLM 与多模态大模型的个人 AI 实验室。**

GPT_lab 是一个以 PyTorch 为核心的个人 AI 学习与工程实验项目。

本项目通过从零实现、训练、微调和部署不同规模的神经网络模型，逐步理解现代大语言模型（LLM）和视觉语言模型（VLM）的底层原理。

项目不仅关注模型的使用，更关注模型内部的工作机制，包括数据处理、Tokenization、Embedding、Attention、Transformer、训练优化、知识蒸馏和多模态特征融合。

目标是通过实际代码和可复现实验，建立对现代 AI 模型从数据输入到推理输出的完整工程认知。

---

## 1. 项目目标

本项目遵循一个基本原则：

**不以从零训练商业级大模型为目标，而是通过可控规模的实验，理解和掌握现代 AI 模型的核心技术。**

主要目标：

- 理解神经网络、CNN、Transformer 等基础架构。
- 从零实现 Decoder-only Transformer 和 GPT。
- 理解 Tokenizer、Embedding、Attention、Loss 和反向传播。
- 掌握语言模型的预训练、微调和 LoRA。
- 理解 Vision Transformer（ViT）的工作原理。
- 理解视觉编码器与语言模型之间的跨模态对齐机制。
- 尝试构建简化的视觉语言模型（VLM）。
- 掌握模型训练、评估、优化和推理部署的完整流程。

## 2. 技术路线

项目按照由浅入深的方式推进。

### Phase 1：Mini-GPT —— 从零理解 Transformer

状态：计划中

从最简单的字符级语言模型开始，逐步实现 GPT 的核心组件。

主要内容：

- PyTorch 基础与自动微分。
- Character-level Tokenizer。
- Token Embedding。
- Positional Embedding。
- Self-Attention。
- Causal Mask。
- Multi-Head Attention。
- Feed Forward Network。
- Residual Connection。
- Layer Normalization。
- Transformer Block。
- Language Model Head。
- Cross Entropy Loss。
- Backpropagation。

初始实验：

- 数据集：Tiny Shakespeare。
- 模型：Character-level Mini-GPT。
- 参数规模：约 1M～10M。
- 框架：PyTorch。

阶段目标：

能够独立实现一个小型 GPT 模型，完成训练、权重保存、加载和自回归文本生成。

### Phase 2：GPT-2 —— 复现经典 Decoder-only Transformer

状态：计划中

在 Mini-GPT 的基础上，实现更加完整的 GPT-2 架构。

主要内容：

- Byte-level BPE Tokenizer。
- GPT-2 Token Embedding。
- Learned Positional Embedding。
- Masked Multi-Head Self-Attention。
- GPT-2 Transformer Block。
- GPT-2 LM Head。
- 自回归训练与推理。
- 模型参数量和计算量分析。

参考架构：

| 配置 | GPT-2 Small |
|---|---:|
| Transformer Layers | 12 |
| Hidden Size | 768 |
| Attention Heads | 12 |
| Context Length | 1024 |
| Vocabulary Size | 50,257 |
| Parameters | 约 124M |

阶段目标：

理解并实现 GPT-2 Small 的核心架构，使用适当规模的公开语料进行训练实验。

注意：本阶段不以复现 OpenAI 原版 GPT-2 的训练数据规模和模型能力为目标。

### Phase 3：LLM Fine-tuning —— 预训练模型微调

状态：计划中

从自己实现的 GPT 转向使用成熟的开源预训练模型。

主要内容：

- Hugging Face Transformers。
- 预训练权重加载。
- Supervised Fine-tuning（SFT）。
- Full Fine-tuning。
- LoRA / QLoRA。
- Dataset Preparation。
- Training Pipeline。
- Checkpoint Management。
- 模型评估与生成效果对比。

重点理解：

- Pretraining 与 Fine-tuning 的区别。
- 模型参数如何通过训练发生变化。
- LoRA 如何减少可训练参数。
- 训练数据如何影响模型行为。

阶段目标：

能够独立完成一个开源语言模型的领域微调，并比较微调前后的效果。

### Phase 4：Vision Transformer —— 理解视觉 Transformer

状态：计划中

从自然语言处理扩展到计算机视觉。

主要内容：

- CNN 特征提取机制。
- Image Patch Embedding。
- Vision Transformer（ViT）。
- Positional Embedding。
- Vision Self-Attention。
- CLIP。
- Image-Text Contrastive Learning。
- 视觉特征提取与表示。

阶段目标：

理解传统 CNN 与 ViT 的架构区别，掌握视觉特征向量化以及图片与文本的语义对齐机制。

### Phase 5：VLM —— 构建简化版视觉语言模型

状态：计划中

将视觉编码器与语言模型连接，尝试构建自己的简化版 Vision-Language Model。

目标架构：

```text
          Image Input
               |
               v
          Vision Encoder
             (CLIP/ViT)
               |
               v
         Visual Features
               |
               v
            Projector
               |
               v
         Visual Embeddings
               |
               v
          GPT Transformer
               |
               v
            LM Head
               |
               v
          Text Generation
```

主要内容：

- Vision Encoder。
- Language Model。
- Projector / Adapter。
- Multimodal Alignment。
- Image Captioning。
- Multimodal Dataset。
- Visual Instruction Tuning。

初步实验方案：

使用预训练 CLIP ViT 作为视觉编码器，使用 GPT-2 作为语言模型，冻结主体参数，首先训练 Projector，建立视觉特征与文本生成之间的联系。

阶段目标：

实现一个能够接收图片并生成简单文字描述的实验性 VLM。

### Phase 6：模型优化与边缘部署

状态：后续规划

结合实际硬件环境，探索模型在边缘设备上的部署。

主要内容：

- Model Quantization。
- FP16 / INT8 / INT4。
- ONNX。
- TensorRT。
- CUDA Optimization。
- Inference Benchmark。
- GPU Memory Optimization。
- Jetson Orin Deployment。

重点研究 Transformer 模型在边缘 GPU 上的推理效率，以及不同架构在精度、延迟、功耗和内存占用之间的权衡。

---

## 3. 技术栈

| 技术 | 用途 |
|---|---|
| Python | 主要开发语言 |
| PyTorch | 神经网络实现与训练 |
| Hugging Face Transformers | 预训练模型与微调 |
| Hugging Face Tokenizers | Tokenizer 实现 |
| CUDA | GPU 加速 |
| NumPy | 数值计算 |
| Matplotlib | 实验数据可视化 |
| TensorBoard / Weights & Biases | 训练过程记录 |
| ONNX | 模型交换与部署 |
| TensorRT | NVIDIA GPU 推理优化 |

项目优先使用 PyTorch 原生 API 实现核心网络结构，避免过早依赖高级封装。

---

## 4. 实验硬件

初始实验平台：

| 硬件 | 配置 |
|---|---|
| CPU | Intel Core i7-13700F |
| GPU | NVIDIA RTX 3060 12GB |
| RAM | 24GB |
| OS | Windows 11 |
| GPU Framework | CUDA / PyTorch |

后续可使用其他 GPU 设备进行训练、推理和性能对比。

硬件配置并不限制项目的模型研究范围，但实验规模应根据显存、内存和实际训练速度合理调整。

---

## 5. 建议项目结构

以下为初期规划，实际目录将随着项目发展逐步调整。

```text
GPT_lab/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── mini_gpt.yaml
│   ├── gpt2.yaml
│   └── vlm.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── datasets.md
│
├── experiments/
│   ├── 01_mini_gpt/
│   ├── 02_gpt2/
│   ├── 03_finetuning/
│   ├── 04_vit/
│   └── 05_vlm/
│
├── src/
│   ├── tokenizers/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── utils/
│
├── checkpoints/
│
├── logs/
│
├── notebooks/
│
├── tests/
│
└── docs/
    ├── transformer.md
    ├── attention.md
    ├── gpt2.md
    ├── vit.md
    └── vlm.md
```

说明：

- `experiments/`：存放具体实验代码和配置。
- `src/`：存放可以复用的核心实现。
- `data/`：存放数据处理后的数据集索引和相关配置。
- `checkpoints/`：存放模型权重，不建议直接提交大型权重文件到 Git。
- `logs/`：存放训练日志。
- `notebooks/`：用于探索性实验和可视化。
- `tests/`：验证模型结构、张量维度和训练逻辑。
- `docs/`：记录技术原理与实验结论。

---

## 6. 数据集

初期优先使用公开、规模适中且适合教学实验的数据集。

| 数据集 | 用途 |
|---|---|
| Tiny Shakespeare | 字符级 GPT 入门 |
| TinyStories | 小型语言模型训练 |
| WikiText-2 | 英文语言建模 |
| WikiText-103 | 较大规模语言建模 |
| 中文公开文本语料 | 中文 Mini-GPT 与双语实验 |
| COCO Captions | 图片描述与 VLM 实验 |

所有数据集在使用前应检查来源、授权协议和使用限制。

数据集需要区分训练集、验证集和测试集，避免数据泄漏。

---

## 7. 实验规范

GPT_lab 不仅是代码集合，也是一个可复现的实验记录库。

每项实验尽量记录：

1. 实验目标与假设。
2. 模型架构及参数量。
3. 数据集来源与预处理方法。
4. 训练配置。
5. GPU 显存占用。
6. Training Loss / Validation Loss。
7. 训练耗时与推理速度。
8. 模型生成结果。
9. 实验问题与改进方向。

每个阶段都应当有明确的验收标准。

优先保证：

- 能够解释模型结构。
- 能够追踪数据流。
- 能够检查张量维度。
- 能够理解损失函数。
- 能够解释参数更新过程。
- 能够独立复现实验结果。

不以代码运行成功作为唯一验收标准。

---

## 8. 项目原则

**1. Understanding First**

优先理解原理，再使用成熟框架。

**2. Build Before Use**

核心组件尽量自己实现，理解其内部工作机制。

**3. Reproducibility**

实验需要保留配置、日志和模型权重，确保结果可以复现。

**4. Engineering-Oriented**

不仅关注模型效果，还关注计算量、内存、延迟和部署成本。

**5. Incremental Development**

从小模型开始，逐步增加复杂度，不盲目追求参数规模。

**6. AI-Assisted, Human-Verified**

允许使用 AI 辅助代码开发和技术研究，但关键模型结构、计算过程和实验结论需要自己理解与验证。

---

## 9. 当前项目状态

Phase 1 进行中：M0（环境与骨架）、M1（数据与 Character-level Tokenizer）、M2（Bigram 基线）已完成；M3（单头因果自注意力）已实现，等待确认。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 1 | Mini-GPT | 进行中（M0-M2 完成；M3 待验证） |
| Phase 2 | GPT-2 | 规划中 |
| Phase 3 | LLM Fine-tuning | 规划中 |
| Phase 4 | Vision Transformer | 规划中 |
| Phase 5 | VLM | 规划中 |
| Phase 6 | Edge Deployment | 规划中 |

**当前首要任务：使用 PyTorch 从零实现 Character-level Mini-GPT，并在 RTX 3060 12GB 上完成首次训练与文本生成。**

---

## 10. 项目愿景

GPT_lab 希望通过持续的实践，建立从传统神经网络到现代多模态大模型的完整技术认知。

从 CNN 到 ViT，从 Transformer 到 GPT，从语言模型到视觉语言模型，再到边缘设备上的模型部署。

最终形成一套能够理解、实现、训练、评估和优化现代 AI 模型的工程能力。

**Learn the Architecture. Understand the Data. Build the Model.**