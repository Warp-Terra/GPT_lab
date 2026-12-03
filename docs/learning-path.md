# 学习路径：架构优先，训练后置

这份文档明确当前阶段“学什么、不学什么”，避免把时间花在暂时不需要的训练细节上。

## 1. 当前重点：Transformer 架构

目标：能画出数据流、说清每个模块的作用和张量形状。

| 模块 | 重点 | 需要能回答 |
|---|---|---|
| M1 数据与 Tokenizer | 文本 → token id → batch | 为什么字符级？x/y 怎么错位？ |
| M2 Bigram 基线 | 最小语言模型 | [V,V] 表是什么？为什么它是 baseline？ |
| M3 单头因果自注意力 | Q/K/V、scaled dot-product、causal mask | 为什么除以 sqrt(d)？mask 为什么在 softmax 前？ |
| M4 Transformer Block | 多头、FFN、残差、LayerNorm、Pre-LN | 残差解决什么？Pre-LN 和 Post-LN 区别？ |
| M5 Mini-GPT | Embedding、位置编码、N 层 Block、LM Head、权重绑定 | 一个 token 如何变成 logits？参数量怎么算？ |
| M6 评估与生成 | temperature、perplexity、样例对比 | 生成和训练有什么不同？ |

每个模块的学习方式：

1. 先看架构图和形状流；
2. 再读代码；
3. 用测试固定关键不变量（形状、因果性、参数量）；
4. 需要时跑一个最小训练/生成，验证能工作；
5. 写文档总结“为什么这样设计”。

## 2. 训练：只作为工具

当前阶段只要求训练“能跑通”，不要求深入理论。

需要掌握的最小集合：

```text
get_batch → model(x, y) → loss → loss.backward() → optimizer.step()
```

只需要检查：

- loss 是否下降；
- 能否生成合法 token；
- checkpoint 能否保存/加载；
- 张量和 device 是否一致。

暂时不深入：

- AdamW 的动量、二阶矩、weight decay 数学细节；
- 学习率调度、warmup、cosine decay；
- 梯度裁剪的理论和调参；
- 初始化方法（Xavier、Kaiming 等）；
- 混合精度、分布式训练、梯度累积；
- 反向传播的链式法则推导；
- 超参数搜索、正则化、dropout 调参。

这些不是不重要，而是**当前学习目标是架构，不是训练研究**。以后可以单独开一个 “training track”。

## 3. 为什么先学架构

- Transformer 的结构决定了模型能表达什么；
- 训练细节更多是“如何优化”，可以先用默认配置跑通；
- 理解 attention、mask、残差、LayerNorm 后，再看训练技巧会更容易；
- 当前模型很小，默认训练配置足够看到 loss 下降和生成效果。

## 4. 执行原则

- 一个模块一个模块推进；
- 每个模块先讲结构和形状，再读代码；
- 训练只做必要的 smoke test，不做超参数实验；
- 遇到训练问题，只做最小排查，不展开理论；
- 想深入训练时，再单独安排主题。

## 5. 后续可选的 training track

等架构部分完成后，可以按主题补：

1. 交叉熵、logits、softmax 的数值细节；
2. 反向传播与计算图；
3. SGD / Adam / AdamW；
4. 学习率调度与 warmup；
5. 梯度裁剪、梯度消失/爆炸；
6. 初始化与归一化；
7. dropout、weight decay、正则化；
8. 混合精度、梯度累积、分布式训练；
9. 超参数搜索与实验设计。
