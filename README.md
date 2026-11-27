# llm-arch

手搓大模型架构图。用 draw.io（`.drawio`）逐层拆解主流模型的内部结构，把 Transformer 变体从论文里的公式，落成一张张能看清楚数据流、维度变化的图。

![Qwen3 Decoder 架构图](qwen3/Qwen3_Decoder.drawio.png)

## 目录结构

```
llm-arch/
├── qwen3/
│   ├── Qwen3_Decoder.drawio      # 源文件（draw.io 可编辑）
│   └── Qwen3_Decoder.drawio.png  # 导出预览图
└── deepseek/                      # 待补充：DeepSeek-V4 / R1
```

## 已完成的模型

### Qwen3 — Decoder 前向链路

`qwen3/Qwen3_Decoder.drawio` 画的是 Qwen3 单个 Decoder Layer 的完整前向传播，从 TokenID 一路到输出 logits：

- **Embedding**：TokenID → embedding 向量
- **Self-Attention（MHA 视角）**
  - `W_Q / W_K / W_V` 三组投影矩阵
  - RoPE 旋转位置编码
  - `QK^T` 打分 → 缩放 → Softmax → 与 `V` 加权
  - `CAT × 64`：多头拼接回完整维度
- **MLA / 低秩压缩提示**：`K' / V'` 用低秩（128 → 8）压缩 KV 缓存，`Q' × 64`
- **FFN / MoE**：路由概率标注（如 30% / 20% / 10%），对应 Qwen3 的 MoE 稀疏激活
- 残差连接与 `+` 汇合点、MASK 标注

## 计划中的模型

- **DeepSeek-V4**
- **DeepSeek-R1**

目录 `deepseek/` 已预留，后续按同样的规范补充 `.drawio` 源文件与导出 PNG。

## 使用方式

1. 用 [draw.io](https://app.diagrams.net/) 或 VS Code 的 Draw.io 插件打开 `.drawio` 源文件进行编辑。
2. 导出 PNG 作为预览图，与源文件同名同目录存放。
3. 每个模型一个子目录，源文件 + 预览图成对提交。

## 贡献规范

- 图内标注尽量带**维度 / shape**（如 `batch_size=3`、`embed_dim=hidden_size`、`head × 64`），方便对照论文与代码。
- 新增模型时，在子目录下建 `README` 小节说明该图覆盖的模块范围。
