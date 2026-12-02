# 审计取证材料

本目录保存第七阶段审计中用于**确认上游真实参数**的配置文件。
它们直接决定了教学版的维度与比例，保留以便复核。

| 文件 | 来源 URL |
|---|---|
| `Qwen2.5-VL-3B-Instruct_config.json` | https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/raw/main/config.json |
| `Qwen3-VL-4B-Instruct_config.json` | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/raw/main/config.json |
| `Qwen3-VL-4B-Instruct_preprocessor_config.json` | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/raw/main/preprocessor_config.json |

另参考（未随仓库分发，避免引入第三方源码）：

- transformers v4.57.3 `modeling_qwen3_vl.py`：
  https://raw.githubusercontent.com/huggingface/transformers/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
  —— 其中 `Qwen3VLVisionMLP`、`Qwen3VLVisionPatchEmbed`、`Qwen3VLVisionPatchMerger`、
  `Qwen3VLVisionBlock`、`Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope`、
  `Qwen3VLModel.fast_pos_embed_interpolate` 是第七阶段修正的依据。

## 由这些文件确认的关键事实

### Qwen2.5-VL-3B（v1）
- text: hidden 2048, heads 16, kv 2, intermediate 11008, rope_theta 1e6
- vision: depth 32, hidden 1280, intermediate 3420, heads 16, `patch_size 14`,
  spatial_merge 2, temporal 2, hidden_act silu, `window_size 112`,
  `fullatt_block_indexes [7,15,23,31]`

### Qwen3-VL-4B（v2）
- text: hidden 2560, heads **32**, kv **8**, head_dim **128**, intermediate 9728,
  **attention_bias false**, rope_scaling `{mrope_interleaved: true, mrope_section: [24,20,20]}`,
  rope_theta **5000000**
- vision: depth 24, hidden 1024, intermediate **4096**, heads 16, `patch_size 16`,
  hidden_act **gelu_pytorch_tanh**, num_position_embeddings 2304,
  deepstack_visual_indexes [5,11,17]
- image processor: `Qwen2VLImageProcessorFast`（patch 排列同 Qwen2-VL 的 2×2 分组）
