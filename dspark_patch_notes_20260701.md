# DSpark 本地补丁说明

## 结论
本次验证基于以下两个原始 PR：
- vllm-project/vllm#46995：新增 DSpark speculative decoding 主线支持
- vllm-project/vllm-ascend#11125：将 DSpark 适配到 Ascend v0.21.0rc 分支

在原始 PR 基础上，针对 Ascend 8 卡、DeepSeek-V4-Flash-DSpark-W8A8 量化权重的实际启动与 completion 回归，又补了几处本地修复。补丁应用后，服务已完成以下验收：
- /health 返回 200
- /v1/models 正常返回 dspark-test
- /v1/completions 返回 200，真实生成成功

## 相比原始 PR 的额外修改
### 1. vllm 仓库额外改动
补丁文件：/home/scd/dspark/vllm-dspark-20260701.patch

主要是两类补充：
- 为非 CUDA 类平台补上 MHC 的 torch fallback，避免 tilelang 仅 CUDA 可用时在 Ascend 环境导入或执行异常。
- 在 spec decode 基类里补充分组日志，便于定位 draft attention layer 跨多个 KV cache group 的实际映射关系。

对应本地修改文件：
- vllm/model_executor/layers/mhc.py
- vllm/v1/spec_decode/llm_base_proposer.py

### 2. vllm-ascend 仓库额外改动
补丁文件：/home/scd/dspark/vllm-ascend-dspark-20260701.patch

这些改动是本次真正跑通所需的关键修复：
- 修正 DSpark draft 权重 remap 规则，按 target model 层数做 layer offset，解决 mtp.<i>.* 映射到错误 layer 的问题。
- 补齐量化权重的 remap，确保 quant config 里的 mtp.* 描述也能映射到 DSpark draft 实际参数名。
- 给 DSpark model 暴露 draft KV cache layer names，避免直接用“全量 attention 层减 target 层”的通用推断方式。
- 暂时把 precompute_and_store_context_kv 走稳定 no-op 路径，避免 Ascend 回移植版本缺失 fused context-KV 预计算实现时启动失败。
- 修正 self_attn、mlp、layernorm 等命名兼容，解决 DeepSeek-V4 DSpark 实际权重名与 Ascend backport 代码名不一致的问题。
- 放开“所有 draft layer 必须在同一个 KV cache group”这个假设，并为 DSpark 单独实现按 layer 解析 KV group 的 attention backend 初始化逻辑。
- 修正 merged draft 路由：dspark 必须和 dflash 一样走 first-pass build_model_inputs 路径，不能向 DSpark forward 传 hidden_states。
- 修正 dspark 返回值契约：它不应再按 tuple 模型分支处理，避免 completion 阶段出现 not enough values to unpack。

对应本地修改文件：
- vllm_ascend/models/deepseek_v4_dspark.py
- vllm_ascend/quantization/modelslim_config.py
- vllm_ascend/spec_decode/dspark/speculator.py
- vllm_ascend/spec_decode/llm_base_proposer.py

## 补丁应用方式
前提：本地代码已先合入或对齐原始 PR 的对应分支内容，再叠加下面两个本地补丁。

### 1. 应用 vllm 补丁
```bash
cd /vllm-workspace/vllm
git apply /home/scd/dspark/vllm-dspark-20260701.patch
```

### 2. 应用 vllm-ascend 补丁
```bash
cd /vllm-workspace/vllm-ascend
git apply /home/scd/dspark/vllm-ascend-dspark-20260701.patch
```

### 3. 建议的快速校验
```bash
cd /vllm-workspace/vllm
python -m py_compile vllm/model_executor/layers/mhc.py vllm/v1/spec_decode/llm_base_proposer.py

cd /vllm-workspace/vllm-ascend
python -m py_compile \
  vllm_ascend/models/deepseek_v4_dspark.py \
  vllm_ascend/quantization/modelslim_config.py \
  vllm_ascend/spec_decode/dspark/speculator.py \
  vllm_ascend/spec_decode/llm_base_proposer.py
```

## 启动方式
canonical 启动脚本：/home/scd/dspark/run_dspark_serve.sh
脚本快照：/home/scd/dspark/run_dspark_serve-20260701.sh
日志文件：/home/scd/dspark/dspark_serve.log

当前脚本固定使用：
- 模型权重：/data/tjl/quant/DeepSeek-V4-Flash-DSpark-W8A8
- 端口：8911
- served model name：dspark-test
- TP：8
- speculative method：dspark

启动命令：
```bash
/home/scd/dspark/run_dspark_serve.sh
```

## 验收步骤
### 1. 看服务是否 ready
```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8911/health
```
期望结果：200

### 2. 看模型列表是否正常
```bash
curl -s http://127.0.0.1:8911/v1/models
```
期望结果：返回 dspark-test

### 3. 做一次真实 completion 回归
```bash
curl -s http://127.0.0.1:8911/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dspark-test",
    "prompt": "Hello",
    "max_tokens": 16,
    "temperature": 0
  }'
```
期望结果：HTTP 200，且返回非空 text 字段。

## 归档文件
- /home/scd/dspark/vllm-dspark-20260701.patch
- /home/scd/dspark/vllm-ascend-dspark-20260701.patch
- /home/scd/dspark/run_dspark_serve.sh
- /home/scd/dspark/run_dspark_serve-20260701.sh

如需校验归档内容一致性，可使用：
```bash
sha256sum \
  /home/scd/dspark/vllm-dspark-20260701.patch \
  /home/scd/dspark/vllm-ascend-dspark-20260701.patch \
  /home/scd/dspark/run_dspark_serve-20260701.sh
```
