# vLLM · Llama-3 推理 Profiling 开发文档（分阶段）

目标：系统化、可复现地分析 推理时间 ↔︎ batch size ↔︎ seq length 的关系，并拆分 prefill / decode 两阶段瓶颈。本文按阶段给出可直接执行的步骤、脚本与交付物清单。默认示例以 Meta-Llama-3-8B-Instruct 为例（更大模型仅需调整并行与参数）。

## 目录

- 阶段 0：准备与基准校验
- 阶段 1：工程结构与通用配置
- 阶段 2：上限校准（最大可行 Lᵖ / B）
- 阶段 3：Prefill 主导实验
- 阶段 4：Decode 主导实验
- 阶段 5：混合场景实验
- 阶段 6：多卡缩放（Tensor Parallel）
- 阶段 7：埋点与指标采集
- 阶段 8：数据汇总与可视化
- 阶段 9：结果解读与报告结构
- 阶段 10：常见问题与应对
- 附录 A：离线基准脚本（Python API）
- 附录 B：Serve 模式客户端与指标
- 附录 C：一键运行脚本与 Makefile

---

## 阶段 0：准备与基准校验

### 目的

- 确认环境、库版本、GPU 可见性、vLLM 能跑通（避免在 Profiling 中才遇到环境问题）。

### 建议独立环境

```bash
uv venv
uv pip install "vllm>=0.5.0" "torch>=2.3" transformers pynvml psutil pandas
```

### GPU 可见性

```bash
nvidia-smi
python - <<'PY'
import torch; print('CUDA:', torch.cuda.is_available(), 'num:', torch.cuda.device_count())
PY
```

### vLLM 基线输出（API 快测）

```python
from vllm import LLM, SamplingParams
m = "/data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct"  # 或你的本地权重路径
llm = LLM(model=m, tensor_parallel_size=1, gpu_memory_utilization=0.90, max_num_seqs=8)
outs = llm.generate(["hello"]*2, SamplingParams(max_tokens=16, temperature=0.0))
print(len(outs), "ok")
```

### 交付物

- 基线运行日志（确认无 OOM/初始化异常）
- 记录 GPU 型号、数量、显存；vLLM/torch 版本

---

## 阶段 1：工程结构与通用配置

### 建议目录结构

```text
llama3_profiler/
├─ bench_vllm_llama3.py      # 离线批量 & 直连 Python API（附录 A）
├─ client_stream_profile.py   # Serve 客户端 & 流式统计（附录 B）
├─ scripts/
│  ├─ run_calibrate.sh
│  ├─ run_prefill.sh
│  ├─ run_decode.sh
│  ├─ run_mixed.sh
│  ├─ run_tp_scaling.sh
│  └─ dmon_wrap.sh
├─ Makefile                   # 一键批量（附录 C）
├─ results/                   # 实验 CSV 输出目录
└─ plots/                     # 出图保存目录
```

### 环境变量（建议固定，保证可复现）

```bash
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=4,5,6,7
export OMP_NUM_THREADS=16      # 依机器调
export MKL_NUM_THREADS=16
export VLLM_NVTX_PROFILE=1     # 便于 Nsight 时间线标注
```

### 统一模型与采样配置（控制变量）

- 模型：`/data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct`（或本地路径）
- 精度：`dtype=auto`（BF16/FP16），必要时再开 `--kv-cache-dtype fp8` 对比
- 采样：`temperature=0.0`, `top_p=1.0`（确定性）
- 管控：`gpu_memory_utilization=0.90` 起步，`max_num_seqs`：8~32（避免预热 OOM）

---

## 阶段 2：上限校准（最大可行 Lᵖ / B）

### 目的

- 快速探明本机在当前 `tp`、`gpu_memory_utilization`、`max_num_seqs` 下的最大可行 prompt 长度与合理 batch 上限。

### 方法（离线脚本，见附录 A）

```bash
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 \
  --gpu-mem-util 0.90 --max-num-seqs 16 \
  --B 1,2,4,8,16 \
  --Lp 128,512,2048,8192,16384,32768 \
  --Lo 16 \
  --repeats 1 \
  --out results/calibrate_tp1.csv
```

### 记录

- 可行的最大 Lᵖ（每个 B 下是否稳定）
- 出现 OOM/明显掉速前的拐点（B 或 Lᵖ）

### 交付物

- `results/calibrate_tp1.csv`
- “最大可行组合清单”

---

## 阶段 3：Prefill 主导实验

### 目的

- 测 TTFT 与 prompt 吞吐对 B 与 Lᵖ 的敏感性（Lᵒ 取小值以弱化 decode）。

### 建议参数

- Lᵒ ∈ {1, 16}
- Lᵖ ∈ {512, 2k, 8k, 16k}（由阶段 2 结果决定）
- B ∈ {1,2,4,8,16,32}（不稳定组合排除）

### 示例

```bash
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 \
  --gpu-mem-util 0.90 --max-num-seqs 16 \
  --B 1,2,4,8,16 \
  --Lp 512,2048,8192,16384 \
  --Lo 1,16 \
  --repeats 3 \
  --out results/prefill_tp1.csv
```

### 交付物

- `prefill_tp1.csv`（含 p50/p90/p99 TTFT、prefill tokens/s）

---

## 阶段 4：Decode 主导实验

### 目的

- 测 TPOT / 输出吞吐与尾延迟在大生成长度下的变化（Lᵖ 取小值）。

### 建议参数

- Lᵖ ∈ {16, 32, 128}
- Lᵒ ∈ {128, 512, 2048}
- B ∈ {1,2,4,8,16,32}

### 示例

```bash
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 \
  --gpu-mem-util 0.90 --max-num-seqs 16 \
  --B 1,2,4,8,16 \
  --Lp 16,32,128 \
  --Lo 128,512,2048 \
  --repeats 3 \
  --out results/decode_tp1.csv
```

### 交付物

- `decode_tp1.csv`（含 p50/p90/p99 e2e、decode tokens/s）

---

## 阶段 5：混合场景实验

### 目的

- 接近真实业务组合，观察 prefill / decode 相互影响与掉速点。

### 示例组合

- Lᵖ=2048, Lᵒ=512
- Lᵖ=8192, Lᵒ=128

### 命令

```bash
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 \
  --gpu-mem-util 0.90 --max-num-seqs 16 \
  --B 1,2,4,8,16 \
  --Lp 2048,8192 \
  --Lo 128,512 \
  --repeats 3 \
  --out results/mixed_tp1.csv
```

### 交付物

- `mixed_tp1.csv` 与“谁是瓶颈”的初步结论

---

## 阶段 6：多卡缩放（Tensor Parallel）

### 目的

- 评估 `tp ∈ {1,2,4}` 对 prefill/decode 的扩展性差异。

### 示例（选一组中等工况）

```bash
# 以 4 卡为例，devices 自行调整
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 \
  --B 4,8,16 --Lp 2048 --Lo 512 --repeats 3 \
  --out results/tp1_mid.csv

python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 2 --devices 0,1 \
  --B 4,8,16 --Lp 2048 --Lo 512 --repeats 3 \
  --out results/tp2_mid.csv

python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 4 --devices 0,1,2,3 \
  --B 4,8,16 --Lp 2048 --Lo 512 --repeats 3 \
  --out results/tp4_mid.csv
```

### 交付物

- `tp*.csv` 与扩展性曲线（prefill 更易扩展，decode 受 KV/通信影响）

---

## 阶段 7：埋点与指标采集

### 7.1 vLLM /metrics（Serve 模式）

```bash
# 启动
vllm serve /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --max-model-len 16384 \
  --port 8000 --metrics-port 8001

# 抓取 Prometheus 文本
curl -s http://localhost:8001/metrics | tee results/vllm_metrics.txt
# 关注：
#   served_prompt_tokens_total
#   served_generated_tokens_total
#   scheduler_wait_time
#   running_requests
#   kv_cache_usage_bytes
```

### 7.2 轻量 GPU 侧采样（dmon）

```bash
# 1 秒粒度的利用率/显存等；脚本示例在 scripts/dmon_wrap.sh
nvidia-smi dmon -s pucvmt -d 1 -o TD -f results/dmon.csv &
DMON_PID=$!
# 运行你的实验...
# 收尾
kill $DMON_PID; wait $DMON_PID || true
```

### 7.3 Nsight Systems（时间线）

你环境曾遇到 `--capture-child-processes` 不识别，不要加该参数；保留 `VLLM_NVTX_PROFILE=1` 即可看到 NVTX 区段。

```bash
nsys profile -o results/nsys_prefill --trace=cuda,nvtx,osrt --sample=none \
  python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 --B 16 --Lp 8192 --Lo 16 --repeats 1

nsys profile -o results/nsys_decode --trace=cuda,nvtx,osrt --sample=none \
  python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp 1 --devices 0 --B 16 --Lp 32 --Lo 2048 --repeats 1
```

### 7.4 Nsight Compute（内核热点）

- Prefill：挑最长的 GEMM/Flash-Attn kernel
- Decode：挑 KV-Attn（带 cache）
- 关注：SM 利用、DRAM/L2 带宽、寄存器压力、kernel 启动开销

---

## 阶段 8：数据汇总与可视化

### 输出表头（来自离线脚本）

关键字段：`B, Lp, Lo, ttft_p50/p90/p99, e2e_p50/p90/p99, tps_prefill, tps_decode`

### 最小可视化（示例 Python）

```python
import pandas as pd, matplotlib.pyplot as plt

df = pd.read_csv("results/prefill_tp1.csv")
for Lp, g in df.groupby("Lp"):
    g = g.sort_values("B")
    plt.figure(); plt.plot(g["B"], g["ttft_p50"], marker="o")
    plt.title(f"TTFT p50 vs B (Lp={Lp})"); plt.xlabel("Batch size"); plt.ylabel("TTFT (s)")
    plt.grid(True); plt.savefig(f"plots/ttft_vs_b_Lp{Lp}.png"); plt.close()

dfd = pd.read_csv("results/decode_tp1.csv")
for Lo, g in dfd.groupby("Lo"):
    g = g.sort_values("B")
    plt.figure(); plt.plot(g["B"], g["tps_decode"], marker="o")
    plt.title(f"Decode tokens/s vs B (Lo={Lo})"); plt.xlabel("Batch size"); plt.ylabel("tokens/s")
    plt.grid(True); plt.savefig(f"plots/decode_tps_vs_b_Lo{Lo}.png"); plt.close()
```

### 交付物

- 三类核心图：
  - TTFT vs B（多条曲线：不同 Lᵖ）
  - Decode tokens/s vs B（多条曲线：不同 Lᵒ）
  - e2e p50/p99 vs B（尾延迟观察）

---

## 阶段 9：结果解读与报告结构

### 建议报告结构（Markdown/PPT 均可）

- 实验目的与设置（模型/精度/并行/版本/硬件）
- 上限校准（最大可行 Lᵖ/B，掉速点）
- Prefill 主导（TTFT 与 prompt 吞吐对 B/Lᵖ 的趋势，最佳 B）
- Decode 主导（输出吞吐与尾延迟对 B/Lᵒ 的趋势，平台区间）
- 混合场景（主瓶颈识别与阈值）
- 多卡缩放（prefill vs decode 的扩展性对比）
- Nsight 洞察（时间线空洞、内核热点、通信）
- 优化建议（参数、并行、KV-cache 精度、调度）
- 结论与后续计划（要点清单、待验证假设）

---

## 阶段 10：常见问题与应对

- 预热 OOM / “需要更大 KV 内存”
  - 降低 `max_num_seqs`（8/16）、`gpu_memory_utilization`（0.85）、或设 `max_model_len`（先 8k/16k）
- B 增大后吞吐下降
  - 典型：KV 压力、调度等待、kernel 短且多导致空洞；用 Nsight 查“空洞”和 kernel 串行
- TTFT 异常大
  - Prefill 饱和或排队；可升 `tp`、降 `max_num_seqs`、或（如版本支持）调大 `max_num_batched_tokens`
- 多卡扩展性有限
  - Prefill 往往更好；Decode 常被 KV 读放大与通信限制

---

## 附录 A：离线基准脚本（Python API）

说明：一次跑完 (B, Lᵖ, Lᵒ) 网格，输出 CSV；流式测 TTFT，统计 prefill/decode tokens/s。直接保存为 `bench_vllm_llama3.py`。

```python
# bench_vllm_llama3.py
import argparse, time, os
import pandas as pd
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def build_token_exact_prompt(tokenizer, target_tokens: int, seed="The quick brown fox "):
    buf = []
    while True:
        buf.append(seed)
        ids = tokenizer.encode("".join(buf), add_special_tokens=False)
        if len(ids) >= target_tokens: break
    s = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True)
    assert len(tokenizer.encode(s, add_special_tokens=False)) == target_tokens
    return s

def run_once(llm, tokenizer, B, Lp, Lo, temperature=0.0):
    prompts = [build_token_exact_prompt(tokenizer, Lp) for _ in range(B)]
    sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=Lo, stop=[], detokenize=True)
    t0 = time.perf_counter()
    first = {}; done = {}; per_req = []

    for out in llm.generate(prompts, sp, stream=True, use_tqdm=False):
        now = time.perf_counter()
        rid = out.request_id
        if rid not in first and out.outputs and len(out.outputs[0].token_ids) >= 1:
            first[rid] = now
        if out.finished:
            done[rid] = (now, len(out.prompt_token_ids or []), len(out.outputs[0].token_ids) if out.outputs else 0)

    t1 = time.perf_counter()
    for rid, (ft, ptk, otk) in done.items():
        per_req.append({"ttft_s": (first[rid]-t0) if rid in first else None,
                        "e2e_s": (ft-t0), "prompt_tokens": ptk, "output_tokens": otk})
    total_p = sum(x["prompt_tokens"] or 0 for x in per_req)
    total_o = sum(x["output_tokens"] or 0 for x in per_req)
    dur = (t1 - t0)
    return per_req, {"tps_prefill": total_p/dur if dur>0 else 0,
                     "tps_decode": total_o/dur if dur>0 else 0,
                     "duration_s": dur}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--devices", default="0")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--B", default="1,2,4,8,16,32")
    ap.add_argument("--Lp", default="128,512,2048,8192,16384,32768")
    ap.add_argument("--Lo", default="16,128,512,2048")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_mem_util,
              max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    Bs  = [int(x) for x in args.B.split(",") if x]
    Lps = [int(x) for x in args.Lp.split(",") if x]
    Los = [int(x) for x in args.Lo.split(",") if x]

    rows = []
    for Lp in Lps:
        for Lo in Los:
            for B in Bs:
                for r in range(args.repeats):
                    try:
                        per_req, agg = run_once(llm, tok, B, Lp, Lo)
                        ttfts = [x["ttft_s"] for x in per_req if x["ttft_s"] is not None]
                        e2es  = [x["e2e_s"] for x in per_req]
                        q = lambda v,p: float(pd.Series(v).quantile(p)) if v else None
                        rows.append(dict(
                            model=args.model, tp=args.tp, devices=args.devices,
                            gpu_mem_util=args.gpu_mem_util, max_num_seqs=args.max_num_seqs,
                            max_model_len=args.max_model_len,
                            B=B, Lp=Lp, Lo=Lo, repeat=r+1,
                            ttft_p50=q(ttfts,0.5), ttft_p90=q(ttfts,0.9), ttft_p99=q(ttfts,0.99),
                            e2e_p50=q(e2es,0.5),   e2e_p90=q(e2es,0.9),   e2e_p99=q(e2es,0.99),
                            tps_prefill=agg["tps_prefill"], tps_decode=agg["tps_decode"],
                            batch_duration_s=agg["duration_s"],
                            total_prompt_tokens=sum(x["prompt_tokens"] or 0 for x in per_req),
                            total_output_tokens=sum(x["output_tokens"] or 0 for x in per_req),
                        ))
                    except Exception as e:
                        rows.append(dict(model=args.model, tp=args.tp, B=B, Lp=Lp, Lo=Lo, repeat=r+1, error=str(e)))
                        print(f"[WARN] B={B}, Lp={Lp}, Lo={Lo} failed: {e}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
```

---

## 附录 B：Serve 模式客户端与指标

### 服务端

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_NVTX_PROFILE=1 \
vllm serve /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 --max-model-len 16384 \
  --port 8000 --metrics-port 8001
```

### 客户端（流式测 TTFT/e2e，保存 CSV）

保存为 `client_stream_profile.py`

```python
import argparse, time, pandas as pd
from openai import OpenAI

def make_prompt(tokens): return "The quick brown fox " * (tokens // 5 + 1)

def run_batch(client, B, Lp, Lo):
    prompts=[make_prompt(Lp) for _ in range(B)]
    req_ts=time.perf_counter()
    first=[None]*B; done=[None]*B; streams=[]
    for i in range(B):
        streams.append(client.chat.completions.create(
            model="/data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct",
            messages=[{"role":"user","content":prompts[i]}],
            max_tokens=Lo, temperature=0.0, stream=True))
    for i,s in enumerate(streams):
        for _ in s:
            if first[i] is None: first[i]=time.perf_counter()
        done[i]=time.perf_counter()
    ttfts=[first[i]-req_ts for i in range(B)]
    e2es=[done[i]-req_ts for i in range(B)]
    return dict(ttft_p50=pd.Series(ttfts).median(), e2e_p50=pd.Series(e2es).median())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--B", default="1,2,4,8,16")
    ap.add_argument("--Lp", default="128,512,2048,8192")
    ap.add_argument("--Lo", default="16,128,512")
    args=ap.parse_args()
    client=OpenAI(base_url=args.endpoint, api_key="EMPTY")
    Bs=[int(x) for x in args.B.split(",")]; Lps=[int(x) for x in args.Lp.split(",")]; Los=[int(x) for x in args.Lo.split(",")]
    rows=[]
    for Lp in Lps:
        for Lo in Los:
            for B in Bs:
                r=run_batch(client,B,Lp,Lo); r.update(dict(B=B,Lp=Lp,Lo=Lo)); rows.append(r); print(r)
    pd.DataFrame(rows).to_csv("results/serve_results.csv", index=False)
if __name__=="__main__": main()
```

### 抓指标

```bash
curl -s http://localhost:8001/metrics | tee results/vllm_metrics.txt
```

---

## 附录 C：一键运行脚本与 Makefile

### `scripts/run_prefill.sh`（示例）

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
python bench_vllm_llama3.py \
  --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
  --tp ${TP:-1} --devices ${DEVICES:-0} \
  --gpu-mem-util 0.90 --max-num-seqs 16 \
  --B 1,2,4,8,16 --Lp 512,2048,8192,16384 --Lo 1,16 \
  --repeats 3 --out results/prefill_tp${TP:-1}.csv
```

### `scripts/dmon_wrap.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
nvidia-smi dmon -s pucvmt -d 1 -o TD -f results/dmon.csv &
DMON_PID=$!
"$@"; RC=$?
kill $DMON_PID || true; wait $DMON_PID || true
exit $RC
```

### Makefile

```makefile
.PHONY: calibrate prefill decode mixed tp nsys_prefill nsys_decode serve serve_client

calibrate:
	python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 1 --devices 0 --gpu-mem-util 0.90 --max-num-seqs 16 \
	 --B 1,2,4,8,16 --Lp 128,512,2048,8192,16384,32768 --Lo 16 --repeats 1 \
	 --out results/calibrate_tp1.csv

prefill:
	bash scripts/run_prefill.sh

decode:
	python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 1 --devices 0 --gpu-mem-util 0.90 --max-num-seqs 16 \
	 --B 1,2,4,8,16 --Lp 16,32,128 --Lo 128,512,2048 --repeats 3 \
	 --out results/decode_tp1.csv

mixed:
	python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 1 --devices 0 --gpu-mem-util 0.90 --max-num-seqs 16 \
	 --B 1,2,4,8,16 --Lp 2048,8192 --Lo 128,512 --repeats 3 \
	 --out results/mixed_tp1.csv

tp:
	$(MAKE) decode
	python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 2 --devices 0,1 --B 4,8,16 --Lp 2048 --Lo 512 --repeats 3 \
	 --out results/tp2_mid.csv
	python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 4 --devices 0,1,2,3 --B 4,8,16 --Lp 2048 --Lo 512 --repeats 3 \
	 --out results/tp4_mid.csv

nsys_prefill:
	nsys profile -o results/nsys_prefill --trace=cuda,nvtx,osrt --sample=none \
	 python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 1 --devices 0 --B 16 --Lp 8192 --Lo 16 --repeats 1

nsys_decode:
	nsys profile -o results/nsys_decode --trace=cuda,nvtx,osrt --sample=none \
	 python bench_vllm_llama3.py --model /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tp 1 --devices 0 --B 16 --Lp 32 --Lo 2048 --repeats 1

serve:
	VLLM_NVTX_PROFILE=1 vllm serve /data/labshare/Param/llama/llama3/Meta-Llama-3-8B-Instruct \
	 --tensor-parallel-size 4 --gpu-memory-utilization 0.90 --max-num-seqs 32 \
	 --max-model-len 16384 --port 8000 --metrics-port 8001

serve_client:
	python client_stream_profile.py --B 1,2,4,8,16 --Lp 128,512,2048,8192 --Lo 16,128,512
```

### 使用说明（最短路径）

- 上限校准：`make calibrate`
- Prefill/Decode 核心实验：`make prefill && make decode`
- 混合场景：`make mixed`
- 多卡缩放：`make tp`
- Nsight：`make nsys_prefill && make nsys_decode`
- Serve + 指标：`make serve`（另终端跑 `make serve_client`）
