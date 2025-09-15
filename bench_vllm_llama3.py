import argparse
import os
import time
import pandas as pd
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def build_token_exact_prompt(tokenizer, target_tokens: int, seed: str = "The quick brown fox ") -> str:
    buf = []
    while True:
        buf.append(seed)
        ids = tokenizer.encode("".join(buf), add_special_tokens=False)
        if len(ids) >= target_tokens:
            break
    s = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True)
    assert len(tokenizer.encode(s, add_special_tokens=False)) == target_tokens
    return s


def run_once(llm: LLM, tokenizer, B: int, Lp: int, Lo: int, temperature: float = 0.0):
    prompts = [build_token_exact_prompt(tokenizer, Lp) for _ in range(B)]
    sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=Lo, stop=[], detokenize=True)
    t0 = time.perf_counter()
    first = {}
    done = {}
    per_req = []

    for out in llm.generate(prompts, sp, stream=True, use_tqdm=False):
        now = time.perf_counter()
        rid = out.request_id
        if rid not in first and out.outputs and len(out.outputs[0].token_ids) >= 1:
            first[rid] = now
        if out.finished:
            done[rid] = (
                now,
                len(out.prompt_token_ids or []),
                len(out.outputs[0].token_ids) if out.outputs else 0,
            )

    t1 = time.perf_counter()
    for rid, (ft, ptk, otk) in done.items():
        per_req.append(
            {
                "ttft_s": (first[rid] - t0) if rid in first else None,
                "e2e_s": (ft - t0),
                "prompt_tokens": ptk,
                "output_tokens": otk,
            }
        )
    total_p = sum(x["prompt_tokens"] or 0 for x in per_req)
    total_o = sum(x["output_tokens"] or 0 for x in per_req)
    dur = t1 - t0
    return per_req, {
        "tps_prefill": total_p / dur if dur > 0 else 0,
        "tps_decode": total_o / dur if dur > 0 else 0,
        "duration_s": dur,
    }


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
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
    )
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    Bs = [int(x) for x in args.B.split(",") if x]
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
                        e2es = [x["e2e_s"] for x in per_req]
                        q = lambda v, p: float(pd.Series(v).quantile(p)) if v else None
                        rows.append(
                            dict(
                                model=args.model,
                                tp=args.tp,
                                devices=args.devices,
                                gpu_mem_util=args.gpu_mem_util,
                                max_num_seqs=args.max_num_seqs,
                                max_model_len=args.max_model_len,
                                B=B,
                                Lp=Lp,
                                Lo=Lo,
                                repeat=r + 1,
                                ttft_p50=q(ttfts, 0.5),
                                ttft_p90=q(ttfts, 0.9),
                                ttft_p99=q(ttfts, 0.99),
                                e2e_p50=q(e2es, 0.5),
                                e2e_p90=q(e2es, 0.9),
                                e2e_p99=q(e2es, 0.99),
                                tps_prefill=agg["tps_prefill"],
                                tps_decode=agg["tps_decode"],
                                batch_duration_s=agg["duration_s"],
                                total_prompt_tokens=sum(x["prompt_tokens"] or 0 for x in per_req),
                                total_output_tokens=sum(x["output_tokens"] or 0 for x in per_req),
                            )
                        )
                    except Exception as e:  # noqa: BLE001
                        rows.append(
                            dict(
                                model=args.model,
                                tp=args.tp,
                                B=B,
                                Lp=Lp,
                                Lo=Lo,
                                repeat=r + 1,
                                error=str(e),
                            )
                        )
                        print(f"[WARN] B={B}, Lp={Lp}, Lo={Lo} failed: {e}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()

