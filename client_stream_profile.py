import argparse
import time
import pandas as pd
from openai import OpenAI


def make_prompt(tokens: int) -> str:
    return "The quick brown fox " * (tokens // 5 + 1)


def run_batch(client: OpenAI, B: int, Lp: int, Lo: int):
    prompts = [make_prompt(Lp) for _ in range(B)]
    req_ts = time.perf_counter()
    first = [None] * B
    done = [None] * B
    streams = []
    for i in range(B):
        streams.append(
            client.chat.completions.create(
                model="/path/to/Meta-Llama-3-8B-Instruct",
                messages=[{"role": "user", "content": prompts[i]}],
                max_tokens=Lo,
                temperature=0.0,
                stream=True,
            )
        )
    for i, s in enumerate(streams):
        for _ in s:
            if first[i] is None:
                first[i] = time.perf_counter()
        done[i] = time.perf_counter()
    ttfts = [first[i] - req_ts for i in range(B)]
    e2es = [done[i] - req_ts for i in range(B)]
    return {"ttft_p50": pd.Series(ttfts).median(), "e2e_p50": pd.Series(e2es).median()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--B", default="1,2,4,8,16")
    ap.add_argument("--Lp", default="128,512,2048,8192")
    ap.add_argument("--Lo", default="16,128,512")
    args = ap.parse_args()
    client = OpenAI(base_url=args.endpoint, api_key="EMPTY")
    Bs = [int(x) for x in args.B.split(",")]
    Lps = [int(x) for x in args.Lp.split(",")]
    Los = [int(x) for x in args.Lo.split(",")]
    rows = []
    for Lp in Lps:
        for Lo in Los:
            for B in Bs:
                r = run_batch(client, B, Lp, Lo)
                r.update(dict(B=B, Lp=Lp, Lo=Lo))
                rows.append(r)
                print(r)
    pd.DataFrame(rows).to_csv("results/serve_results.csv", index=False)


if __name__ == "__main__":
    main()

