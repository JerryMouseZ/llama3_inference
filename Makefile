.PHONY: env check calibrate prefill decode mixed tp nsys_prefill nsys_decode serve serve_client

# Set your model path here or export MODEL_PATH before running
MODEL?=$(MODEL_PATH)

env:
	uv venv
	. .venv/bin/activate && uv pip install "vllm>=0.5.0" "torch>=2.3" transformers pynvml psutil pandas openai

check:
	command -v nvidia-smi >/dev/null && nvidia-smi -L || echo "nvidia-smi not found"
	. .venv/bin/activate && python -c 'import sys;print("python:",sys.version)'

calibrate:
	bash scripts/run_calibrate.sh

prefill:
	bash scripts/run_prefill.sh

decode:
	bash scripts/run_decode.sh

mixed:
	bash scripts/run_mixed.sh

tp:
	bash scripts/run_tp_scaling.sh

nsys_prefill:
	nsys profile -o results/nsys_prefill --trace=cuda,nvtx,osrt --sample=none \
	 python bench_vllm_llama3.py --model $(MODEL) --tp 1 --devices 0 --B 16 --Lp 8192 --Lo 16 --repeats 1

nsys_decode:
	nsys profile -o results/nsys_decode --trace=cuda,nvtx,osrt --sample=none \
	 python bench_vllm_llama3.py --model $(MODEL) --tp 1 --devices 0 --B 16 --Lp 32 --Lo 2048 --repeats 1

serve:
	VLLM_NVTX_PROFILE=1 vllm serve $(MODEL) --tensor-parallel-size 4 --gpu-memory-utilization 0.90 --max-num-seqs 32 --max-model-len 16384 --port 8000 --metrics-port 8001

serve_client:
	python client_stream_profile.py --B 1,2,4,8,16 --Lp 128,512,2048,8192 --Lo 16,128,512

