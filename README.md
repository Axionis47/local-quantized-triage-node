# Local Quantized Triage Node

A platform team needs to identify sensitive requests before it sends any text outside the customer's network. The node screens a request on the local machine. It returns a routing decision and a reason. The caller owns any later routing operation.

## Why it matters now

Some AI deployments must process raw requests on customer hardware. The platform team needs to measure the time and quality of that screening step on the hardware it can use. This demo tests hold and release decisions on labeled synthetic inputs and exposes a separate path for measuring an AWQ model on a customer GPU. [Google Distributed Cloud on-premises inference](https://cloud.google.com/blog/products/ai-machine-learning/run-gemini-and-ai-on-prem-with-google-distributed-cloud)

## Run the laptop demo

Use Python 3.12. The command-line demo uses the standard library and a local fixture.

```sh
printf '%s\n' 'The test card is 4242 4242 4242 4242.' | python3 -m triage check
python3 -m triage benchmark --repetitions 3
```

The first command returns:

```json
{"route":"hold","reason":"recognized_identifier"}
```

The benchmark repeats eight labeled cases. The fixture run should report 24 samples, zero mismatches, and zero unsafe releases. Timing in fixture mode measures the local wrapper and fixture lookup.

To run the API and its tests, use:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn triage.bootstrap:create_live_app --factory --host 127.0.0.1 --port 8109 --no-access-log
```

Send a JSON object with a `text` field to `POST /triage`. The response contains a route and a reason. A hold means the caller keeps the request in the local environment. The node sends no requests to a cloud model.

## Follow a request

1. [The HTTP adapter](triage/adapters/http.py) validates the input and passes text to the screening use case.
2. [`ScreenRequest.run`](triage/application.py) checks for recognizable identifiers using [the domain rules](triage/domain.py).
3. For the other requests, [the selected classifier](triage/adapters/classifiers.py) returns a clear, sensitive, or uncertain result. Invalid results and unavailable services result in a hold.
4. The response contains the decision only. The request text and the model response stay out of the API response.

## Engineering decisions

Check common identifier formats before calling the model. The local tests give the fixture classifier a clear label for a test card and an SSN-shaped value. The identifier check still holds both requests. Treat a valid clear result as eligibility for a later policy decision. A classification error or an uncertain result keeps the request local.

## Adjacent use cases

A help desk could screen incident notes before it sends them to an external summarizer. Reuse local classification and the hold rule. Add labeled examples for the help desk's employee IDs, host names, and internal ticket fields.

## Run on the target GPU

On a disconnected Linux host, stage a compatible AWQ 8B checkpoint, its tokenizer, and vLLM dependencies on disk. Use one supported NVIDIA GPU. For example, a team can stage the Llama 3.1 8B Instruct AWQ checkpoint under its license. Bind the model server to loopback and disable request logging. [AWQ checkpoint](https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4), [vLLM serving quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/)

```sh
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
vllm serve /absolute/path/to/awq-8b --quantization awq --served-model-name triage-awq \
  --host 127.0.0.1 --port 8108 --disable-log-requests --max-model-len 8192
```

Measure cold startup from process launch to the first successful response from `http://127.0.0.1:8108/health`. In a second terminal, run the warm test:

```sh
TRIAGE_BACKEND=vllm python3 -m triage benchmark --repetitions 10
```

Record the model revision, GPU, concurrency, input sizes, cold startup, p50, p95, and mismatch count. Extend the labeled corpus with the customer's permitted test inputs before using the result for a deployment decision. Set `TRIAGE_BACKEND=vllm` on the API process to use the same classifier there.

## Verification

The local demo checks synthetic fixtures, identifier handling, and invalid model output. The vLLM adapter tests use a local HTTP contract fixture. The actual AWQ checkpoint, GPU timing, and detection quality on customer inputs require a separate run.

## Project record

The local implementation was first verified on December 3, 2026. The initial commit uses October 16, 2026 as a retrospective portfolio date.
