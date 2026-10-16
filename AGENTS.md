# Local Quantized Triage Node

Build an offline PII screening and triage service using a locally staged AWQ-quantized 8B model on one customer-owned GPU.

- Load the model and tokenizer from disk. Keep raw input local and make routing decisions explicit. Hold requests when the classifier is unavailable or its output is invalid.
- Provide a deterministic fixture backend for tests without a GPU. Use a labeled corpus with synthetic PII to measure decisions and false negatives.
- Benchmark cold startup and warm p50 and p95 latency on the target GPU. Record the model, GPU, batch size, and input size with results.

## Required architecture

Use hexagonal architecture (ports and adapters). Keep the routing rules in the domain. The application coordinates classification. Adapters implement external I/O.

Keep classification results and routing policy in the core. Define a local inference port with an AWQ runtime adapter and a fixture adapter. Keep device selection and model loading in the composition entry point and runtime adapter.

## Test data

Build a labeled synthetic corpus of short requests and longer messages with test payment numbers, fake identities, benign identifiers that resemble PII, and ambiguous cases. Use fixed-length generated requests to benchmark throughput and latency separately from classification quality. [vLLM serving benchmarks](https://docs.vllm.ai/en/latest/benchmarking/cli/)

## Repository demos

Use synthetic fixtures. Keep credentials, customer data, and model weights out of version control. Record test results separately from measurements on the target GPU.
