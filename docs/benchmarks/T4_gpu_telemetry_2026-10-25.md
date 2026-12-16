# T4 GPU telemetry, nights of 23/24 and 24/25 October 2026, with recommendations (MoE QLoRA training and inference)

Audience: the other HiveMind sessions. Source: `artifacts/experiments/T4_benchmark_queue_log.json` and `T4_benchmark_queue_ext_log.json` (per-job wall time, mean GPU utilisation) plus hourly/10-minute `nvidia-smi` readings taken by the monitoring session on 24 October (16:46Z to 21:44Z). Limit: the queues store only the MEAN utilisation and the sample count, not the samples, so no per-job utilisation, memory or power curve can be reconstructed. Nothing below is a per-job measurement unless stated.

## 1. Usage

| window | wall | mean GPU util | notes |
| :-- | --: | --: | :-- |
| queue 1, 23 Oct 20:50Z to 24 Oct 06:50Z | 10.0 h, 1200 samples (one per 30 s) | 64.3 % | the T4 was never idle: job wall times add up to 600 min |
| queue 2 (extension), 24 Oct 06:50Z to 15:50Z | 9.0 h, 676 samples | 74.5 % | E13/E14/E15/E16 |
| 24 Oct 16:46Z to 17:06Z (monitor) | | 95 to 100 % | Ollama llama-server 5.5 GB, then plus a llama.cpp llama-server 4.7 GB: 10.1 GB of 15.4 GB resident, 77 C, 64 to 65 W |
| 24 Oct 21:44Z (monitor) | | 97 % | one llama.cpp llama-server, 4.7 GB, 77 C, 67 W |
| 25 Oct (check at start of this analysis) | | 0 % | idle, 0 MiB, 50 C, 585 MHz, no throttle reason |

Time lost to failed or killed jobs in queue 1 (wall minutes): the three first E11 crashes 8.3, E10b killed by the lead 23.9, E10b amended 92.1 (finished, but invalid by its positive control), E13_granite1b 3.9, E13 m2proc 1.0 and 3.9, E13c 15.4, E13_granite1b_v2 killed at the deadline 41.1. Queue 2: E14_qwen0.5b 27.1 and E14_granite1b 68.1 ended with a non-zero exit code (the results were still analysable). About 190 of queue 1's 600 minutes (32 %) ran jobs that crashed, were killed or were invalid.

## 2. What the numbers suggest (evidence level in brackets)

1. Mean utilisation of 64 to 75 % over the queues, against 95 to 100 % for a single llama.cpp/Ollama server, means the experiments spent a quarter to a third of the time with the GPU waiting. Likely causes, none measured per job: CPU-side evaluation and sample loops, thread-hosted peers contending for the GIL, CPU-resident embedding tables (E11 7B and Gemma), tokenisation, model loading between cells. [inference from the means]
2. bf16 is slow on the T4 (sm_75 has no bf16 tensor cores): Gemma-4-E4B in bf16 took 51.9 min for E11 against 15.7 min for the 7B model in fp16, although Gemma has fewer parameters; E12 bf16 autocast on CPU took 5.3 h. [measured wall times, different workloads]
3. At 65 to 67 W the T4 is at its 70 W cap and 77 C: it is power-limited, not compute-starved. Boost clocks will sag under sustained load. [monitor readings; clocks and throttle reasons were not sampled under load]
4. Co-residency: the GWAYA-Lite stack holds 5 to 10 GB (two servers each holding weights and KV cache). That leaves 5 to 10 GB, below the 7.5 GB QLoRA cap used by E15 (peak reserved 4.47 GiB measured in E15). A retraining job and an inference server must not be scheduled at the same time without a lease. [monitor readings]
5. The Granite MoE runs: the registered fail-fast stopped the first run at 2.69 s/step; a rerun with `--experts-impl grouped_mm --no-grad-ckpt` finished the same three cells in 15.6 min. [two runs, not an A/B on identical work]

## 3. Recommendations

Telemetry first (cheap, unlocks everything else):
- Persist every NVML sample (utilisation, memory used, power, SM clock, temperature, `clocks_throttle_reasons`, process list) with a job tag to JSONL on the second disk, in `scripts/run_t4_benchmark_queue.py`. Today only the mean survives, so the next review cannot attribute idle time to a job.
- Log time per phase (load, train step, eval, sync) inside the E13/E15 runners so idle time can be assigned to CPU work.

MoE QLoRA training on a 16 GB T4:
- Use fp16 autocast with a GradScaler; do not use bf16 on this card. Keep the NF4 base with double quantisation and fp16 compute dtype.
- Prefer `grouped_mm` expert dispatch and switch gradient checkpointing off whenever the activations fit (as in the Granite rerun); turn it on only for the 3B model.
- Put LoRA on the attention projections and the shared/dense layers; freeze the router and keep expert FFN adapters to a few layers, otherwise optimizer and adapter memory scale with the number of experts. Log per-expert load every N steps (the E13 routing table already exists) and add the auxiliary load-balancing loss only if the load is skewed.
- Use a paged 8-bit AdamW, gradient accumulation and sequence packing to raise tokens per step; the 64-token micro-batches of the replay experiments are far below what keeps the T4 busy.
- Keep embeddings on the GPU when they fit; CPU-resident embedding tables (Gemma per-layer embeddings, the 1.09 GB Qwen-7B table) force host-device copies each step.
- Put thread-hosted swarm peers behind one shared model replica and batch their forward passes, or move to the two-process layout only where memory allows (4 x 4.56 GiB did not fit).
- Run one GPU job at a time under the `gpu_lease` mechanism, stop llama-server/Ollama (set `OLLAMA_KEEP_ALIVE=0` or unload) before a training lease, and checkpoint adapters to `/mnt/disks/disk-socrateai-local-1/hivemind_checkpoints` (see section 4 for disk space).

Inference (GWAYA-Lite and the MoE models):
- Run a single llama.cpp server with all layers offloaded, flash attention enabled (supported on sm_75 in llama.cpp), KV cache quantised to q8_0 and a context sized to the workload (E16: 7B Q4_K_M needs 5483 MiB at num_ctx 4096 and 6387 MiB at 8192). Two servers duplicate the CUDA context and KV cache; the 5.5 GB plus 4.7 GB observed buys no throughput.
- Keep the small-first ladder (1.5B, then 3B, then 7B) with only the active tier resident, as the deployed gateway already does (resident 1.6 GB after requests).
- Keep the FP8 KV default; E11 found no valid lattice gain (Gemma, Qwen-0.5B).
- Cap power draw is already binding; for interactive latency prefer fewer concurrent sequences over larger batches.

Process:
- Add a smoke step before every long job (E11 crashed three times after minutes of loading, E13 three more): a 60-second dry run of the final write/aggregate path.
- A positive control that cannot detect (E10b) should be checked on a 5-minute CPU-sized toy before it is given a 90-minute GPU slot.
