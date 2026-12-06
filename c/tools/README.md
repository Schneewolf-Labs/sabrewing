# Tools

Model converters, deterministic tiny-model `transformers` oracle builders, kernel
verifiers, and benchmark harnesses. None of these are runtime dependencies of the
C engines.

Run them from `c/` (or via `make -C c <target>`).

## Inkling-2-Mini (star model)

- `convert_inkling2_int4.py`: convert `thinkingmachines/Inkling-2-Mini` (NVFP4+MXFP8)
  to planar `int4-g64` (default, 2-way compatible with upstream `colibri`), per-row
  `int4` (`--group 0`), or lossless `f32` (`--xbits 0`); includes `--selftest`.
- `make_tiny_inkling2_loop.py`: build tiny `Inkling2LoopForCausalLM` /
  `Inkling2ForCausalLM` (`--no-loop`) `transformers` oracles (`make inkling2-test`).
- `make_tiny_inkling2_nvfp4.py`: fabricate a realistic NVFP4+MXFP8 multimodal
  checkpoint + matching reference twins (`make inkling2-container`).
- `oracle-inkling2-loop-requirements.txt`: Python dependencies for the Inkling-2 oracles.

## Kernel & math verification

- `kernel_check.c`: verify quantized, BF16, VNNI, AVX2, and AVX-512 tiled GEMM /
  GEMV kernels against double-precision references (`make kernel-check`).
- `linattn_check.c`: standalone gated-delta-net linear-attention check (`make linattn-test`).
- `run_tests.py`: C and Python test suite runner (`make test`).

## Other model converters & oracles

- **Laguna-S-2.1**: `convert_laguna_int4.py`, `make_tiny_laguna.py`
- **Inkling (975B / Small)**: `convert_inkling_int4.py`, `make_tiny_inkling.py`, `make_tiny_lora.py`, `make_tiny_mtp.py`, `oracle-requirements.txt`
- **Qwen3.5-35B-A3B**: `convert_qwen35_int4.py`, `make_tiny_qwen35.py`, `gdn_ref.py`
- **GLM-5.3-Flash**: `convert_glm53_int4.py`, `make_tiny_glm53.py`, `make_tiny_glm53_fp8.py`
- **DeepSeek-V4-Flash**: `convert_deepseek_fp4.py`, `make_tiny_deepseek.py`, `make_tiny_dsv4_fp4.py`, `dsv4_ref.py`
- **GLM-5.2 / OLMoE (upstream)**: `convert_fp8_to_int4.py`, `download_glm52.py`, `make_glm_oracle.py`, `make_glm_bench_model.py`, `convert_olmoe.py`, `convert_olmoe_merged.py`, `make_olmoe_real_oracle.py`, `test_olmoe_real.py`, `iq3_pack.py`, `repair_mtp_int8.py`

## Benchmarking, diagnostics & codegen

- `bench_endpoints.py`: fair head-to-head HTTP endpoint benchmark harness (used for `docs/engine-comparison.md`)
- `benchmark_cuda_fixture.py`, `bench_ux.sh`, `eval_glm.py`, `fetch_benchmarks.py`, `quant_ablation.py`
- `efficiency.py`, `diag_harness.py`, `route_pairs.py`, `route_coupling_report.py`, `expert_atlas/`
- `gen_unicode.py`: tokenizer Unicode table generator

## Quick examples

```sh
cd c
make kernel-check ARCH=native
python3 tools/convert_inkling2_int4.py --selftest
python3 tools/convert_fp8_to_int4.py --selftest
```
