# Staying in step with colibrì

sabrewing is a hand-imported fork with its own history, so we don't merge from
upstream — we **vendor** specific files. The upstream engine and shared utilities
(`colibri.c`, tokenizer, CUDA/Metal backends, tiering, `coli`) are colibrì's, and
we want its fixes; the MoE-native runtime (`c/moe_*.h`) and sabrewing's engines
(`inkling2.c`, `laguna.c`, `inkling.c`, `qwen35.c`, `glm53.c`, `deepseek.c`) are ours.

## The three file classes

The authoritative file lists live in `tools/upstream-sync.sh`:

**VENDORED** — taken verbatim from upstream (`colibri/dev`), no local changes.
`c/colibri.c`, `c/olmoe.c`, `c/quant.h`, `c/sample.h`, `c/kv_persist.h`,
`c/telemetry.h`, `c/uring.h`, `c/json.h`, `c/tok.h`, `c/tok_unicode*.h` (except
`tok_unicode_o200k.h`), `c/compat.h`, `c/tier.h`, `c/grammar.h`, `c/schema_gbnf.h`,
`c/decode_batch.h`, `c/backend_cuda.*`, `c/backend_metal.*`, `c/backend_loader.c`,
`c/iobench.c`, `c/coli`, `c/doctor.py`, `c/resource_plan.py`, `c/setup.sh`,
`docs/ENVIRONMENT.md`, `docs/grammar-draft.md`, and upstream tests/tools.
`tools/upstream-sync.sh pull` adopts upstream's version.

**MERGED** — we changed them, usually with a matching upstream PR open:
`c/Makefile`, `c/openai_server.py` (multi-arch auto-detect, reasoning channels,
profiling), `c/st.h` (upstream renumbered dtype codes where `deepseek.c` reads
`I64=4`, so hardening fixes were cherry-picked), and `c/tests/test_openai_server.py`.
Sync only *reports* drift; you merge by hand. **When an upstream PR lands, move the
file to VENDORED and pull** — the divergence disappears. (`c/tok.h` followed this
path after o200k landed upstream as colibri PR #330.)

**OWNED** — sabrewing-only, sync never touches: `c/inkling2.c`, `c/laguna.c`,
`c/inkling.c`, `c/qwen35.c`, `c/glm53.c`, `c/deepseek.c`, `c/moe_*.h`,
`c/backend_cuda_laguna.*`, `c/backend_cuda_ink.*`, `c/lora.h`,
`c/tok_unicode_o200k.h`, `c/swing`, sabrewing converters and tiny-oracle builders
in `c/tools/`, `docs/` (except `ENVIRONMENT.md` and `grammar-draft.md`),
`README.md`, `CLAUDE.md`, `NOTICE`, `web/` (Vue), `.github/workflows/ci.yml`.

## Routine

```sh
tools/upstream-sync.sh check          # what drifted?
tools/upstream-sync.sh pull           # adopt upstream for VENDORED files
make -C c all test-c test-python      # rebuild + C/Python suites before committing
make -C c inkling2 kernel-check       # verify Inkling-2-Mini + shared kernels
tools/upstream-sync.sh diff c/tok.h   # inspect a MERGED file's drift
```

Do this on a branch and run the relevant oracles (`make -C c inkling2-test`,
`make -C c deepseek-ref`, and the tiny-inkling oracle) before merging — a vendored
change to `st.h` or `tok.h` can affect every engine.

## The virtuous loop

Improvements that belong upstream go upstream first (PRs #232, #312, #330, #331).
Once merged, sabrewing pulls them back through the VENDORED path. Net effect: the
shared substrate stays a single codebase with two front doors, and sabrewing
never carries a permanent private patch to a file colibrì also owns.
