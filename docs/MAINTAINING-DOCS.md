# Maintaining these reference docs

`ENVIRONMENT.md`, `SETTINGS.md`, and the environment-variable table in
`docs/inkling2.md` are **extracted from source** and *will* drift as the code adds
knobs. This is the repeatable procedure to refresh them.

## Where the truth lives

| Doc | Source of truth | What to scan for |
|---|---|---|
| `docs/inkling2.md` (Environment variables) | `c/inkling2.c`, `c/moe_util.h` | every `getenv("...")` call |
| `docs/SETTINGS.md` | `c/swing`, `c/openai_server.py`, `c/coli` | subcommands + `add_parser(...)` / `add_argument(...)` |
| `docs/ENVIRONMENT.md` | **VENDORED** from `colibri/dev` (`c/colibri.c` + other upstream sources) | refreshed via `tools/upstream-sync.sh pull` — do not hand-edit locally |

Nothing else defines these. If a knob isn't at one of those call sites, it isn't real.

## Step 1 — extract the current state

```bash
HASH=$(git rev-parse --short HEAD); echo "documenting $HASH"

# Inkling-2-Mini environment variables:
git grep -n 'getenv("' -- c/inkling2.c c/moe_util.h

# CLI & gateway settings:
git grep -nE 'add_parser\(|add_argument\(' -- c/coli c/openai_server.py
```

## Step 2 — diff against what's documented

```bash
# Inkling-2-Mini vars in code vs docs/inkling2.md:
git grep -hoE 'getenv\("[A-Z0-9_]+"\)' -- c/inkling2.c c/moe_util.h \
  | sed -E 's/getenv\("(.*)"\)/\1/' | sort -u > /tmp/ink2_code_vars.txt
grep -oE '`(SNAP|SERVE|EXACT|SEED|INK2_[A-Z0-9_]+|OMP_[A-Z0-9_]+|MOE_[A-Z0-9_]+)`' docs/inkling2.md \
  | tr -d '`' | sort -u > /tmp/ink2_doc_vars.txt

comm -23 /tmp/ink2_code_vars.txt /tmp/ink2_doc_vars.txt   # in code, NOT documented
comm -13 /tmp/ink2_code_vars.txt /tmp/ink2_doc_vars.txt   # documented, NOT in code
```

## Step 3 — update the tables

Rules that keep it honest:
- **Defaults come from the ternary / argparse `default=`**, never from memory.
- **Effect comes from the code + inline comment only** — do not invent behavior.
- A variable with no CLI flag stays env-only; note it as such.
- Keep experimental/debug knobs clearly marked so nobody mistakes them for default behavior.
- For `docs/ENVIRONMENT.md`, pull upstream updates via `tools/upstream-sync.sh pull` instead of editing directly.

## Step 4 — verify

- Re-run the Step-2 diff — both `comm` outputs should be empty.
- Spot-check 3–5 defaults by eye against `git grep`.
- Bump the "Refreshed from `main @ <hash>`" line in `docs/SETTINGS.md`.

## Cadence

Refresh when: a release is cut, `git grep -c 'getenv(' c/inkling2.c` or
`c/openai_server.py` flags change, or someone reports an undocumented knob.
