Maintenance
===========

![Coverage Status](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)
![Doc Coverage: 100%](https://img.shields.io/badge/doc%20coverage-100%25-brightgreen.svg)

**ml-switcheroo** is a deterministic, specification-driven universal compiler. Its intelligence relies on a distributed **Knowledge Base** separating *Abstract Operation Specifications* (The Hub) from *Framework & Hardware Implementations* (The Spokes).

Maintenance primarily involves synchronizing this knowledge base with upstream framework releases, hardware instruction sets, and grounded snapshot datasets with zero hallucinated APIs.

This guide covers the full compiler lifecycle: **Authoring & Ingestion**, **Quarantine Triage**, **Snapshot Auditing**, **Variant Parity**, **Automated Verification & Repair**, and **Documentation**.

---

## 🔄 The Maintenance Lifecycle

Data flows from authoritative sources (live libraries, ground-truth framework snapshots, hardware ISA manuals) into discrete ODL definitions, through quarantine triage and signature hydration, and finally into verified catalogs and regression suites.

```mermaid
graph TD
    %% --- STYLE DEFINITIONS ---
    classDef default font-family:'Google Sans Normal',color:#20344b,stroke:#20344b;
    classDef external fill:#ea4335,stroke:#20344b,color:#ffffff,rx:5px,font-family:'Google Sans Medium';
    classDef hub fill:#f9ab00,stroke:#20344b,color:#20344b,rx:5px,font-family:'Google Sans Medium';
    classDef spoke fill:#ffd427,stroke:#f9ab00,stroke-dasharray:5,5,color:#20344b,rx:5px,font-family:'Google Sans Medium';
    classDef action fill:#4285f4,stroke:#20344b,color:#ffffff,rx:5px,font-family:'Google Sans Medium';

    subgraph Sources ["1. Ground-Truth Sources"]
        direction TB
        SNAPSHOTS("Framework Snapshots<br/>(ml-ecosystem-snapshots)"):::external
        HARDWARE("Hardware ISAs<br/>(NVIDIA SASS / AMD RDNA)"):::external
        STANDARDS("Array API & ONNX Specs"):::external
    end

    subgraph Curation ["2. Authoring & Curation"]
        SUGGEST("suggest / define / schema"):::action
        LLM_LOOP("suggest_gen_llm_loop.sh"):::action
        DRAIN("drain_quarantine.py"):::action
        HYDRATE("hydrate_odl_signatures.py"):::action
        PARITY("expand_variant_parity.py"):::action
    end

    subgraph Storage ["3. Knowledge Base"]
        direction TB
        QUARANTINE[("quarantine.yaml<br/><i>Triage Buffer</i>")]:::spoke
        ODL_YAMLS[("semantics/odl/*.yaml<br/><i>3,290+ Discrete Ops</i>")]:::hub
        CATALOG[("semantics/odl.json<br/><i>Compiled Hub Catalog</i>")]:::hub
        ISA_SPECS[("nvidia_sass_isa / rdna_isa<br/><i>Hardware Schemas</i>")]:::spoke
    end

    subgraph Verify ["4. Audit & Verification"]
        AUDIT("audit_against_snapshots.py"):::action
        CI("CI Fuzzer & SemanticsBisector<br/>(ml_switcheroo ci --repair)"):::action
        TESTS("gen-tests<br/>(Physical Test Generation)"):::action
    end

    SNAPSHOTS --> DRAIN
    SNAPSHOTS --> HYDRATE
    SNAPSHOTS --> PARITY
    HARDWARE --> PARITY
    STANDARDS --> SUGGEST

    SUGGEST --> ODL_YAMLS
    LLM_LOOP --> ODL_YAMLS
    QUARANTINE --> DRAIN
    DRAIN --> ODL_YAMLS
    ODL_YAMLS --> CATALOG

    CATALOG --> AUDIT
    SNAPSHOTS --> AUDIT
    CATALOG --> CI
    CI --> TESTS
```

---

## 🛠️ Phase 1: Operation Authoring & Compilation (The Hub)

Operations are authored as atomic YAML files conforming to the **Operation Definition Language (ODL)** schema.

### 1. Exporting Schema

Export the official `OperationDef` JSON Schema to validate YAML/JSON files during authoring or configure LLM generation constraints:

```bash
ml_switcheroo schema > odl_schema.json
```

### 2. Suggesting Unmapped APIs

Generate structured prompts populated with introspection metadata for unmapped functions:

```bash
# Generate prompt for a single API
ml_switcheroo suggest 'torch.nn.functional.scaled_dot_product_attention' > prompt.md

# Batch-suggest entire namespaces to an output directory
ml_switcheroo suggest 'torch.nn.functional' --out-dir ./suggestions/ --batch-size 20
```

### 3. Automated LLM Generation Loop

Use `scripts/suggest_gen_llm_loop.sh` to run iterative suggestion and definition loops across unmapped framework modules:

```bash
./scripts/suggest_gen_llm_loop.sh
```

### 4. Injecting & Compiling Definitions

Inject the new definition into `src/ml_switcheroo/semantics/odl/` and compile the unified catalog:

```bash
# 1. Inject a validated ODL definition
ml_switcheroo define new_op.yaml

# 2. Compile discrete YAML files into odl.json and validate roundtrips
python3 scripts/compile_odl_catalog.py

# 3. Verify odl.json schema validity
python3 scripts/validate_odl_json.py
```

---

## 🧪 Phase 2: Quarantine Triage & Signature Hydration

To prevent broken or ambiguous definitions from corrupting compilation, unverified operations reside in `src/ml_switcheroo/semantics/quarantine.yaml`.

### Draining Quarantine

`scripts/drain_quarantine.py` audits quarantined operators against ground-truth framework snapshots, extracting convertible operators into discrete ODL YAML files and purging non-convertible artifacts:

```bash
python3 scripts/drain_quarantine.py
```

### Hydrating Signatures

`scripts/hydrate_odl_signatures.py` inspects ground-truth snapshots to extract parameter kinds, positional/keyword boundaries, default values, and variadics, hydrating the canonical `std_args` across all ODL definitions:

```bash
python3 scripts/hydrate_odl_signatures.py
```

### Expanding Variant Parity

`scripts/expand_variant_parity.py` audits operation definitions across the 6 core targets (PyTorch, JAX, MLX, Keras 3, AMD RDNA, NVIDIA SASS) and automatically fills missing variant edges using snapshot symbols and canonical ISA ALU macros:

```bash
python3 scripts/expand_variant_parity.py
```

---

## 🛡️ Phase 3: Ground-Truth Snapshot Auditing

`ml-switcheroo` enforces a strict **Zero-Hallucination** policy: no API or argument mapping may exist in the Knowledge Base unless verified against live framework snapshots.

### Auditing Framework Mappings

```bash
# Audit all ODL definitions and adapters against extracted snapshots
python3 scripts/audit_against_snapshots.py

# Generate markdown and JSON compliance reports
python3 scripts/audit_against_snapshots.py --report-md audit_report.md --report-json audit_report.json
```

### Upgrading Core Ecosystem Wheels (`ml-ecosystem-snapshots`, `ml-switcheroo-ir`, `ml-switcheroo-compiler`)

When new versioned wheels are released under `SamuelMarks/ml-ecosystem-snapshots` (currently `v0.0.10`), `SamuelMarks/ml-switcheroo-ir` (currently `v0.0.11`), or `SamuelMarks/ml-switcheroo-compiler` (currently `v0.0.6`):
1. Update the wheel URLs in `requirements.txt`:
   ```text
   ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/vX.Y.Z/ml_switcheroo_ir-X.Y.Z-py3-none-any.whl
   ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/vX.Y.Z/ml_switcheroo_compiler-X.Y.Z-py3-none-any.whl
   ml_ecosystem_snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/vX.Y.Z/ml_ecosystem_snapshots-X.Y.Z-py3-none-any.whl
   ```
   and in `[tool.uv]` `override-dependencies` in `pyproject.toml`:
   ```toml
   [tool.uv]
   override-dependencies = [
       "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/vX.Y.Z/ml_switcheroo_ir-X.Y.Z-py3-none-any.whl",
       "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/vX.Y.Z/ml_switcheroo_compiler-X.Y.Z-py3-none-any.whl",
       "ml_ecosystem_snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/vX.Y.Z/ml_ecosystem_snapshots-X.Y.Z-py3-none-any.whl",
   ]
   ```
2. Synchronize the environment, refresh bundled WASM documentation wheels (`docs/_static/wheels.json`), and rebuild the local SQLite FTS5 symbol index cache (`uv.lock` is intentionally gitignored):
   ```bash
   uv sync --all-extras
   uv run ml-ecosystem-snapshots index --rebuild
   uv run python scripts/build_docs.py
   ```
3. Run the strict snapshot grounding and catalog audit suites:
   ```bash
   uv run python scripts/validate_snapshot_grounding.py --strict
   uv run python scripts/audit_against_snapshots.py --strict
   ```
4. Run `make check` to verify strict typing (`mypy --strict`, `lint_typing.py`), architectural boundaries (`lint_architecture.py`), 100% docstring coverage (`interrogate`, `check_docstrings.py`), and 100% line, branch, function, and module test coverage (`pytest-cov`, `check_function_coverage.py`).


### Auditing IR Dialects (MLIR & StableHLO)

Verify that intermediate representation emitters adhere strictly to upstream dialect specifications:

```bash
# Audit MLIR dialect coverage
python3 scripts/audit_mlir_spec.py

# Audit StableHLO dialect coverage
python3 scripts/audit_stablehlo_spec.py
```

---

## ✅ Phase 4: Verification & Automated Repair (CI Loop)

We validate the mathematical equivalence of conversions across live frameworks using hypothesis-driven property tests.

### Running Verification & Auto-Repair

When numerical tolerances differ across backends (e.g., float32 precision differences between PyTorch and JAX on certain GPU/CPU kernels), the CI tool can automatically bisect and relax tolerances:

```bash
# 1. Run validation suite and output report
ml_switcheroo ci --json-report verified_ops.json

# 2. Run CI with automated tolerance bisection (SemanticsBisector) and update README
ml_switcheroo ci --repair --update-readme
```

### Physical Test Generation

Generate physical Python test files to freeze verification suites for CI runners without requiring dynamic test harness generation:

```bash
ml_switcheroo gen-tests --out tests/generated/test_tier_a_math.py
```

### Verified Ingestion Pipeline

Verify that an entire model script can be ingested, analyzed, and lowered through the compiler without errors:

```bash
ml_switcheroo verified-pipeline ./models/resnet.py
```

---

## 🔧 Phase 5: Scaffolding, Harvesting & Documentation

### Scaffolding New Frameworks

Scaffold initial mapping templates for new or emerging libraries based on exported namespace introspection:

```bash
ml_switcheroo scaffold tinygrad
```

### Semantic Harvesting

Extract verified argument pivot rules and mappings directly from manual test cases:

```bash
ml_switcheroo harvest tests/test_custom_add.py
```

### Generating Migration Guides

Generate high-level Markdown documentation comparing API structures between frameworks:

```bash
ml_switcheroo gen-docs --source torch --target jax --out ./MIGRATION_GUIDE.md
```

---

## 📚 Documentation & Web Demo

The project documentation (Sphinx) includes a client-side WebAssembly (WASM) demo powered by Pyodide.

### Time-Travel Interactive UI

The demo includes a "Time-Travel" stepping interface implemented via WASM. This allows users to inspect exactly how the AST evolves pass-by-pass during the translation of their ML code, offering complete transparency into the translation pipeline without spinning up an environment.

### Building Docs & Wheel

The documentation build script automatically packages the current source into a `.whl` and injects it into the static site assets:

```bash
python3 scripts/build_docs.py
```

---

## 🗃️ Glossary of Knowledge Base Artifacts

| Artifact Path | Classification | Role & Purpose | Maintenance Tool |
| :--- | :--- | :--- | :--- |
| `src/ml_switcheroo/semantics/odl/*.yaml` | **Hub (ODL)** | Discrete, human-readable YAML specifications for 3,290 abstract operations. | `ml_switcheroo define`, `drain_quarantine.py` |
| `src/ml_switcheroo/semantics/odl.json` | **Hub (Catalog)** | Compiled, deterministic JSON database of all operations used at runtime. | `scripts/compile_odl_catalog.py` |
| `src/ml_switcheroo/semantics/quarantine.yaml` (`& .json`) | **Triage Buffer** | Staging ground for non-standard, ambiguous, or unverified operations. | `scripts/drain_quarantine.py` |
| `src/ml_switcheroo/semantics/nvidia_sass_isa.yaml` (`& .json`) | **Hardware Spec** | Declarative instruction set architecture schema for NVIDIA SASS (Ampere/Hopper). | `scripts/expand_variant_parity.py` |
| `src/ml_switcheroo/semantics/rdna_isa.yaml` (`& .json`) | **Hardware Spec** | Declarative instruction set architecture schema for AMD RDNA (GFX10/GFX11/GFX12/GFX12.5). | `scripts/expand_variant_parity.py` |
| `src/ml_switcheroo/semantics/schema.yaml` | **Schema** | Formal YAML schema for `SemanticsFile` validation (`ml_switcheroo schema` exports the `OperationDef` JSON Schema). | `ml_switcheroo schema` |
| `ml-ecosystem-snapshots` (`v0.0.10` Ghost Envelopes) | **Ghost Snapshot** | Certified Ghost Protocol v2 `ProvenSnapshot[FullyCertifiedSnapshotPhase]` envelopes (overrideable via `$ML_SNAPSHOTS_PATH`, `$ML_ECOSYSTEM_SNAPSHOTS_DIR`, or `$ML_SWITCHEROO_SNAPSHOT_DIR`). | `scripts/validate_snapshot_grounding.py`, `scripts/audit_against_snapshots.py` |

---

## 🛠️ Complete Developer Maintenance Scripts Reference

The `scripts/` directory provides essential automation tools for auditing, catalog compilation, signature hydration, and CI validation:

| Script Name | Purpose & Workflow | Typical Execution Command |
| :--- | :--- | :--- |
| `audit_against_snapshots.py` | Validates that all operation variants in `odl.json` strictly match ground-truth API signatures without hallucinated arguments. | `python scripts/audit_against_snapshots.py --strict` |
| `audit_jsons.py` | Audits and normalizes ODL YAML definitions and quarantine JSON artifacts (`std_args` and `variants` structure). | `python scripts/audit_jsons.py` |
| `audit_mlir_spec.py` | Audits MLIR dialect implementations against official LLVM/MLIR TableGen ODS specifications. | `python scripts/audit_mlir_spec.py` |
| `audit_stablehlo_spec.py` | Audits StableHLO dialect implementations against official OpenXLA TableGen specifications. | `python scripts/audit_stablehlo_spec.py` |
| `parse_td.py` | Parses LLVM/MLIR `.td` TableGen operation definitions into JSON inventories for dialect spec auditing. | `python scripts/parse_td.py` |
| `bootstrap.sh` | End-to-end shell script to audit dependencies, import upstream specs, run consensus, and hydrate snapshots. | `bash scripts/bootstrap.sh` |
| `compile_odl_catalog.py` | Compiles discrete ODL YAML definitions in `src/ml_switcheroo/semantics/odl/` into `odl.json` (or verifies sync with `--verify-only`). | `python scripts/compile_odl_catalog.py --verify-only` |
| `validate_odl_json.py` | Validates compiled `odl.json` against strict Pydantic models (`extra="forbid"`). | `python scripts/validate_odl_json.py` |
| `drain_quarantine.py` | Triages and graduates verified operations from `quarantine.yaml` into discrete `odl/*.yaml` files. | `python scripts/drain_quarantine.py` |
| `hydrate_odl_signatures.py` | Hydrates parameter names and default values into ODL YAML files using live library or snapshot introspection. | `python scripts/hydrate_odl_signatures.py --in-place` |
| `expand_variant_parity.py` | Discovers missing framework counterparts across high-level frameworks and hardware ISAs. | `python scripts/expand_variant_parity.py` |
| `ensure_ops.py` | Asserts that required operational primitives exist in the catalog across all supported tiers. | `python scripts/ensure_ops.py` |
| `checkoff_ops.py` | Marks completed operator items (`[x]`) in markdown checklist plans. | `python scripts/checkoff_ops.py --plan-file TODO_PLAN.md` |
| `lint_typing.py` | AST-based static typing and anti-reflection linter scanning `.py` and `.pyi` files to ban `Any`, `object`, `Hashable`, `cast`, `# type: ignore`, `# pragma: no cover`, reflection builtins/attrs, and direct dunder calls. | `python scripts/lint_typing.py src scripts docs tests typings` |
| `lint_architecture.py` | AST-based architectural boundary linter banning hardcoded framework literals in core/plugins, cross-layer imports, unauthorized `sys` mutations, `ImportError`/`find_spec` shims around core algebraic wheels, and `MLSwitcherooError` raises in pure compiler/analysis modules. | `python scripts/lint_architecture.py src scripts` |
| `prevent_hardcoded_frameworks.sh` | Shell entrypoint wrapper delegating directly to `scripts/lint_architecture.py`. | `bash scripts/prevent_hardcoded_frameworks.sh src scripts` |
| `check_python_loc.sh` | Enforces the "Data over Code" mandate by failing if any Python file exceeds 1,500 lines of code. | `bash scripts/check_python_loc.sh src/**/*.py` |
| `check_docstrings.py` | Enforces 100% Google-style docstring coverage (`Args:`, `Returns:`, `Yields:`, `Raises:`, `Attributes:`) across `.py` and `.pyi` files. | `python scripts/check_docstrings.py src scripts docs tests typings` |
| `check_function_coverage.py` | Verifies 100% statement, branch, per-function, and module-scope test coverage across `src/`, `scripts/`, and `docs/` with disk inventory cross-checking. | `python scripts/check_function_coverage.py` |
| `suggest_gen_llm_loop.sh` | Automates iterative LLM prompting, schema validation, and file creation for bulk-mapping namespaces. | `bash scripts/suggest_gen_llm_loop.sh torch.linalg` |
| `build_docs.py` | Builds Sphinx documentation, bundling `ml-switcheroo`, `ml-switcheroo-ir`, `ml-ecosystem-snapshots`, `ml-switcheroo-compiler`, and `zero-*` wheels for the interactive WASM demo. | `python scripts/build_docs.py` |
| `test_wasm_ghost.py` | Verifies that `SemanticsManager` loads YAML/JSON snapshots in WASM Ghost Mode without importing heavy ML packages (`torch`, `jax`, `tensorflow`, `mlx`). | `python scripts/test_wasm_ghost.py` |
| `check_snapshot_regressions.py` | Diffs framework snapshots or live isolated extracts, identifies API removals/deprecations, and outputs markdown changelogs. | `python scripts/check_snapshot_regressions.py --older snap_old.json --newer snap_new.json --fail-on-breaking` |
| `validate_snapshot_grounding.py` | Verifies applicatively that all semantic operations and framework variants are grounded in `ml-ecosystem-snapshots` `v0.0.10`. | `python scripts/validate_snapshot_grounding.py --strict` |

---

## 🛡️ Pre-commit Hooks & Quality Invariants

The repository strictly enforces codebase-wide quality checks through `pre-commit`, `Makefile`, `tox`, and CI:

1. **100% Documentation Coverage**: `interrogate --fail-under=100`, `ruff` pydocstyle (`D`), and `scripts/check_docstrings.py` enforce that every `.py` and `.pyi` module, class (`Attributes:`), function, method, generator (`Yields:`), raising body (`Raises:`), and parameter (`Args:`) across `src/`, `scripts/`, `docs/`, `tests/`, and `typings/` is documented.
2. **100% Test Coverage**: `pytest-cov` (`--cov-branch --cov-fail-under=100`) and `scripts/check_function_coverage.py` enforce 100% line, branch, function, and module-scope coverage across `src/`, `scripts/`, and `docs/` with disk inventory cross-checking and zero `# pragma: no cover` exclusions.
3. **Zero-Loophole Strong Typing & Anti-Reflection (`mypy --strict` & `scripts/lint_typing.py`)**: Enforces zero `Any`, zero `object`, zero `Hashable`, zero `typing.cast`, zero `# type: ignore`, zero reflection builtins (`getattr`, `setattr`, `hasattr`, `delattr`, `vars`, `globals`, `locals`), zero reflection attributes (`.__dict__`, `.__mro__`), and zero direct dunder method calls across `src/`, `scripts/`, `docs/`, `tests/`, and `typings/`, alongside strict `pydantic.BaseModel` (`extra="forbid"`) schemas.
4. **Snapshot Grounding & ODL Validation**: `scripts/validate_snapshot_grounding.py --strict`, `scripts/validate_odl_json.py`, `scripts/compile_odl_catalog.py --verify-only`, and `scripts/audit_against_snapshots.py --strict` verify that all operations in the Semantic Manager are grounded in certified `ml-ecosystem-snapshots` `v0.0.10` envelopes.
5. **Architectural Guardrails**: `scripts/lint_architecture.py` bans hardcoded framework strings in core/plugins, cross-layer imports, `ImportError`/`find_spec` shims around core algebraic wheels, and `MLSwitcherooError` raises inside pure compiler/analysis modules; `scripts/check_python_loc.sh` enforces a 1,500-LOC ceiling per Python file.
