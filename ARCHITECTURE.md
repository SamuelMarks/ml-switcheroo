Architecture
============

**ml-switcheroo** is a deterministic, specification-driven **Universal Compiler** for Deep Learning. It translates and compiles computation between high-level frameworks (PyTorch, JAX/Flax NNX, Apple MLX, Keras 3, TensorFlow), intermediate representations (ML-Switcheroo IR, MLIR, StableHLO), visual formats (TikZ, HTML, LaTeX DSL), and low-level hardware assembly (NVIDIA SASS, AMD RDNA).

It solves the $O(N^2)$ interoperability problem by decoupling **Specification** (the Abstract Operation) from **Implementation** (the Dialect / Target API) using a **Hub-and-Spoke** architecture. Rather than writing ad-hoc translators for every pair of languages, every dialect maps to a central **Abstract Standard**.

---

## 🏗️ The Semantic Pivot Strategy & Dual-Path Routing

The core pipeline operates on a three-phase semantic pivot:

1. **Ingest (Source $\to$ Hub):** The system identifies framework operations, AST nodes, or machine instructions (e.g., `torch.permute`, `v_fmac_f32`, or `LDG.E.F32`) and maps them to an **Abstract Operation** (e.g., `permute_dims`, `Conv2d`, or `Linear`) using the source dialect's snapshot, ODL catalog, or instruction grammar.
2. **Pivot (Normalization & Optimization):** Arguments, shapes, layouts, and data types are normalized against the Abstract Standard. Graph-level passes (auto-sharding, SwiGLU/QKV fusion, topological diffing) optimize the computational graph.
3. **Project (Hub $\to$ Target):** The system generates the target representation—emitting clean high-level Python AST, visual diagrams, intermediate IR, or GPU machine kernels—applying DSL expansion, layout permutations, and plugin hooks.

The `ASTEngine` performs **Route Selection** based on the source and target representations:
* **Rewriter Pipeline (AST-to-AST):** Used for source-to-source translation between high-level Python frameworks (e.g., PyTorch to JAX/NNX). Operates on concrete syntax trees via LibCST.
* **Compiler Pipeline (Graph-to-Backend):** Used when the conversion involves hardware ISAs (NVIDIA SASS, AMD RDNA), visual DSLs (TikZ, HTML, LaTeX), distributed sharding annotations, or intermediate IR formats (`ir`, `mlir`, `stablehlo`).

---

## 🧩 1. The Knowledge Base (Hub & Spoke)

The dataset driving the compiler is partitioned into declarative specifications (The Hub) and dialect overlays (The Spokes).

```mermaid
graph TD
    %% --- STYLE DEFINITIONS ---
    classDef default font-family:'Google Sans Normal',color:#20344b,stroke:#20344b;
    classDef input fill:#ea4335,stroke:#20344b,stroke-width:2px,color:#ffffff,font-family:'Google Sans Medium',rx:5px;
    classDef build fill:#4285f4,stroke:#20344b,stroke-width:2px,color:#ffffff,font-family:'Google Sans Medium',rx:5px;
    classDef hub fill:#f9ab00,stroke:#20344b,stroke-width:2px,color:#20344b,font-family:'Google Sans Medium',rx:5px;
    classDef spoke fill:#ffd427,stroke:#f9ab00,stroke-width:2px,stroke-dasharray:5 5,color:#20344b,font-family:'Google Sans Medium',rx:5px;

    %% --- PHASE 1: DISCOVERY ---
    subgraph P1 [1. Ingestion Phase]
        direction TB
        STANDARDS("ODL YAML Definitions<br/>(ml_ecosystem_snapshots/odl/operations/*.yaml)"):::input
        HARDWARE_ISA("Hardware ISA Specs<br/>(nvidia_sass_isa / rdna_isa)"):::input
        CODE("Adapter Classes<br/>(frameworks/*.py)"):::input

        LOADER("Registry & File<br/>Loaders"):::build

        STANDARDS --> LOADER
        HARDWARE_ISA --> LOADER
        CODE --> LOADER
    end

    %% --- PHASE 2: STORAGE ---
    subgraph P2 [2. Semantics Manager]
        direction TB
        HUB[("<b>The Hub (ODL Catalog)</b><br/>ml_ecosystem_snapshots.odl<br/><i>3,290+ Abstract Operations</i>")]:::hub
        SPOKE[("<b>The Spokes (Variants)</b><br/>ml-ecosystem-snapshots & adapters<br/><i>Framework Implementations</i>")]:::spoke

        %% Internal Context Link
        SPOKE -.->|"Hydrates"| HUB
    end

    %% Flow P1 -> P2
    LOADER -->|"Populate"| HUB
    LOADER -->|"Populate"| SPOKE

    %% --- PHASE 3: VERIFICATION ---
    subgraph P3 [3. Verification Phase]
        direction TB
        TESTER("Fuzzer & CI BatchRunner"):::build
    end

    %% Flow P2 -> P3
    HUB -.->|"Read Constraints"| TESTER
    SPOKE -.->|"Read Variants"| TESTER
```

### The Hub: Operation Definition Language (ODL)

Defines **WHAT** an operation is. The Hub is loaded directly from the centralized Tier-1 ODL YAML specifications in `ml_ecosystem_snapshots.odl` (`operations/*.yaml`, `pending_standards.yaml`, and `quarantine.yaml`), validated against Tier-0 `ml_switcheroo_types.odl_schema` models with zero local JSON or YAML files in `src/`.

Operations are organized by `SemanticTier`:
* **`ARRAY_API`:** Pure mathematical array operations adhering to the Python Array API standard.
* **`NEURAL` / `LAYER` / `MODEL`:** Stateful layers, modules, and composite model blocks (`Linear`, `Conv2d`, `BatchNorm`, `Embedding`).
* **`NEURAL_OPS` / `ACTIVATION` / `INITIALIZER`:** Functional activations, parameter initializers, and neural primitives (`relu`, `gelu`, `scaled_dot_product_attention`).
* **`LOSS` / `METRIC`:** Loss functions and evaluation metrics (`cross_entropy`, `mse_loss`).
* **`OPTIMIZER` / `SCHEDULER`:** Optimization algorithms, update steps, and learning-rate schedules (`AdamW`, `SGD`).
* **`DATALOADER` / `UTIL` / `EXTRAS`:** Data pipelines, framework IO, checkpointing, and runtime utilities.

Hardware ISAs are modeled symmetrically via declarative instruction specifications:
* `src/ml_switcheroo/semantics/nvidia_sass_isa.yaml`: NVIDIA Ampere/Hopper instruction set architecture.
* `src/ml_switcheroo/semantics/rdna_isa.yaml`: AMD RDNA (GFX10/GFX11/GFX12/GFX12.5) instruction set architecture.

### The Spokes: Framework Overlays & Ghost Protocol

Defines **HOW** a specific dialect or framework implements the standard. Sourced from:
* **Live Framework Adapters:** In `src/ml_switcheroo/frameworks/*.py` (introspecting installed packages).
* **Ghost Framework Snapshots:** Sourced from `ml-ecosystem-snapshots`.

Each spoke specifies:
* **API Path:** E.g., `torch.abs`, `flax.nnx.Linear`, `mlx.core.matmul`.
* **Argument Mapping:** Parameter renaming, default overrides, and positional-to-keyword translation.
* **DSL Declarations:** Layout mapping rules, inline macros, type casting rules, and plugin hooks.

The **Ghost Protocol** decouples transpilation from local environments: `ml-switcheroo` can compile code targeting JAX, MLX, or hardware assembly without requiring those heavy frameworks to be installed on the host machine.

---

## ⚡ 2. The Execution Engine (`ASTEngine`)

The `ASTEngine` orchestrates conversion through either the **Rewriter Pipeline** or the **Compiler Pipeline**.

```mermaid
graph TD
    %% --- STYLE DEFINITIONS ---
    classDef default font-family:'Google Sans Normal',color:#20344b,stroke:#20344b;
    classDef artifact fill:#ffffff,stroke:#20344b,stroke-width:1px,color:#20344b,font-family:'Roboto Mono Normal',stroke-dasharray: 0;
    classDef process fill:#4285f4,stroke:#20344b,stroke-width:2px,color:#ffffff,font-family:'Google Sans Medium',rx:5px;
    classDef optimization fill:#ea4335,stroke:#20344b,stroke-width:2px,color:#ffffff,font-family:'Google Sans Medium',rx:5px;
    classDef kb fill:#f9ab00,stroke:#20344b,stroke-width:2px,color:#20344b,font-family:'Google Sans Medium',rx:5px;
    classDef plugin fill:#57caff,stroke:#20344b,stroke-width:2px,color:#20344b,font-family:'Google Sans Medium',rx:5px;
    classDef output fill:#34a853,stroke:#20344b,stroke-width:2px,color:#ffffff,font-family:'Google Sans Medium',rx:5px;

    SRC("Source Code / ASM"):::artifact

    subgraph ENGINE [AST Engine Dual-Path Pipeline]
        direction TB
        ROUTE{"Route Selection"}:::process

        %% --- REWRITER PATH ---
        subgraph REWRITER_ROUTE [Path A: High-Level Rewriter Pipeline]
            direction TB
            LIBCST("LibCST Parser & SourceLazyConcretizer"):::process
            SYMBOLS("Symbol Table & Purity Scanner"):::process
            PASS_STRUCT("1. StructuralPass"):::process
            PASS_MUT("2. FunctionalMutationPass"):::process
            PASS_API("3. ApiPass & Plugins"):::process
            PASS_AUX("4. AuxiliaryPass"):::process
            PASS_RT("5. RuntimeAnnotationPass"):::process
            FIXER("6. ImportFixer & Linter"):::process

            LIBCST --> SYMBOLS --> PASS_STRUCT --> PASS_MUT --> PASS_API --> PASS_AUX --> PASS_RT --> FIXER
        end

        %% --- COMPILER PATH ---
        subgraph COMPILER_ROUTE [Path B: Graph Compiler Pipeline]
            direction TB
            FRONTEND("Frontend / Lifter / CFG Analysis"):::process
            GRAPH[("LogicalGraph IR (ml-switcheroo-ir)")]:::kb
            SHARDING("Auto-Sharding Pass (LogicalMesh)"):::optimization
            FUSION("Topology Fusion & Multi-Pass Optimizer (-O0..-O3)"):::optimization
            DIFFER("Topological Diff Engine"):::optimization
            BACKEND("Compiler Backend (SASS / RDNA / WebGPU / WASM / IR / Visual)"):::process

            FRONTEND --> GRAPH --> SHARDING --> FUSION --> DIFFER --> BACKEND
        end

        ROUTE -->|"High-Level Python"| REWRITER_ROUTE
        ROUTE -->|"ISAs / IR / Visuals / Sharding"| COMPILER_ROUTE
    end

    KB_SERVER[("Semantics Manager")]:::kb
    KB_SERVER -.->|"ODL Lookups"| PASS_API
    KB_SERVER -.->|"ISA / Dialect Specs"| FRONTEND
    KB_SERVER -.->|"Backend Templates"| BACKEND

    TARGET_OUT("Target Code / ASM / IR"):::output

    SRC --> ROUTE
    FIXER --> TARGET_OUT
    BACKEND --> TARGET_OUT
```

### Path A: The High-Level Rewriter Pipeline

Used for source-to-source translation between high-level Python frameworks. When `--on-device` execution is enabled, `run_on_device_trace` and `SourceLazyConcretizer` first execute the model in a portable `zero-*` sandbox to concretize lazy constructors and loop trip counts. The pipeline then shares a mutable `RewriterContext` across five sequential CST passes followed by a post-processing refinement phase:

1. **`StructuralPass`:** Transforms class declarations and module architecture:
   * Replaces base classes (e.g., `nn.Module` $\to$ `nnx.Module` or `keras.Layer`).
   * Renames invocation methods (`forward` $\leftrightarrow$ `call` $\leftrightarrow$ `__call__`).
   * Injects lifecycle arguments (e.g., threading `rngs: nnx.Rngs` into `__init__`).
   * Strips lifecycle methods obsolete in the target (e.g., `.cuda()`, `.to()`, `.detach()`).
2. **`FunctionalMutationPass`:** Desugars imperative in-place operations into pure functional assignments:
   * Rewrites in-place augmentations (`x += y` $\to$ `x = x + y`).
   * Unrolls tensor indexed assignments (`x[idx] = val` $\to$ `x = x.at[idx].set(val)`).
   * Rewrites in-place methods (`x.relu_()` $\to$ `x = torch.relu(x)`).
3. **`ApiPass`:** The core semantic operator transformer:
   * Maps concrete framework calls to Abstract ODL IDs.
   * Performs argument renaming, reordering, and keyword-to-positional normalization.
   * Injects layout permutations (e.g., NCHW $\leftrightarrow$ NHWC) via `inject_permute_call`.
   * Dispatches to registered plugin hooks when structural mutations are required.
4. **`AuxiliaryPass`:** Rewrites secondary constructs:
   * Maps decorators (e.g., `@torch.no_grad()` $\to$ `@jax.jit` or context wraps).
   * Enforces control flow constraints (static loop unrolling, type-guard verification).
5. **`RuntimeAnnotationPass`:** Interweaves runtime-discovered metadata into the target CST:
   * Concretizes lazy constructor dimensions (`in_features`, `input_dims`), symbolic `reshape`/`view` shapes, and tensor creation calls (`zeros`, `ones`, `randn`).
   * Unrolls input-dependent `for i in range(x.shape[1]):` loops and optionally specializes dynamic branches (`specialize_dynamic_branches`).
   * Injects inline forward activation shape comments, backward gradient norm annotations, shape assertions (`inject_shape_assertions`), and synthesized target-framework VJP/backward functions (`emit_backward_code`).
6. **Refinement Phase (`ImportFixer` & `StructuralLinter`):**
   * Post-processes the AST to prune unused source imports (`import torch`).
   * Injects only necessary target imports (`import jax.numpy as jnp`, `from flax import nnx`).
   * Resolves alias conflicts and ensures structural hygiene.

### Path B: The Graph Compiler Pipeline

Used for hardware assembly lowering/lifting, intermediate representations, visual DSLs, distributed sharding, or `ml-switcheroo-compiler` targets:

1. **Frontend & Ingestion:**
   * **Python Frontend:** Ingests Python CST and constructs a canonical `LogicalGraph` (`ml_switcheroo_ir`) using semantic signatures.
   * **Hardware Lifters (`NvidiaSassLifter`, `RdnaLifter`):** Parses raw machine instruction streams into statement lists.
   * **CFG & Dominator Analysis:** Builds control-flow graphs and computes dominator trees to identify basic blocks, natural loops, and loop headers.
2. **Graph Optimization & Hydration Passes:**
   * **`hydrate_graph_with_runtime_trace`:** Enriches `LogicalGraph` nodes and edges with concrete forward shapes, memory byte strides, and loop bounds captured during on-device execution.
   * **`run_multi_pass_optimizer` (`compiler_passes.py`, `compiler_typeclasses.py`):** Runs `ml-switcheroo-compiler` v0.0.7 and `ml-switcheroo-ir` v0.0.12 middle-end passes (`ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`, Constant Folding, Common Subexpression Elimination, Dead Code Elimination, Algebraic Simplification, Operator Fusion, and Memory Planning) lifted into pure `Endo[LogicalGraph]`, phase-indexed `ConformedTypedPass` Kleisli arrows over `SwitcherooDomainError`, and `CompileM` computations across `--opt-level` (`O0`–`O3`), normalizing control-flow subgraphs and tensor attributes across `COMPILER_GRAPH_BOUNDARY_CODEC`.
   * **`ShardingInferencePass`:** Analyzes unannotated computational graphs and injects `LogicalMesh` and `PartitionSpec` annotations using column-parallel (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`), row-parallel (`o_proj`, `down_proj`), and data-parallel heuristics.
   * **`QKVFusionPass` / `QKVDefusionPass`:** Detects and fuses separate Q, K, V projection layers into a unified multi-head projection (or unpacks them).
   * **`SwiGLUFusionPass` / `SwiGLUDefusionPass`:** Detects separate `gate_proj` and `up_proj` pairs in LLM feed-forward layers and fuses them into a single `SwiGLU` operator.
   * **`VisionPatchEmbeddingFusionPass` / `VisionPatchEmbeddingDefusionPass`:** Restructures and lowers multi-dimensional patch embeddings for multimodal vision models.
   * **`GraphDiffer`:** Performs topological diffing between source and target graphs, producing structured `PatchAction` lists (`DeleteAction`, `ReplaceAction`).
3. **Compiler Backends:**
   * **Hardware Emitters:** `NvidiaSassBackend` and `RdnaBackend` synthesize macro streams into valid machine instruction code (interweaving concrete loop bounds and byte strides when hydrated).
   * **Bridged Compiler Backends (`CompilerGraphBackendAdapter`, `ConformedBackendWitness`, `BackendAlgebraBundle`):** Conforms `ml-switcheroo-compiler` v0.0.7 `BackendAlgebraBundle`, `CodeEmitterTypeclass`, `AOTCompilerTypeclass`, `CoreEagerTypeclass`, `CanonicalOp` ADT evaluation, `PyTreeNodeTypeclass`, `ScalarTangentElem` (`SCALAR_TANGENT_MONOID`), and wire `Codec`s over cumulative `ProvenGraph[FullyVerifiedPhase]` / `ProvenGraph[AcyclicAndSchemaPhase]` (`WebGPU` WGSL shaders, `WASM SIMD` WAT kernels, `WebGL`, `CUDA`, `ROCm`, `Metal`, `LLVM C++`, `ONNX`, `CuPy`, `Dask`, `Numba`, `DPNP`, `Sparse`, `Awkward`, `PyArrow Compute`, and `Pure Python`).
   * **Visual Backends:** Generates publication-ready `TikZ` diagrams, responsive `HTML` Grid CSS layouts, or `LaTeX` equations.
   * **Intermediate Representation Backends:** Serializes canonical JSON or Python CST graphs conforming to the `ml_switcheroo_ir` schema, or emits `MLIR` and `StableHLO` dialects.

---

## 🛠️ 3. Hardware Assembly Subsystem (SASS & RDNA)

The hardware subsystem provides a verified, bidirectional compilation and decompilation bridge between GPU assembly and high-level Python code, as well as direct cross-ISA translation.

```
       ┌───────────────────────────────┐
       │   High-Level Python / IR      │
       └──────────────┬────────────────┘
                      │
           Lowering   │   Lifting / Decompilation
        (CompilerBE)  │   (CFG + Dominators)
                      ▼
       ┌───────────────────────────────┐
       │     LogicalGraph (IR)         │
       └───────┬───────────────▲───────┘
               │               │
  NvidiaSassBE │  Cross-ISA    │ NvidiaSassLifter
   RdnaBackend │  Translation  │ RdnaLifter
               ▼               │
       ┌──────────────┐ ┌──────┴───────┐
       │ NVIDIA SASS  │◄┤   AMD RDNA   │
       │ (Ampere/Hop) │ │ (GFX10-12.5) │
       └──────────────┘ └──────────────┘
```

* **Control Flow Graph (CFG) Reconstruction:** The parser partitions raw assembly streams into basic blocks by tracking branch targets (`BRA`, `s_cbranch_scc1`), jump tables, and fallthrough edges.
* **Dominator Tree Analysis:** Computes immediate dominators and dominance frontiers. A back-edge to a dominating block identifies a natural loop (e.g., matrix-multiplication or convolutional accumulation kernels).
* **Cross-ISA Mapping:** Maps equivalent instruction semantics directly between hardware vendors:
  * `FFMA` (NVIDIA) $\longleftrightarrow$ `v_fmac_f32` (AMD RDNA)
  * `LDG.E.F32` (NVIDIA) $\longleftrightarrow$ `global_load_dword` (AMD RDNA)
  * `IADD3` (NVIDIA) $\longleftrightarrow$ `v_add_u32` (AMD RDNA)

---

## 🔌 4. Framework Adapters (Traits & Hierarchy)

Adapters in `src/ml_switcheroo/frameworks/` expose declarative **Traits** rather than hardcoding conversion rules.

### Structural Traits (`StructuralTraits`)

Controls high-level syntax, signature generation, and on-device runtime sandboxing:
* `module_base`: Target layer base class (`"flax.nnx.Module"`, `"keras.Layer"`).
* `forward_method`: Name of execution entrypoint (`"forward"`, `"call"`, `"__call__"`).
* `inject_magic_args`: Tuple of signature arguments to inject (e.g., `[("rngs", "nnx.Rngs")]`).
* `lifecycle_strip_methods`: Methods to strip on sight (e.g., `.cuda()`, `.detach()`).
* `zero_runtime_package` & `zero_module_aliases`: Maps the framework to its portable pure-Python/WASM `zero-*` runtime (`zero_torch`, `zero_jax`, `zero_flax`, `zero_mlx`, `zero_keras`, `zero_tensorflow`).
* `autodiff_strategy`, `shape_assertion_template`, & `lazy_layer_dim_arg_map`: Configures on-device gradient tracing and lazy layer dimension concretization.

### Plugin Traits (`PluginTraits`)

Controls activation of generic AST transformation plugins:
* `has_numpy_compatible_arrays`: Enables `.astype()` casting and tuple padding.
* `requires_explicit_rng`: Activates PRNG key splitting and key threading.
* `requires_functional_state`: Activates BatchNorm state container unwrapping.
* `supports_dynamic_shapes` & `supports_sharding`: Guides dynamic shape specialization and distributed sharding fusion passes.

### Intermediate Representation Adapter (`ir` / `ml_switcheroo_ir`)

The `IrAdapter` integrates the language-agnostic Intermediate Representation as a first-class framework citizen:
* **Source IR (`--source ir`):** Ingests serialized JSON graphs or Python scripts calling `ml_switcheroo_ir`, lifting them into `LogicalGraph` for compilation to any target.
* **Target IR (`--target ir`):** Compiles computational graphs from any source framework into canonical, deterministic JSON.
* **Intermediate Layer (`--intermediate ir`):** Orchestrates double-hop verification (`Source -> IR -> Target`) with strict topology and attribute validation.

---

## 🧠 5. DSL & Modular Plugin System

The compiler favors declarative logic in ODL definitions over procedural Python, falling back to registered plugins for complex structural mutations.

### Core Declarative DSL (in ODL Schema)

Common transformations are handled natively by the engine based on YAML directives:
* **Variadic Argument Packing:** `pack_to_tuple="axes"` converts `permute(x, 0, 1)` $\to$ `transpose(x, axes=(0, 1))`.
* **Layout Permutations:** `layout_map={"input": "NCHW->NHWC"}` injects dimension permutation calls.
* **Inline Macros:** `macro_template="{x} * sigmoid({x})"` expands composite ops inline.
* **Dispatch Rules:** `dispatch_rules` switches target APIs based on argument values at runtime (e.g., `mode="nearest"`).

### Modular AST Plugins (`src/ml_switcheroo/plugins/`)

Complex multi-node mutations are handled by 36 registered plugin hooks:

* **Distributed & Parallelism:**
  * `auto_fsdp_wrapper`: Injects Fully Sharded Data Parallel wrappers (graph-level mesh and partition sharding passes reside in `src/ml_switcheroo/core/compiler/sharding.py`).
* **State & Lifecycle:**
  * `rng_threading`: Manages JAX PRNG key splitting and propagation.
  * `state_container`: Converts buffers to framework containers (`nnx.BatchStat`, `nnx.Param`).
  * `state_flag_injection`: Injects training/eval mode flags into forward calls.
  * `device_allocator` & `device_checks`: Normalizes accelerator assignments (`torch.device` $\leftrightarrow$ JAX devices).
* **Tensor Layout & Packing:**
  * `attention_packing`: Restructures multi-head attention Q/K/V tensors.
  * `shape_packing`: Normalizes dynamic shapes and tuple-dimension wrapping.
  * `einsum`, `gather`, `scatter`, `padding`, `reshape`, `flatten`, `topk`, `in_top_k_plugin`, `batch_norm`, `casting`: Normalizes complex tensor indexing, top-k selection, normalization, dtype casting, and dimension operations.
* **Training, IO & Optimization:**
  * `optimizer_step`: Adapts optimizer update idioms across frameworks.
  * `schedulers` & `clipping`: Normalizes learning rate decay/warmup schedules and gradient clipping.
  * `loss_wrapper`: Rewrites loss function signatures and reductions.
  * `checkpoint_keys` & `io_handler`: Maps parameter state dict keys and save/load serialization calls.
* **Control Flow & Execution:**
  * `context_to_function_wrap`: Converts context managers (e.g., `torch.no_grad()`) to target equivalents.
  * `inplace_unroll`, `loop_unroll`, `static_unroll`: Converts imperative mutations and loops to static execution graphs.
  * `method_property`: Rewrites method-to-property idioms (e.g., `x.size()` $\to$ `x.shape`).
* **Framework-Specific Specializations:**
  * `mlx_optimizers`, `mlx_extras`: Apple MLX runtime optimizations.
  * `nnx_to_torch_params`: Bridges Flax NNX state dictionaries with PyTorch parameters.
  * `jax_decompose`: Decomposes complex composite ops into primitive JAX operations.
  * `keras_sequential`: Restructures Keras Sequential models into functional calls.
  * `tf_data_loader` & `data_loader`: Translates dataset and DataLoader iteration pipelines.

---

## 🔍 6. Grounding & Compliance Layer (`ml_ecosystem_snapshots` v0.0.11)

`ml-switcheroo` v0.0.7 integrates directly with Tier-0 `ml_switcheroo_types` v0.0.2, `ml_ecosystem_snapshots` v0.0.11, `ml_switcheroo_ir` v0.0.12, and `ml_switcheroo_compiler` v0.0.7 (cumulative `ProvenGraph` and `ProvenSnapshot` witnesses, `NonEmpty` applicative `Validation`, `SNAPSHOT_ENVELOPE_JSON_CODEC`, `GHOST_REF_JSON_CODEC`, and pure `Result[SwitcherooDomainError, ...]`) to prevent hallucinated operations, certify Ghost Protocol v2 snapshots (`EnvelopeValidPhase` → `EnvelopeAndHydratedPhase` → `DeterministicSnapshotPhase` → `FullyCertifiedSnapshotPhase`), validate signature parity, and model analytical memory constraints across both Python frameworks and low-level hardware targets.

### Snapshot Discovery & Resolution Hierarchy

1. **Environment Variables:** Custom directories configured via `$ML_SNAPSHOTS_PATH`, `$ML_ECOSYSTEM_SNAPSHOTS_DIR`, or `$ML_SWITCHEROO_SNAPSHOT_DIR`.
2. **Sibling Local Workspaces:** `../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/snapshots/` to enforce strict offline pre-commit validation.
3. **Bundled Package Resources:** Embedded snapshot resources loaded via Python's `importlib.resources`.
4. **User Cache:** Locally cached SQLite FTS5 index and discovered dumps in `~/.cache/ml_ecosystem_snapshots/`.

### Verification Sequence Flow

```mermaid
sequenceDiagram
    participant AST as ASTEngine / Rewriter
    participant GE as GroundingEngine
    participant FTS as SQLite FTS5 Index
    participant CS as Compliance Scorer
    AST->>GE: validate_python_call(target, api, args)
    GE->>FTS: lookup_symbol(target, api)
    FTS-->>GE: Symbol Signature & Constraints
    GE->>CS: score_compliance(ast, signature)
    CS-->>AST: GroundingReport(is_grounded, diagnostics)
```

---

## 🧬 7. Typeclass Matrix, Cumulative `ProvenGraph` Proofs, Contracts & `CompileM`

`ml-switcheroo` decomposes dialect capabilities, bidirectional `CheckedIso` bridges, IR invariants, dataflow lattices/semirings, and compiler effects into orthogonal algebraic structures backed by `ml_switcheroo_types` v0.0.2, `ml_ecosystem_snapshots` v0.0.11, `ml_switcheroo_ir` v0.0.12, and `ml_switcheroo_compiler` v0.0.7:

### Orthogonal Dialect Typeclass Matrix & `FrontendDialectContract` (`frameworks/typeclasses.py`, `frameworks/dialect_contracts.py`)

Rather than forcing non-executable dialects (TikZ, HTML, LaTeX, MLIR, StableHLO, RDNA, SASS) to implement dummy runtime stubs, each adapter exposes an immutable `DialectCapabilities` witness dictionary over independent static `Protocol`s, while executable tensor dialects (`torch`, `jax`, `flax_nnx`, `mlx`, `keras`, `tensorflow`, `numpy`, `paxml`) additionally provide lawful `FrontendDialectContract` records (`SpatialLayout`, `StateParadigm`, `tensor_iso: CheckedIso`, `dtype_codec`, `device_codec`, `functionalize_module`, `rng_discipline`) verified via `verify_frontend_dialect_laws` and `verify_dialect_conversion_commutativity`:

| Typeclass / Protocol | Core Members | Runtime Frameworks (`torch`, `jax`, `mlx`, `keras`, `tf`, `numpy`) | IR / ISA / Visual Dialects (`ir`, `mlir`, `stablehlo`, `rdna`, `sass`, `tikz`, `html`, `latex_dsl`) |
|:---|:---|:---:|:---:|
| **`DialectIdentity`** | `display_name`, `ui_priority`, `supported_tiers`, `inherits_from` | Required | Required |
| **`SemanticSpecProvider`** | `definitions`, `specifications`, `structural_traits`, `plugin_traits` | Required | Required |
| **`FrontendDialectContract`** | `spatial_layout`, `state_paradigm`, `tensor_iso`, `functionalize_module`, `rng_discipline` | Lawful Contract | `None` |
| **`PythonImportable`** | `import_alias`, `import_namespaces`, `declared_magic_args` | Optional Witness | `None` |
| **`ExplicitRng`** | `rng_seed_methods`, `get_rng_split_syntax` | Optional Witness (`jax`, `flax_nnx`) | `None` |
| **`DevicePlaceable`** | `get_device_syntax`, `get_device_check_syntax` | Optional Witness | `None` |
| **`Checkpointable`** | `get_weight_load_code`, `get_weight_save_code`, serialization helpers | Optional Witness | `None` |
| **`HarnessExecutable`** | `test_config`, `harness_imports`, `convert`, `get_to_numpy_code` | Optional Witness | `None` |
| **`Pretty[A]` / `Eq[A]` / `Ord[A]` / `RecursiveFold` / `EndoRewrite`** | `PRETTY_CST_NODE`, `PRETTY_MLIR_TYPE`, `ORD_SEMANTIC_TIER`, `MLIR_TYPE_RENDER_FOLD` | Lawful Witnesses | Lawful Witnesses |

### Cumulative `ProvenGraph[Phase]` & `CheckedIso` Bridges (`core/compiler/proven_pipeline.py`)

Graphs freeze into `FrozenLogicalGraph` snapshots and upgrade monotonically through cumulative covariant phantom phases over `IrDomainError` and `NonEmpty` applicative `Validation`, paired with lawful `CheckedIso[A, B]` roundtrip bijections (`CST <-> IR`, `Python/JSON IR <-> IR`, `MLIR <-> IR`, `ISA <-> IR`, `NCHW <-> NHWC`):

```text
LogicalGraph
  └─► prove_graph_acyclic(...)       ──► Result[GraphCycleDiagnosticError, ProvenGraph[AcyclicSortedPhase]]
        └─► validate_graph_schema(...)   ──► Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicAndSchemaPhase]]
              └─► validate_graph_sharding(...) ──► Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicSchemaShardingPhase]]
                    └─► validate_graph_grounding(...) ──► Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[FullyVerifiedPhase]]
```

### Sealed `SwitcherooDomainError`, `BoundedLattice`/`Semiring`/`Ring`, & `CompileM` (`errors.py`, `core/monad.py`)

* **Sealed `SwitcherooDomainError` Sum Type (`errors.py`):** Pure value ADT embedding all 8 `IrDomainError` variants (`IrDomainFault`), 11 `SnapshotDomainError` variants (`SnapshotDomainFault`), and 12 `CompilerDomainError` variants (`CompilerDomainFault`) alongside native syntax, semantic, capability, plugin, weight, ONNX, verification, CLI, and `BatchDomainFault(NonEmpty[...])` variants, projected to `MLSwitcherooError` subclasses strictly at outer CLI/Python boundaries (`to_switcheroo_exception`, `raise_switcheroo_boundary`).
* **Dataflow Lattices & Symbolic Rings (`analysis/`, `core/strategies.py`):** Static type inference (`SYMBOL_TYPE_BOUNDED_LATTICE`), CFG fixed-point/dominator dataflow (`BoundedLattice[StateT]`), and purity/effect taint analyses execute over algebraic lattices and monoids, while symbolic shapes unify via closed `SymExpr`, `Polynomial` (`POLYNOMIAL_SEMIRING`, `POLYNOMIAL_RING`), and `SymbolicSolver`.
* **Pure Compiler Monad (`CompileM[Env, T, SwitcherooDomainError]`):** Pipeline strategies, CST rewriters, importers, discovery, and CLI handlers compose via `kleisli_pipeline` inside `ReaderT Env (WriterT DiagnosticLog (Result SwitcherooDomainError))`, lifting upstream errors and `Validation[NonEmpty[E], A]` batches losslessly via `lift_ir_result`, `lift_snapshot_result`, `lift_compiler_result`, and `lift_validation_nonempty`.

---

## 🛡️ Pre-commit Hooks & Quality Invariants

The repository strictly enforces codebase-wide quality checks through `pre-commit`, `Makefile`, `tox`, and CI:

1. **100% Documentation Coverage**: `interrogate --fail-under=100`, `ruff` pydocstyle (`D`), and `scripts/check_docstrings.py` enforce that every `.py` and `.pyi` module, class (`Attributes:`), function, method, generator (`Yields:`), raising body (`Raises:`), and parameter (`Args:`) across `src/`, `scripts/`, `docs/`, `tests/`, and `typings/` is documented.
2. **100% Test Coverage**: `pytest-cov` (`--cov-branch --cov-fail-under=100`) and `scripts/check_function_coverage.py` enforce 100% line, branch, function, and module-scope coverage across `src/`, `scripts/`, and `docs/` with disk inventory cross-checking and zero `# pragma: no cover` exclusions.
3. **Zero-Loophole Strong Typing & Anti-Reflection (`mypy --strict` & `scripts/lint_typing.py`)**: Enforces zero `Any`, zero `object`, zero `Hashable`, zero `typing.cast`, zero `# type: ignore`, zero reflection builtins (`getattr`, `setattr`, `hasattr`, `delattr`, `vars`, `globals`, `locals`), zero reflection attributes (`.__dict__`, `.__mro__`), and zero direct dunder method calls across `src/`, `scripts/`, `docs/`, `tests/`, and `typings/`.
4. **Snapshot Grounding & ODL Validation**: `scripts/validate_snapshot_grounding.py --strict`, `scripts/validate_odl_json.py`, and `scripts/audit_against_snapshots.py --strict` verify that all operations in the Semantic Manager are grounded in certified `ml-ecosystem-snapshots` v0.0.11 envelopes.
5. **Architectural Guardrails**: `scripts/lint_architecture.py` bans hardcoded framework strings in core passes, cross-layer imports, `ImportError`/`find_spec` shims around core algebraic wheels, and `MLSwitcherooError` raises inside pure compiler/analysis modules; `scripts/check_python_loc.sh` enforces a 1,500-LOC limit per Python file.
