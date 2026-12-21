Ideas
=====

## Delivered Ideas (Now in Core)

* **Dynamic Shape Tracing & On-Device Execution**: Implemented via `src/ml_switcheroo/core/runtime_tracer.py`, `src/ml_switcheroo/core/ir_bridge/`, and `RuntimeAnnotationPass`, using the portable `zero-*`, `ml-switcheroo-ir` v0.0.11 (`SymExpr`, `Polynomial`, cumulative `ProvenGraph`), and `ml-switcheroo-compiler` v0.0.6 (`CanonicalOp`, `BackendAlgebraBundle`, `FrontendDialectContract`, `CheckedIso`) ecosystem to trace shapes, resolve lazy constructors, and compute `jvp`/`vjp`/`grad`/`jacobian` autodiff passes without requiring `torch.fx` or heavy host binaries.
* **External Snapshot Registry**: Implemented via `ml-ecosystem-snapshots` v0.0.10 (certified `ProvenSnapshot[FullyCertifiedSnapshotPhase]` Ghost Protocol v2 envelopes, SQLite FTS5 symbol indexing, and versioned wheel releases).
* **Type Inference & Algebraic Effect Engine**: Implemented via `SymbolTable` (`SYMBOL_TYPE_BOUNDED_LATTICE` in `src/ml_switcheroo/analysis/`), `SwitcherooDomainError` (`src/ml_switcheroo/errors.py`), and `CompileM` (`src/ml_switcheroo/core/monad.py`).

## Future Ideas & Explorations

### Benchmarking

Compare same architecture, precision, hyperparameters across different datasets and accelerators. Show performance from
each ML framework, in order to confidently—and with evidence—make haughty claims like:
> "ml-switcheroo speeds up ML by up to XXX%"

## Novel source/target frameworks

### Math for theorem provers

Translate neural network definitions and tensor equations to/from formal verification languages such as Lean 4 or Coq to formally prove shape invariants and numerical bounds.

## Mobile friendly doc

Show always-on-top selection of target, source framework
Show always-on-top selection of example
Show two tabs, source target
Activate target tab when "Translate" clicked
