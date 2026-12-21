ml-switcheroo 🔄🦘
==================

A Deterministic, Specification-Driven Transpiler for Deep Learning Frameworks.

## Interactive Demo

Try it right in your browser! The engine runs entirely client-side using WebAssembly.

```{switcheroo_demo}
```

```mermaid
%%{init: {'flowchart': {'rankSpacing': 50, 'nodeSpacing': 20, 'padding': 35}}}%%
flowchart TD

%% --- 1. Font & Node Styling (WCAG 2.1 AA >= 4.5:1 Contrast) ---

%% Level 0: Red (Representations) - 5.64:1
    classDef l0Node fill: #c5221f, stroke: #ff7daf, stroke-width: 2px, color: #ffffff, font-family: 'Roboto', sans-serif, font-size: 16px, rx: 5px, ry: 5px;

%% Level 1: Blue (Frameworks) - 5.38:1
    classDef l1Node fill: #1967d2, stroke: #57caff, stroke-width: 2px, color: #ffffff, font-family: 'Roboto', sans-serif, font-size: 16px, rx: 5px, ry: 5px;

%% Level 2: Green (Numerical) - 5.05:1
    classDef l2Node fill: #188038, stroke: #5cdb6d, stroke-width: 2px, color: #ffffff, font-family: 'Roboto', sans-serif, font-size: 16px, rx: 5px, ry: 5px;

%% Level 3: Yellow (Intermediate) - 9.35:1
    classDef l3Node fill: #f9ab00, stroke: #d98200, stroke-width: 2px, color: #1f1f1f, font-family: 'Roboto', sans-serif, font-size: 16px, rx: 5px, ry: 5px;

%% Level 4: Teal (Native & Web) - 6.57:1
    classDef l4Node fill: #00695c, stroke: #80cbc4, stroke-width: 2px, color: #ffffff, font-family: 'JetBrains Mono', monospace, font-size: 14px, rx: 3px, ry: 3px;

%% Level 5: Navy (Hardware ASM) - JetBrains Mono
    classDef asmNode fill: #20344b, stroke: #57caff, stroke-width: 2px, color: #ffffff, font-family: 'JetBrains Mono', monospace, font-size: 14px, rx: 2px, ry: 2px;

%% --- 2. Subgraph Styling ---
    classDef containerL0 fill: #ffffff, stroke: #c5221f, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;
    classDef containerL1 fill: #ffffff, stroke: #1967d2, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;
    classDef containerL2 fill: #ffffff, stroke: #188038, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;
    classDef containerL3 fill: #ffffff, stroke: #d98200, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;
    classDef containerL4 fill: #ffffff, stroke: #00695c, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;
    classDef containerHW fill: #ffffff, stroke: #20344b, stroke-width: 3px, color: #20344b, font-family: 'Roboto', sans-serif, font-size: 20px;

%% --- 3. Diagram Structure ---

    subgraph L0 [Level 0: Representations]
        direction LR
        HTML
        TikZ
        LaTeX
    end

    subgraph L1 [Level 1: High-Level]
        direction LR
        PyTorch
        MLX
        TensorFlow
        Keras
        FlaxNNX[Flax NNX]
        Pax
    end

    subgraph L2 [Level 2: Numeric only]
        direction LR
        JAX
        NumPy
    end

    subgraph L3 [Level 3: Standard IR]
        direction LR
        StableHLO[Stable HLO]
        MLIR
        IR[ML-Switcheroo IR]
    end

    subgraph LBottom [Level 4: Hardware ASM]
        direction LR
        NVIDIA_SASS[NVIDIA SASS]
        RDNA[AMD RDNA]
    end

%% --- 4. Connections ---
    TikZ ~~~ TensorFlow
    TensorFlow ~~~ JAX
    JAX ~~~ StableHLO
    StableHLO ~~~ NVIDIA_SASS

%% --- 5. Apply Styles ---
    class HTML,TikZ,LaTeX l0Node;
    class PyTorch,MLX,TensorFlow,Keras,FlaxNNX,Pax l1Node;
    class JAX,NumPy l2Node;
    class StableHLO,MLIR,IR l3Node;
    class NVIDIA_SASS,RDNA asmNode;
    class L0 containerL0;
    class L1 containerL1;
    class L2 containerL2;
    class L3 containerL3;
    class LBottom containerHW;
```

```{toctree}
:maxdepth: 2
:caption: Documentation

README
ARCHITECTURE
EXTENDING
EXTENDING_WITH_DSL
MAINTENANCE
INTERNALS
STATIC_ANALYSIS_LIMITS
IDEAS
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
ops/index
```

## Indices and tables

* {ref}`genindex`
* {ref}`modindex`
* {ref}`search`
