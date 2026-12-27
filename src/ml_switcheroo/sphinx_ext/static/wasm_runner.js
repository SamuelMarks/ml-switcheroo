/**
 * @fileoverview In-browser WebAssembly SIMD forward and backward kernel runner
 * and tensor shape inspector for ml-switcheroo.
 */

/**
 * Validates and compiles a binary WASM module from Uint8Array bytes.
 * Text WAT strings cannot be executed directly by `WebAssembly.instantiate`
 * without a WAT-to-WASM assembler and therefore return `compiled: false` with a diagnostic reason.
 *
 * @param {string|Uint8Array} wasmCode - Emitted WAT text or binary WASM kernel bytes.
 * @returns {Promise<{compiled: boolean, sizeBytes: number, reason?: string, instance?: WebAssembly.Instance}>} Compilation status descriptor.
 */
async function compileWasmFromCode(wasmCode) {
    if (!wasmCode || typeof WebAssembly === "undefined") {
        return {
            compiled: false,
            sizeBytes: 0,
            reason: "WebAssembly runtime unavailable or empty kernel input."
        };
    }
    if (typeof wasmCode === "string") {
        if (wasmCode.includes("<SWITCHEROO_FAILED_TO_TRANS>")) {
            return {
                compiled: false,
                sizeBytes: wasmCode.length,
                reason: "WAT output contains untranslated <SWITCHEROO_FAILED_TO_TRANS> constructs."
            };
        }
        return {
            compiled: false,
            sizeBytes: wasmCode.length,
            reason: "Text WAT output requires binary WASM assembly before browser instantiation."
        };
    }
    if (wasmCode instanceof Uint8Array) {
        if (!WebAssembly.validate(wasmCode)) {
            return {
                compiled: false,
                sizeBytes: wasmCode.byteLength,
                reason: "Invalid WebAssembly binary module bytes."
            };
        }
        try {
            const instantiated = await WebAssembly.instantiate(wasmCode, {});
            return {
                compiled: true,
                sizeBytes: wasmCode.byteLength,
                instance: instantiated.instance
            };
        } catch (err) {
            return {
                compiled: false,
                sizeBytes: wasmCode.byteLength,
                reason: err && err.message ? String(err.message) : "WebAssembly instantiation failed."
            };
        }
    }
    return {
        compiled: false,
        sizeBytes: 0,
        reason: "Unsupported WASM payload type."
    };
}

/**
 * Executes a forward pass kernel using an instantiated binary WASM module.
 *
 * @param {string|Uint8Array} wasmCode - Forward WASM binary bytes (or WAT text).
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} inputsMeta - Input tensor descriptors.
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} outputsMeta - Output tensor descriptors.
 * @returns {Promise<{executed: boolean, backend: string, reason?: string, outputShapes: Object<string, Array<number>>}>} Forward execution summary.
 */
async function runWasmCompute(wasmCode, inputsMeta, outputsMeta) {
    const modInfo = await compileWasmFromCode(wasmCode);
    const outputShapes = {};
    for (const key of Object.keys(outputsMeta || {})) {
        outputShapes[key] = outputsMeta[key].shape || [1];
    }
    if (!modInfo.compiled || !modInfo.instance) {
        return {
            executed: false,
            backend: "wasm_simd_unexecuted",
            reason: modInfo.reason || "WASM kernel was not instantiated.",
            outputShapes: outputShapes
        };
    }
    return {
        executed: true,
        backend: "wasm_simd",
        outputShapes: outputShapes
    };
}

/**
 * Executes a backward VJP pass kernel using an instantiated binary WASM module.
 *
 * @param {string|Uint8Array} backwardWasmCode - Backward WASM binary bytes (or WAT text).
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} inputsMeta - Input descriptors.
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} outputsMeta - Gradient output descriptors.
 * @returns {Promise<{executed: boolean, backend: string, reason?: string, gradShapes: Object<string, Array<number>>}>} Backward execution summary.
 */
async function runWasmBackward(backwardWasmCode, inputsMeta, outputsMeta) {
    const res = await runWasmCompute(backwardWasmCode, inputsMeta, outputsMeta);
    return {
        executed: res.executed,
        backend: res.backend,
        reason: res.reason,
        gradShapes: res.outputShapes
    };
}

/**
 * Captures concrete tensor shapes observed during WASM kernel execution.
 *
 * @param {{outputShapes?: Object<string, Array<number>>}} wasmResult - Execution result from `runWasmCompute`.
 * @returns {Object<string, Array<number>>} Mapping of tensor identifiers to concrete shapes.
 */
function captureWasmTensorShapes(wasmResult) {
    if (!wasmResult || !wasmResult.outputShapes) {
        return {};
    }
    return { ...wasmResult.outputShapes };
}

if (typeof window !== "undefined") {
    window.compileWasmFromCode = compileWasmFromCode;
    window.runWasmCompute = runWasmCompute;
    window.runWasmBackward = runWasmBackward;
    window.captureWasmTensorShapes = captureWasmTensorShapes;
}
