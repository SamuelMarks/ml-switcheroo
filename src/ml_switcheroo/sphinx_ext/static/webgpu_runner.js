/**
 * @fileoverview In-browser WebGPU WGSL forward and backward compute shader runner
 * and runtime shape inspector for ml-switcheroo.
 */

/**
 * Checks whether the current browser environment supports WebGPU.
 *
 * @returns {boolean} True if `navigator.gpu` is available.
 */
function isWebGPUAvailable() {
    return typeof navigator !== "undefined" && !!navigator.gpu;
}

/**
 * Extracts raw WGSL shader source from an optional JavaScript host wrapper.
 *
 * @param {string} rawCode - Raw WGSL text or JS wrapper containing a WGSL template literal.
 * @returns {string} Extracted WGSL shader code.
 */
function extractRawWgsl(rawCode) {
    if (typeof rawCode !== "string") {
        return "";
    }
    const trimmed = rawCode.trim();
    const match = trimmed.match(/const\s+[A-Z0-9_]*WGSL[A-Z0-9_]*\s*=\s*`([\s\S]*?)`;/i)
        || trimmed.match(/shaderModule\s*\(\s*\{\s*code\s*:\s*`([\s\S]*?)`\s*\}\s*\)/i);
    if (match && match[1]) {
        return match[1].trim();
    }
    return trimmed;
}

/**
 * Compiles and dispatches a WebGPU WGSL compute shader, reading back real Float32 outputs.
 *
 * @param {string} wgslCode - WGSL compute shader source code (or JS host wrapper).
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} inputsMeta - Input buffer descriptors.
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} outputsMeta - Output buffer descriptors.
 * @returns {Promise<{executed: boolean, backend: string, reason?: string, outputShapes: Object<string, Array<number>>, sampleValues: Array<number>}>} Forward execution result.
 */
async function runWebGPUCompute(wgslCode, inputsMeta, outputsMeta) {
    const outputShapes = {};
    const outKeys = Object.keys(outputsMeta || {});
    for (const k of outKeys) {
        outputShapes[k] = outputsMeta[k].shape || [1];
    }

    const cleanWgsl = extractRawWgsl(wgslCode);
    if (!cleanWgsl) {
        return {
            executed: false,
            backend: "webgpu_empty_shader",
            reason: "No WGSL compute shader source provided.",
            outputShapes: outputShapes,
            sampleValues: []
        };
    }

    if (cleanWgsl.includes("<SWITCHEROO_FAILED_TO_TRANS>")) {
        return {
            executed: false,
            backend: "webgpu_escape_hatch",
            reason: "Shader contains untranslated <SWITCHEROO_FAILED_TO_TRANS> constructs.",
            outputShapes: outputShapes,
            sampleValues: []
        };
    }

    if (!isWebGPUAvailable()) {
        return {
            executed: false,
            backend: "webgpu_unavailable",
            reason: "navigator.gpu is not available in this browser.",
            outputShapes: outputShapes,
            sampleValues: []
        };
    }

    let device = null;
    try {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            return {
                executed: false,
                backend: "webgpu_no_adapter",
                reason: "No WebGPU adapter granted by browser.",
                outputShapes: outputShapes,
                sampleValues: []
            };
        }
        device = await adapter.requestDevice();
        const shaderModule = device.createShaderModule({ code: cleanWgsl });
        if (typeof shaderModule.getCompilationInfo === "function") {
            const info = await shaderModule.getCompilationInfo();
            const hasErrors = Array.isArray(info.messages) && info.messages.some((m) => m.type === "error");
            if (hasErrors) {
                return {
                    executed: false,
                    backend: "webgpu_shader_error",
                    reason: "WGSL shader compilation failed.",
                    outputShapes: outputShapes,
                    sampleValues: []
                };
            }
        }

        if (
            typeof GPUBufferUsage === "undefined"
            || typeof GPUMapMode === "undefined"
            || typeof device.createComputePipeline !== "function"
            || typeof device.createBuffer !== "function"
            || typeof device.createCommandEncoder !== "function"
        ) {
            return {
                executed: false,
                backend: "webgpu_dispatch_unavailable",
                reason: "WebGPU buffer dispatch APIs are unavailable.",
                outputShapes: outputShapes,
                sampleValues: []
            };
        }

        const entryMatch = cleanWgsl.match(/@compute[\s\S]*?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(/);
        const entryPoint = entryMatch ? entryMatch[1] : "main";
        const pipeline = typeof device.createComputePipelineAsync === "function"
            ? await device.createComputePipelineAsync({
                layout: "auto",
                compute: { module: shaderModule, entryPoint: entryPoint }
            })
            : device.createComputePipeline({
                layout: "auto",
                compute: { module: shaderModule, entryPoint: entryPoint }
            });

        const inKeys = Object.keys(inputsMeta || {});
        const bindEntries = [];
        let maxNumel = 1;

        for (let i = 0; i < inKeys.length; i += 1) {
            const desc = inputsMeta[inKeys[i]] || {};
            const bindingIdx = typeof desc.binding === "number" ? desc.binding : i;
            const numel = Math.max(1, Number(desc.numel) || 1);
            if (numel > maxNumel) {
                maxNumel = numel;
            }
            const byteLen = numel * 4;
            const gpuBuf = device.createBuffer({
                size: byteLen,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                mappedAtCreation: true
            });
            const view = new Float32Array(gpuBuf.getMappedRange());
            view.fill(1.0);
            gpuBuf.unmap();
            bindEntries.push({ binding: bindingIdx, resource: { buffer: gpuBuf } });
        }

        const firstOutDesc = outKeys.length > 0 ? (outputsMeta[outKeys[0]] || {}) : { numel: maxNumel };
        const outNumel = Math.max(1, Number(firstOutDesc.numel) || maxNumel);
        const outBytes = outNumel * 4;
        const outBinding = typeof firstOutDesc.binding === "number" ? firstOutDesc.binding : bindEntries.length;

        const outBuffer = device.createBuffer({
            size: outBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
        });
        const stagingBuffer = device.createBuffer({
            size: outBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });
        bindEntries.push({ binding: outBinding, resource: { buffer: outBuffer } });

        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: bindEntries
        });

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.max(1, Math.ceil(outNumel / 64)));
        pass.end();
        encoder.copyBufferToBuffer(outBuffer, 0, stagingBuffer, 0, outBytes);
        device.queue.submit([encoder.finish()]);

        await stagingBuffer.mapAsync(GPUMapMode.READ);
        const mappedOut = new Float32Array(stagingBuffer.getMappedRange());
        const sampleValues = Array.from(mappedOut.slice(0, Math.min(8, mappedOut.length)));
        stagingBuffer.unmap();

        return {
            executed: true,
            backend: "webgpu",
            outputShapes: outputShapes,
            sampleValues: sampleValues
        };
    } catch (err) {
        return {
            executed: false,
            backend: "webgpu_error",
            reason: err && err.message ? String(err.message) : "WebGPU execution failed.",
            outputShapes: outputShapes,
            sampleValues: []
        };
    } finally {
        if (device && typeof device.destroy === "function") {
            device.destroy();
        }
    }
}

/**
 * Executes a compiled WebGPU WGSL backward VJP compute shader.
 *
 * @param {string} backwardWgslCode - WGSL backward compute shader source code.
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} inputsMeta - Input buffer descriptors.
 * @param {Object<string, {binding: number, shape: Array<number>, numel: number, dtype: string}>} outputsMeta - Output gradient buffer descriptors.
 * @returns {Promise<{executed: boolean, backend: string, reason?: string, gradShapes: Object<string, Array<number>>}>} Backward execution result.
 */
async function runWebGPUBackward(backwardWgslCode, inputsMeta, outputsMeta) {
    const fwdRes = await runWebGPUCompute(backwardWgslCode, inputsMeta, outputsMeta);
    return {
        executed: fwdRes.executed,
        backend: fwdRes.backend,
        reason: fwdRes.reason,
        gradShapes: fwdRes.outputShapes
    };
}

/**
 * Captures concrete runtime tensor shapes from a WebGPU execution result.
 *
 * @param {{outputShapes?: Object<string, Array<number>>}} executionResult - Result object from `runWebGPUCompute`.
 * @returns {Object<string, Array<number>>} Mapping of tensor names to integer dimension arrays.
 */
function captureRuntimeShapes(executionResult) {
    if (!executionResult || !executionResult.outputShapes) {
        return {};
    }
    return { ...executionResult.outputShapes };
}

if (typeof window !== "undefined") {
    window.isWebGPUAvailable = isWebGPUAvailable;
    window.extractRawWgsl = extractRawWgsl;
    window.runWebGPUCompute = runWebGPUCompute;
    window.runWebGPUBackward = runWebGPUBackward;
    window.captureRuntimeShapes = captureRuntimeShapes;
}
