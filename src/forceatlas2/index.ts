/**
 * Unified ForceAtlas2 GPU layout API.
 *
 * Automatically selects WebGPU when available, falling back to WebGL2 and
 * finally to the CPU reference implementation. Callers may also force a
 * specific backend.
 */

import {
    IGraph,
    ForceAtlas2Options,
    ForceAtlas2Result,
    NodeLayout,
    DEFAULT_OPTIONS,
    NODE_FIELDS,
    Backend,
} from "../types/graph-types";
import { forceAtlas2WebGPU } from "./webgpu";
import { forceAtlas2WebGL2 } from "./webgl2";
import { forceAtlas2CPU, iterate, graphToMatrices, PPN, NODE_X, NODE_Y } from "./reference";

export { forceAtlas2WebGPU } from "./webgpu";
export { forceAtlas2WebGL2 } from "./webgl2";
export { forceAtlas2CPU, iterate, graphToMatrices } from "./reference";

function rawToNodeLayouts(raw: Float32Array, numNodes: number, stride: number, xOff = 0, yOff = 1): NodeLayout[] {
    const out: NodeLayout[] = new Array(numNodes);
    for (let i = 0; i < numNodes; i++) {
        out[i] = {
            x: raw[i * stride + xOff],
            y: raw[i * stride + yOff],
        };
    }
    return out;
}

export interface ForceAtlas2RunOptions {
    graph: IGraph;
    options?: Partial<ForceAtlas2Options>;
    /** Force a specific backend. If omitted, auto-detects. */
    backend?: Backend;
    /** Pre-existing GPUDevice (avoids re-requesting). */
    gpuDevice?: GPUDevice;
    /** Pre-existing WebGL2 context. */
    glContext?: WebGL2RenderingContext;
}

/**
 * Run ForceAtlas2 layout on the GPU (or the CPU reference as a last resort).
 *
 * Returns final node positions plus the backend that was used.
 */
export async function forceAtlas2Layout(run: ForceAtlas2RunOptions): Promise<ForceAtlas2Result> {
    const opts: ForceAtlas2Options = { ...DEFAULT_OPTIONS, ...run.options };
    const graph = run.graph;

    let backend: Backend;
    if (run.backend) {
        backend = run.backend;
    } else if (typeof navigator !== "undefined" && "gpu" in navigator) {
        backend = "webgpu";
    } else if (typeof document !== "undefined") {
        backend = "webgl2";
    } else {
        backend = "cpu";
    }

    if (backend === "webgpu") {
        let device = run.gpuDevice;
        if (!device) {
            if (typeof navigator === "undefined" || !("gpu" in navigator)) {
                throw new Error("WebGPU is not available in this environment");
            }
            const adapter = await (navigator as any).gpu.requestAdapter();
            if (!adapter) throw new Error("No WebGPU adapter found");
            device = (await adapter.requestDevice()) as GPUDevice;
        }
        const raw = await forceAtlas2WebGPU(device, graph, opts);
        return {
            nodes: rawToNodeLayouts(raw, graph.nodes.length, NODE_FIELDS),
            backend: "webgpu",
        };
    }

    if (backend === "webgl2") {
        let gl = run.glContext;
        if (!gl) {
            if (typeof document === "undefined") {
                throw new Error("WebGL2 requires a DOM environment (or provide a glContext)");
            }
            const canvas = document.createElement("canvas");
            canvas.width = 1;
            canvas.height = 1;
            gl = (canvas.getContext("webgl2") as WebGL2RenderingContext | null) ?? undefined;
            if (!gl) throw new Error("WebGL2 is not available");
        }
        const raw = await forceAtlas2WebGL2(gl, graph, opts);
        return {
            nodes: rawToNodeLayouts(raw, graph.nodes.length, NODE_FIELDS),
            backend: "webgl2",
        };
    }

    // CPU reference (10-field matrix layout)
    const raw = forceAtlas2CPU(graph, opts);
    return {
        nodes: rawToNodeLayouts(raw, graph.nodes.length, PPN, NODE_X, NODE_Y),
        backend: "cpu",
    };
}
