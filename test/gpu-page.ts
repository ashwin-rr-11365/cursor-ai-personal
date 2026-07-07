/**
 * Browser-side entry for the GPU correctness tests. Bundled by
 * test/gpu.test.cjs, served over http://127.0.0.1 (WebGPU needs a secure
 * context) and driven through page.evaluate().
 */

import { forceAtlas2WebGPU } from "../src/forceatlas2/webgpu";
import { forceAtlas2WebGL2 } from "../src/forceatlas2/webgl2";
import { forceAtlas2CPU, PPN, NODE_X, NODE_Y } from "../src/forceatlas2/reference";
import {
    DEFAULT_OPTIONS,
    ForceAtlas2Options,
    IGraph,
    NODE_FIELDS,
} from "../src/types/graph-types";

type Positions = Array<[number, number]>;

function extract(raw: Float32Array, count: number, stride: number, xOff: number, yOff: number): Positions {
    const out: Positions = new Array(count);
    for (let i = 0; i < count; i++) {
        out[i] = [raw[i * stride + xOff], raw[i * stride + yOff]];
    }
    return out;
}

async function runBackend(
    graph: IGraph,
    partial: Partial<ForceAtlas2Options>,
    backend: "webgpu" | "webgl2" | "cpu",
): Promise<Positions> {
    const options: ForceAtlas2Options = { ...DEFAULT_OPTIONS, ...partial };

    if (backend === "webgpu") {
        const adapter = await (navigator as any).gpu.requestAdapter();
        if (!adapter) throw new Error("No WebGPU adapter");
        const device = await adapter.requestDevice();
        try {
            const raw = await forceAtlas2WebGPU(device, graph, options);
            return extract(raw, graph.nodes.length, NODE_FIELDS, 0, 1);
        } finally {
            device.destroy();
        }
    }

    if (backend === "webgl2") {
        const canvas = document.createElement("canvas");
        canvas.width = 4;
        canvas.height = 4;
        const gl = canvas.getContext("webgl2");
        if (!gl) throw new Error("No WebGL2 context");
        const raw = await forceAtlas2WebGL2(gl, graph, options);
        return extract(raw, graph.nodes.length, NODE_FIELDS, 0, 1);
    }

    const raw = forceAtlas2CPU(graph, options);
    return extract(raw, graph.nodes.length, PPN, NODE_X, NODE_Y);
}

(window as any).__fa2 = { runBackend };
(window as any).__fa2Ready = true;
