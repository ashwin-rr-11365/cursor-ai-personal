import { IGraph, INode, IEdge, ForceAtlas2Options, NodeLayout, Backend } from "./types/graph-types";
import { forceAtlas2WebGPU } from "./forceatlas2/webgpu";
import { forceAtlas2WebGL2 } from "./forceatlas2/webgl2";
import { NODE_FIELDS } from "./types/graph-types";

// ── DOM refs ──────────────────────────────────────────────────────────

const canvas      = document.getElementById("graphCanvas") as HTMLCanvasElement;
const ctx         = canvas.getContext("2d")!;
const statusEl    = document.getElementById("status")!;
const runBtn      = document.getElementById("runBtn") as HTMLButtonElement;
const presetSel   = document.getElementById("preset") as HTMLSelectElement;
const backendSel  = document.getElementById("backendSelect") as HTMLSelectElement;
const badgeEl     = document.getElementById("backendBadge")!;
const statNodes   = document.getElementById("statNodes")!;
const statEdges   = document.getElementById("statEdges")!;
const statTime    = document.getElementById("statTime")!;

const iterSlider  = document.getElementById("iterations") as HTMLInputElement;
const srSlider    = document.getElementById("scalingRatio") as HTMLInputElement;
const gSlider     = document.getElementById("gravity") as HTMLInputElement;
const sdSlider    = document.getElementById("slowDown") as HTMLInputElement;
const ewSlider    = document.getElementById("edgeWeight") as HTMLInputElement;
const sgCheck     = document.getElementById("strongGravity") as HTMLInputElement;
const llCheck     = document.getElementById("linLog") as HTMLInputElement;

const iterVal = document.getElementById("iterVal")!;
const srVal   = document.getElementById("srVal")!;
const gVal    = document.getElementById("gVal")!;
const sdVal   = document.getElementById("sdVal")!;
const ewVal   = document.getElementById("ewVal")!;

// Bind slider labels
for (const [sl, lbl] of [
    [iterSlider, iterVal], [srSlider, srVal],
    [gSlider, gVal], [sdSlider, sdVal], [ewSlider, ewVal],
] as [HTMLInputElement, HTMLElement][]) {
    sl.addEventListener("input", () => { lbl.textContent = sl.value; });
}

// ── Graph generators ──────────────────────────────────────────────────

function randomGraph(n: number, edgeProbability: number): IGraph {
    const nodes: INode[] = [];
    const edges: IEdge[] = [];
    for (let i = 0; i < n; i++) {
        nodes.push({ name: `n${i}` });
    }
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            if (Math.random() < edgeProbability) {
                edges.push({ source: `n${i}`, target: `n${j}` });
            }
        }
    }
    // Ensure connected
    for (let i = 1; i < n; i++) {
        const j = Math.floor(Math.random() * i);
        edges.push({ source: `n${j}`, target: `n${i}` });
    }
    return { nodes, edges };
}

function clusteredGraph(numClusters: number, nodesPerCluster: number): IGraph {
    const nodes: INode[] = [];
    const edges: IEdge[] = [];
    let id = 0;
    const clusterStarts: number[] = [];

    for (let c = 0; c < numClusters; c++) {
        clusterStarts.push(id);
        for (let i = 0; i < nodesPerCluster; i++) {
            nodes.push({ name: `n${id}` });
            if (i > 0) {
                const j = clusterStarts[c] + Math.floor(Math.random() * i);
                edges.push({ source: `n${j}`, target: `n${id}` });
            }
            // Dense intra-cluster
            if (i > 1 && Math.random() < 0.4) {
                const j = clusterStarts[c] + Math.floor(Math.random() * i);
                edges.push({ source: `n${j}`, target: `n${id}` });
            }
            id++;
        }
    }
    // Inter-cluster bridges
    for (let c = 0; c < numClusters; c++) {
        const nextC = (c + 1) % numClusters;
        const a = clusterStarts[c] + Math.floor(Math.random() * nodesPerCluster);
        const b = clusterStarts[nextC] + Math.floor(Math.random() * nodesPerCluster);
        edges.push({ source: `n${a}`, target: `n${b}` });
    }

    return { nodes, edges };
}

function generateGraph(preset: string): IGraph {
    switch (preset) {
        case "small":   return randomGraph(30, 0.08);
        case "medium":  return randomGraph(100, 0.025);
        case "large":   return randomGraph(300, 0.008);
        case "cluster": return clusteredGraph(5, 30);
        default:        return randomGraph(100, 0.025);
    }
}

// ── Canvas rendering ──────────────────────────────────────────────────

function resizeCanvas() {
    const rect = canvas.parentElement!.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawGraph(
    graph: IGraph,
    positions: NodeLayout[],
    edgeIndex: Map<string, number>,
) {
    resizeCanvas();
    const W = canvas.width / (window.devicePixelRatio || 1);
    const H = canvas.height / (window.devicePixelRatio || 1);

    // Compute bounding box
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of positions) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
    }

    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const pad = 60;
    const scaleX = (W - pad * 2) / rangeX;
    const scaleY = (H - pad * 2) / rangeY;
    const scale = Math.min(scaleX, scaleY);
    const cx = W / 2;
    const cy = H / 2;
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;

    const toScreen = (x: number, y: number): [number, number] => [
        cx + (x - midX) * scale,
        cy + (y - midY) * scale,
    ];

    ctx.clearRect(0, 0, W, H);

    // Edges
    ctx.strokeStyle = "rgba(108, 138, 255, 0.12)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    for (const edge of graph.edges) {
        const si = edgeIndex.get(edge.source);
        const ti = edgeIndex.get(edge.target);
        if (si === undefined || ti === undefined) continue;
        const [sx, sy] = toScreen(positions[si].x, positions[si].y);
        const [tx, ty] = toScreen(positions[ti].x, positions[ti].y);
        ctx.moveTo(sx, sy);
        ctx.lineTo(tx, ty);
    }
    ctx.stroke();

    // Nodes
    const nodeRadius = Math.max(2, Math.min(5, 600 / positions.length));
    for (let i = 0; i < positions.length; i++) {
        const [sx, sy] = toScreen(positions[i].x, positions[i].y);

        // Glow
        ctx.beginPath();
        ctx.arc(sx, sy, nodeRadius + 3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(108, 138, 255, 0.15)";
        ctx.fill();

        // Node
        ctx.beginPath();
        ctx.arc(sx, sy, nodeRadius, 0, Math.PI * 2);
        ctx.fillStyle = "#6c8aff";
        ctx.fill();
    }
}

// ── Run layout ────────────────────────────────────────────────────────

let cachedGPUDevice: GPUDevice | null = null;

async function getGPUDevice(): Promise<GPUDevice | null> {
    if (cachedGPUDevice) return cachedGPUDevice;
    if (typeof navigator === "undefined" || !("gpu" in navigator)) return null;
    try {
        const adapter = await (navigator as any).gpu.requestAdapter();
        if (!adapter) return null;
        cachedGPUDevice = await adapter.requestDevice();
        return cachedGPUDevice;
    } catch {
        return null;
    }
}

async function run() {
    runBtn.disabled = true;
    statusEl.style.display = "block";
    statusEl.textContent = "Generating graph...";

    const graph = generateGraph(presetSel.value);
    const edgeIndex = new Map<string, number>();
    graph.nodes.forEach((n, i) => edgeIndex.set(n.name, i));

    statNodes.textContent = String(graph.nodes.length);
    statEdges.textContent = String(graph.edges.length);

    const opts: ForceAtlas2Options = {
        adjustSizes: false,
        barnesHutTheta: 1.2,
        outboundAttractionDistribution: false,
        barnesHutOptimize: false,
        scalingRatio: parseFloat(srSlider.value),
        gravity: parseFloat(gSlider.value),
        strongGravityMode: sgCheck.checked,
        edgeWeightInfluence: parseFloat(ewSlider.value),
        linLogMode: llCheck.checked,
        slowDown: parseFloat(sdSlider.value),
        iterations: parseInt(iterSlider.value, 10),
    };

    const wantBackend = backendSel.value;
    let usedBackend: Backend = "webgl2";

    statusEl.textContent = "Initializing GPU...";

    const t0 = performance.now();

    try {
        if (wantBackend === "webgpu" || wantBackend === "auto") {
            const device = await getGPUDevice();
            if (device) {
                statusEl.textContent = "Running ForceAtlas2 on WebGPU...";
                const raw = await forceAtlas2WebGPU(device, graph, opts);
                const t1 = performance.now();
                usedBackend = "webgpu";

                const positions = rawToPositions(raw, graph.nodes.length);
                finishRun(graph, positions, edgeIndex, usedBackend, t1 - t0);
                return;
            }
            if (wantBackend === "webgpu") {
                throw new Error("WebGPU not available");
            }
        }

        // WebGL2 fallback
        statusEl.textContent = "Running ForceAtlas2 on WebGL2...";
        const offscreen = document.createElement("canvas");
        offscreen.width = 1;
        offscreen.height = 1;
        const gl = offscreen.getContext("webgl2");
        if (!gl) throw new Error("WebGL2 not available");

        const raw = await forceAtlas2WebGL2(gl, graph, opts);
        const t1 = performance.now();
        usedBackend = "webgl2";

        const positions = rawToPositions(raw, graph.nodes.length);
        finishRun(graph, positions, edgeIndex, usedBackend, t1 - t0);
    } catch (err: any) {
        statusEl.textContent = `Error: ${err.message}`;
        console.error(err);
        runBtn.disabled = false;
    }
}

function rawToPositions(raw: Float32Array, n: number): NodeLayout[] {
    const out: NodeLayout[] = new Array(n);
    for (let i = 0; i < n; i++) {
        out[i] = { x: raw[i * NODE_FIELDS], y: raw[i * NODE_FIELDS + 1] };
    }
    return out;
}

function finishRun(
    graph: IGraph,
    positions: NodeLayout[],
    edgeIndex: Map<string, number>,
    backend: Backend,
    ms: number,
) {
    statusEl.style.display = "none";
    badgeEl.textContent = backend.toUpperCase();
    badgeEl.className = `badge ${backend}`;
    statTime.textContent = `${ms.toFixed(1)} ms`;

    drawGraph(graph, positions, edgeIndex);
    runBtn.disabled = false;
}

// ── Events ────────────────────────────────────────────────────────────

runBtn.addEventListener("click", run);
window.addEventListener("resize", () => {
    // Re-draw if we have results — handled by re-running
});

// Run on load
run();
