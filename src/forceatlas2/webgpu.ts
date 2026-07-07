/**
 * @author ashwin.rr
 * @team APM
 * @description WebGPU ForceAtlas2 layout with full graphology feature parity.
 *
 * Kernel structure (3 dispatches per iteration, no atomics, deterministic):
 *
 *   1. repulsion+gravity  — one thread per node.
 *      Exact mode: tiled O(N²) — each workgroup stages a 256-node tile
 *      (position/mass/size as one vec4) in shared memory, so each node's
 *      data is read from global memory N/256 times instead of N times.
 *      Barnes-Hut mode: the quadtree is built on the CPU (reusing the
 *      reference builder) and traversed on the GPU via the region
 *      firstChild/nextSibling links — the traversal is loop-based and needs
 *      no stack, so it maps directly onto a thread per node.
 *
 *   2. attraction — one thread per edge, writes the edge's force pair to
 *      its own slot (no contention). All 8 reference variants
 *      (linLog × outboundAttractionDistribution × adjustSizes) supported.
 *
 *   3. apply — one thread per node. Gathers incident edge forces through a
 *      CSR adjacency in O(degree), adds repulsion, then integrates with the
 *      reference's swinging/traction/convergence logic, honouring fixed
 *      nodes and the MAX_FORCE cap of adjustSizes mode.
 *
 * Option flags are baked into the WGSL source as consts when the pipelines
 * are created (they cannot change mid-run), so hot loops contain no option
 * branching at all. Scalars (scalingRatio, gravity, …) live in one uniform.
 *
 * Exact mode encodes up to 50 iterations per command buffer to amortise
 * submit overhead; Barnes-Hut mode must round-trip positions once per
 * iteration to rebuild the tree, which is still a large net win for graphs
 * big enough to want Barnes-Hut in the first place.
 *
 * @reference https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js
 */

import {
    IGraph,
    ForceAtlas2Options,
    NODE_FIELDS,
} from "../types/graph-types";
import {
    processGraphData,
    packParams,
    GPU_NODE_X,
    GPU_NODE_Y,
    GPU_NODE_MASS,
} from "./common";
import { buildRegionMatrix, PPR } from "./reference";

const WORKGROUP_SIZE = 256;
const BATCH_ITERATIONS = 50;

// ─── WGSL sources ─────────────────────────────────────────────────────

interface BakedFlags {
    adjustSizes: boolean;
    linLogMode: boolean;
    outbound: boolean;
    strongGravity: boolean;
    thetaSquared: number;
}

function wgslFloat(x: number): string {
    if (!Number.isFinite(x)) throw new Error(`Cannot encode ${x} into WGSL`);
    const s = String(x);
    return /[.e]/.test(s) ? s : `${s}.0`;
}

const WGSL_COMMON = /* wgsl */ `
struct Params {
    numNodes: u32,
    numEdges: u32,
    adjustSizes: u32,
    linLogMode: u32,
    outbound: u32,
    strongGravity: u32,
    scalingRatio: f32,
    gravity: f32,
    slowDown: f32,
    attractionCoefficient: f32,
    theta: f32,
    _pad: f32,
}

struct Node {
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    mass: f32,
    convergence: f32,
    size: f32,
    fixed: f32,
}`;

/**
 * Exact repulsion (tiled) + gravity.
 * Threads never early-return before the tile barriers: WGSL requires
 * workgroupBarrier() in uniform control flow, so out-of-range threads keep
 * participating in tile loads and only skip the accumulation.
 */
function buildExactRepulsionSource(flags: BakedFlags): string {
    return /* wgsl */ `
${WGSL_COMMON}

const ADJUST_SIZES = ${flags.adjustSizes};
const STRONG_GRAVITY = ${flags.strongGravity};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read_write> repForces: array<f32>;

// (x, y, mass, size) per staged node
var<workgroup> tile: array<vec4f, ${WORKGROUP_SIZE}>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u,
        @builtin(local_invocation_index) lid: u32) {
    let idx = gid.x;
    let n = params.numNodes;
    let isActive = idx < n;

    var myPos = vec2f(0.0);
    var myMass = 0.0;
    var mySize = 0.0;
    if (isActive) {
        myPos = vec2f(nodes[idx].x, nodes[idx].y);
        myMass = nodes[idx].mass;
        mySize = nodes[idx].size;
    }

    var acc = vec2f(0.0);
    let coefficient = params.scalingRatio;
    let numTiles = (n + ${WORKGROUP_SIZE}u - 1u) / ${WORKGROUP_SIZE}u;

    for (var t = 0u; t < numTiles; t++) {
        let j = t * ${WORKGROUP_SIZE}u + lid;
        if (j < n) {
            tile[lid] = vec4f(nodes[j].x, nodes[j].y, nodes[j].mass, nodes[j].size);
        } else {
            // Zero mass ⇒ zero force, so padding lanes are harmless.
            tile[lid] = vec4f(1e30, 1e30, 0.0, 0.0);
        }
        workgroupBarrier();

        if (isActive) {
            let tileEnd = min(${WORKGROUP_SIZE}u, n - t * ${WORKGROUP_SIZE}u);
            for (var k = 0u; k < tileEnd; k++) {
                let other = tile[k];
                let d = myPos - other.xy;

                if (ADJUST_SIZES) {
                    // Anticollision Linear Repulsion.
                    // Self-pairs and coincident nodes contribute d * factor = 0,
                    // exactly like the reference.
                    let dist = sqrt(dot(d, d)) - mySize - other.w;
                    if (dist > 0.0) {
                        let factor = (coefficient * myMass * other.z) / dist / dist;
                        acc += d * factor;
                    } else if (dist < 0.0) {
                        let factor = 100.0 * coefficient * myMass * other.z;
                        acc += d * factor;
                    }
                } else {
                    // Linear Repulsion
                    let dist2 = dot(d, d);
                    if (dist2 > 0.0) {
                        let factor = (coefficient * myMass * other.z) / dist2;
                        acc += d * factor;
                    }
                }
            }
        }
        workgroupBarrier();
    }

    if (isActive) {
        // Gravity (fused; saves one dispatch + one force-buffer round trip)
        let g = params.gravity / params.scalingRatio;
        let dist = sqrt(dot(myPos, myPos));
        if (dist > 0.0) {
            var factor: f32;
            if (STRONG_GRAVITY) {
                factor = coefficient * myMass * g;
            } else {
                factor = (coefficient * myMass * g) / dist;
            }
            acc -= myPos * factor;
        }

        repForces[idx * 2u] = acc.x;
        repForces[idx * 2u + 1u] = acc.y;
    }
}`;
}

/**
 * Barnes-Hut repulsion + gravity. The region tree is a flat array with
 * firstChild/nextSibling links, so the reference's while-loop traversal
 * ports directly — no stack, no recursion.
 *
 * Note: in the reference, Barnes-Hut mode uses squared distances, so the
 * adjustSizes "negative distance" branch can never fire; the positive
 * branch is identical to plain linear repulsion. Hence no size term here.
 */
function buildBarnesHutRepulsionSource(flags: BakedFlags): string {
    return /* wgsl */ `
${WGSL_COMMON}

struct Region {
    node: i32,
    centerX: f32,
    centerY: f32,
    size: f32,
    nextSibling: i32,
    firstChild: i32,
    mass: f32,
    massCenterX: f32,
    massCenterY: f32,
}

const STRONG_GRAVITY = ${flags.strongGravity};
const THETA_SQUARED: f32 = ${wgslFloat(flags.thetaSquared)};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read_write> repForces: array<f32>;
@group(0) @binding(3) var<storage, read> regions: array<Region>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= params.numNodes) {
        return;
    }

    let myPos = vec2f(nodes[idx].x, nodes[idx].y);
    let myMass = nodes[idx].mass;
    let coefficient = params.scalingRatio;

    var acc = vec2f(0.0);
    var r = 0;

    loop {
        if (regions[r].firstChild >= 0) {
            // Barnes-Hut opening test against the region's centre of mass.
            let d = myPos - vec2f(regions[r].massCenterX, regions[r].massCenterY);
            let distance = dot(d, d);
            let s = regions[r].size;

            // distance == 0 ⇒ inf/NaN ⇒ comparison false ⇒ descend,
            // matching the JS semantics.
            if ((4.0 * s * s) / distance < THETA_SQUARED) {
                if (distance > 0.0) {
                    let factor = (coefficient * myMass * regions[r].mass) / distance;
                    acc += d * factor;
                }
                r = regions[r].nextSibling;
                if (r < 0) { break; }
                continue;
            } else {
                r = regions[r].firstChild;
                continue;
            }
        } else {
            let rn = regions[r].node;
            if (rn >= 0 && rn != i32(idx)) {
                let d = myPos - vec2f(nodes[rn].x, nodes[rn].y);
                let distance = dot(d, d);
                if (distance > 0.0) {
                    let factor = (coefficient * myMass * nodes[rn].mass) / distance;
                    acc += d * factor;
                }
            }
            r = regions[r].nextSibling;
            if (r < 0) { break; }
            continue;
        }
    }

    // Gravity (fused)
    let g = params.gravity / params.scalingRatio;
    let dist = sqrt(dot(myPos, myPos));
    if (dist > 0.0) {
        var factor: f32;
        if (STRONG_GRAVITY) {
            factor = coefficient * myMass * g;
        } else {
            factor = (coefficient * myMass * g) / dist;
        }
        acc -= myPos * factor;
    }

    repForces[idx * 2u] = acc.x;
    repForces[idx * 2u + 1u] = acc.y;
}`;
}

/**
 * Attraction: one thread per edge. Every slot is written unconditionally,
 * so the buffer never needs clearing between iterations.
 * The edge weight is pre-exponentiated on the CPU (weight^edgeWeightInfluence
 * is constant across iterations), so there is no pow() here.
 */
function buildAttractionSource(flags: BakedFlags): string {
    return /* wgsl */ `
${WGSL_COMMON}

struct Edge {
    s: u32,
    t: u32,
    ewc: f32,
}

const ADJUST_SIZES = ${flags.adjustSizes};
const LIN_LOG = ${flags.linLogMode};
const OUTBOUND = ${flags.outbound};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read_write> edgeForces: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= params.numEdges) {
        return;
    }

    let e = edges[idx];
    let src = nodes[e.s];
    let tgt = nodes[e.t];
    let coefficient = params.attractionCoefficient;

    let xDist = src.x - tgt.x;
    let yDist = src.y - tgt.y;

    var distance: f32;
    var factor = 0.0;

    if (ADJUST_SIZES) {
        distance = sqrt(xDist * xDist + yDist * yDist) - src.size - tgt.size;

        if (LIN_LOG) {
            if (distance > 0.0) {
                factor = (-coefficient * e.ewc * log(1.0 + distance)) / distance;
                if (OUTBOUND) { factor = factor / src.mass; }
            }
        } else {
            if (distance > 0.0) {
                factor = -coefficient * e.ewc;
                if (OUTBOUND) { factor = factor / src.mass; }
            }
        }
    } else {
        distance = sqrt(xDist * xDist + yDist * yDist);

        if (LIN_LOG) {
            if (distance > 0.0) {
                factor = (-coefficient * e.ewc * log(1.0 + distance)) / distance;
                if (OUTBOUND) { factor = factor / src.mass; }
            }
        } else {
            // Linear attraction always applies (reference sets distance = 1).
            distance = 1.0;
            factor = -coefficient * e.ewc;
            if (OUTBOUND) { factor = factor / src.mass; }
        }
    }

    var fx = 0.0;
    var fy = 0.0;
    if (distance > 0.0) {
        fx = xDist * factor;
        fy = yDist * factor;
    }
    edgeForces[idx * 2u] = fx;
    edgeForces[idx * 2u + 1u] = fy;
}`;
}

/**
 * Apply: CSR gather of incident edge forces + integration.
 * Each thread writes only its own node, so a single node buffer suffices
 * (dispatch ordering guarantees kernel 1/2 of the next iteration see the
 * updated state).
 */
function buildApplySource(flags: BakedFlags): string {
    return /* wgsl */ `
${WGSL_COMMON}

const ADJUST_SIZES = ${flags.adjustSizes};
const MAX_FORCE = 10.0;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> repForces: array<f32>;
@group(0) @binding(3) var<storage, read> edgeForces: array<f32>;
@group(0) @binding(4) var<storage, read> csrOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> csrEntries: array<u32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= params.numNodes) {
        return;
    }

    // This iteration's force: repulsion + gravity + gathered attraction.
    var dx = repForces[idx * 2u];
    var dy = repForces[idx * 2u + 1u];

    let start = csrOffsets[idx];
    let end = csrOffsets[idx + 1u];
    for (var k = start; k < end; k++) {
        let entry = csrEntries[k];
        let ei = entry & 0x7FFFFFFFu;
        let fx = edgeForces[ei * 2u];
        let fy = edgeForces[ei * 2u + 1u];
        if ((entry & 0x80000000u) != 0u) {
            // This node is the edge's target.
            dx -= fx;
            dy -= fy;
        } else {
            dx += fx;
            dy += fy;
        }
    }

    let node = nodes[idx];
    // node.dx/dy currently hold the previous iteration's displacement
    // (the reference's old_dx/old_dy).

    if (ADJUST_SIZES) {
        if (node.fixed != 1.0) {
            let force = sqrt(dx * dx + dy * dy);
            if (force > MAX_FORCE) {
                dx = (dx * MAX_FORCE) / force;
                dy = (dy * MAX_FORCE) / force;
            }

            let swinging = node.mass *
                sqrt((node.dx - dx) * (node.dx - dx) + (node.dy - dy) * (node.dy - dy));
            let traction =
                sqrt((node.dx + dx) * (node.dx + dx) + (node.dy + dy) * (node.dy + dy)) / 2.0;
            let nodespeed = (0.1 * log(1.0 + traction)) / (1.0 + sqrt(swinging));

            nodes[idx].x = node.x + dx * (nodespeed / params.slowDown);
            nodes[idx].y = node.y + dy * (nodespeed / params.slowDown);
        }
        nodes[idx].dx = dx;
        nodes[idx].dy = dy;
    } else {
        if (node.fixed != 1.0) {
            let swinging = node.mass *
                sqrt((node.dx - dx) * (node.dx - dx) + (node.dy - dy) * (node.dy - dy));
            let traction =
                sqrt((node.dx + dx) * (node.dx + dx) + (node.dy + dy) * (node.dy + dy)) / 2.0;
            let nodespeed =
                (node.convergence * log(1.0 + traction)) / (1.0 + sqrt(swinging));

            nodes[idx].convergence =
                min(1.0, sqrt((nodespeed * (dx * dx + dy * dy)) / (1.0 + sqrt(swinging))));
            nodes[idx].x = node.x + dx * (nodespeed / params.slowDown);
            nodes[idx].y = node.y + dy * (nodespeed / params.slowDown);
        }
        nodes[idx].dx = dx;
        nodes[idx].dy = dy;
    }
}`;
}

// ─── Buffer helpers ───────────────────────────────────────────────────

function makeBuffer(
    device: GPUDevice,
    label: string,
    size: number,
    usage: GPUBufferUsageFlags,
    data?: ArrayBuffer | ArrayBufferView,
): GPUBuffer {
    const buf = device.createBuffer({
        label,
        size: Math.max(size, 4),
        usage,
        mappedAtCreation: !!data,
    });
    if (data) {
        const src =
            data instanceof ArrayBuffer
                ? new Uint8Array(data)
                : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(buf.getMappedRange()).set(src);
        buf.unmap();
    }
    return buf;
}

/** Convert the reference RegionMatrix (offsets) into GPU Region structs (indices). */
function packRegions(regionMatrix: number[]): ArrayBuffer {
    const count = regionMatrix.length / PPR;
    const buf = new ArrayBuffer(regionMatrix.length * 4);
    const i32 = new Int32Array(buf);
    const f32 = new Float32Array(buf);

    for (let r = 0; r < count; r++) {
        const base = r * PPR;
        const node = regionMatrix[base];
        i32[base] = node >= 0 ? node / NODE_FIELDS : -1;
        f32[base + 1] = regionMatrix[base + 1]; // centerX
        f32[base + 2] = regionMatrix[base + 2]; // centerY
        f32[base + 3] = regionMatrix[base + 3]; // size
        const sib = regionMatrix[base + 4];
        i32[base + 4] = sib >= 0 ? sib / PPR : -1;
        const child = regionMatrix[base + 5];
        i32[base + 5] = child >= 0 ? child / PPR : -1;
        f32[base + 6] = regionMatrix[base + 6]; // mass
        f32[base + 7] = regionMatrix[base + 7]; // massCenterX
        f32[base + 8] = regionMatrix[base + 8]; // massCenterY
    }
    return buf;
}

// ─── Public entry ─────────────────────────────────────────────────────

export async function forceAtlas2WebGPU(
    device: GPUDevice,
    graph: IGraph,
    options: ForceAtlas2Options,
): Promise<Float32Array> {
    const iterations = options.iterations ?? 200;
    const data = processGraphData(graph, options);
    const { nodeArr, numNodes, numEdges } = data;

    if (numNodes === 0) return new Float32Array(0);

    const attractionCoefficient = options.outboundAttractionDistribution
        ? data.outboundAttCompensation
        : 1;
    const paramsData = packParams(options, numNodes, numEdges, attractionCoefficient);

    const flags: BakedFlags = {
        adjustSizes: options.adjustSizes,
        linLogMode: options.linLogMode,
        outbound: options.outboundAttractionDistribution,
        strongGravity: options.strongGravityMode,
        thetaSquared: options.barnesHutTheta * options.barnesHutTheta,
    };
    const barnesHut = options.barnesHutOptimize;

    // ── Buffers ──────────────────────────────────────────────────────

    const ST = GPUBufferUsage.STORAGE;
    const CS = GPUBufferUsage.COPY_SRC;
    const CD = GPUBufferUsage.COPY_DST;

    const paramsUBO = makeBuffer(device, "fa2:params", paramsData.byteLength, GPUBufferUsage.UNIFORM | CD, paramsData);
    const nodesBuf = makeBuffer(device, "fa2:nodes", nodeArr.byteLength, ST | CS | CD, nodeArr);
    const edgesBuf = makeBuffer(device, "fa2:edges", data.edgeBuf.byteLength, ST, data.edgeBuf);
    const repBuf = makeBuffer(device, "fa2:repForces", numNodes * 2 * 4, ST);
    const edgeForcesBuf = makeBuffer(device, "fa2:edgeForces", Math.max(numEdges, 1) * 2 * 4, ST);
    const csrOffsetsBuf = makeBuffer(device, "fa2:csrOffsets", data.csrOffsets.byteLength, ST, data.csrOffsets);
    const csrEntriesBuf = makeBuffer(device, "fa2:csrEntries", data.csrEntries.byteLength, ST, data.csrEntries);
    const readBuf = makeBuffer(device, "fa2:read", nodeArr.byteLength, CD | GPUBufferUsage.MAP_READ);

    let regionsBuf: GPUBuffer | null = null;

    // ── Pipelines (option flags baked into the source) ───────────────

    function pipeline(label: string, code: string): GPUComputePipeline {
        return device.createComputePipeline({
            label,
            layout: "auto",
            compute: {
                module: device.createShaderModule({ label, code }),
                entryPoint: "main",
            },
        });
    }

    const repPipeline = pipeline(
        barnesHut ? "fa2:repulsion-bh" : "fa2:repulsion-exact",
        barnesHut ? buildBarnesHutRepulsionSource(flags) : buildExactRepulsionSource(flags),
    );
    const attrPipeline = pipeline("fa2:attraction", buildAttractionSource(flags));
    const applyPipeline = pipeline("fa2:apply", buildApplySource(flags));

    // ── Bind groups ──────────────────────────────────────────────────

    let repBindGroup: GPUBindGroup | null = null;
    function makeRepBindGroup(): GPUBindGroup {
        const entries: GPUBindGroupEntry[] = [
            { binding: 0, resource: { buffer: paramsUBO } },
            { binding: 1, resource: { buffer: nodesBuf } },
            { binding: 2, resource: { buffer: repBuf } },
        ];
        if (barnesHut) {
            entries.push({ binding: 3, resource: { buffer: regionsBuf! } });
        }
        return device.createBindGroup({
            layout: repPipeline.getBindGroupLayout(0),
            entries,
        });
    }
    if (!barnesHut) repBindGroup = makeRepBindGroup();

    const attrBindGroup = device.createBindGroup({
        layout: attrPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsUBO } },
            { binding: 1, resource: { buffer: nodesBuf } },
            { binding: 2, resource: { buffer: edgesBuf } },
            { binding: 3, resource: { buffer: edgeForcesBuf } },
        ],
    });

    const applyBindGroup = device.createBindGroup({
        layout: applyPipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: paramsUBO } },
            { binding: 1, resource: { buffer: nodesBuf } },
            { binding: 2, resource: { buffer: repBuf } },
            { binding: 3, resource: { buffer: edgeForcesBuf } },
            { binding: 4, resource: { buffer: csrOffsetsBuf } },
            { binding: 5, resource: { buffer: csrEntriesBuf } },
        ],
    });

    const nodeWorkgroups = Math.ceil(numNodes / WORKGROUP_SIZE);
    const edgeWorkgroups = Math.ceil(numEdges / WORKGROUP_SIZE);

    /**
     * Compute passes have per-dispatch usage scopes: writes from one
     * dispatch are visible to the next one in the same pass. So a single
     * pass with rep → attraction → apply is correctly ordered, and kernels
     * 1 & 2 write every slot of their output buffers, so nothing needs
     * clearing between iterations either.
     */
    function encodeIteration(encoder: GPUCommandEncoder): void {
        const pass = encoder.beginComputePass();
        pass.setPipeline(repPipeline);
        pass.setBindGroup(0, repBindGroup!);
        pass.dispatchWorkgroups(nodeWorkgroups);

        if (numEdges > 0) {
            pass.setPipeline(attrPipeline);
            pass.setBindGroup(0, attrBindGroup);
            pass.dispatchWorkgroups(edgeWorkgroups);
        }

        pass.setPipeline(applyPipeline);
        pass.setBindGroup(0, applyBindGroup);
        pass.dispatchWorkgroups(nodeWorkgroups);
        pass.end();
    }

    // ── Simulation ───────────────────────────────────────────────────

    const cpuNodes = new Float32Array(nodeArr); // CPU mirror (Barnes-Hut only)

    if (barnesHut) {
        for (let step = 0; step < iterations; step++) {
            // Rebuild the quadtree from the freshest positions.
            const regionMatrix = buildRegionMatrix(
                cpuNodes,
                NODE_FIELDS,
                GPU_NODE_X,
                GPU_NODE_Y,
                GPU_NODE_MASS,
            );
            const regionData = packRegions(regionMatrix);

            if (!regionsBuf || regionsBuf.size < regionData.byteLength) {
                regionsBuf?.destroy();
                // 1.5× headroom so incremental tree growth doesn't
                // reallocate every iteration.
                regionsBuf = makeBuffer(
                    device,
                    "fa2:regions",
                    Math.ceil((regionData.byteLength * 3) / 2 / 4) * 4,
                    ST | CD,
                );
                repBindGroup = makeRepBindGroup();
            }
            device.queue.writeBuffer(regionsBuf, 0, regionData);

            const encoder = device.createCommandEncoder();
            encodeIteration(encoder);
            encoder.copyBufferToBuffer(nodesBuf, 0, readBuf, 0, nodeArr.byteLength);
            device.queue.submit([encoder.finish()]);

            await readBuf.mapAsync(GPUMapMode.READ);
            cpuNodes.set(new Float32Array(readBuf.getMappedRange()));
            readBuf.unmap();
        }
    } else {
        let step = 0;
        while (step < iterations) {
            const batchEnd = Math.min(step + BATCH_ITERATIONS, iterations);
            const encoder = device.createCommandEncoder();
            for (let s = step; s < batchEnd; s++) {
                encodeIteration(encoder);
            }
            device.queue.submit([encoder.finish()]);
            step = batchEnd;
        }

        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(nodesBuf, 0, readBuf, 0, nodeArr.byteLength);
        device.queue.submit([encoder.finish()]);

        await readBuf.mapAsync(GPUMapMode.READ);
        cpuNodes.set(new Float32Array(readBuf.getMappedRange()));
        readBuf.unmap();
    }

    // ── Cleanup ──────────────────────────────────────────────────────

    [paramsUBO, nodesBuf, edgesBuf, repBuf, edgeForcesBuf, csrOffsetsBuf, csrEntriesBuf, readBuf].forEach(
        (b) => b.destroy(),
    );
    regionsBuf?.destroy();

    return cpuNodes;
}
