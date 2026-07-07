import {
    IGraph,
    ForceAtlas2Options,
    NODE_FIELDS,
    EDGE_FIELDS,
} from "../types/graph-types";

// GPU node field offsets (see NODE_FIELDS doc in graph-types).
export const GPU_NODE_X = 0;
export const GPU_NODE_Y = 1;
export const GPU_NODE_DX = 2;
export const GPU_NODE_DY = 3;
export const GPU_NODE_MASS = 4;
export const GPU_NODE_CONVERGENCE = 5;
export const GPU_NODE_SIZE = 6;
export const GPU_NODE_FIXED = 7;

/** High bit of a CSR entry flags "this node is the edge's target". */
export const CSR_DIR_BIT = 0x80000000;

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

/**
 * Deterministic default positions on a phyllotaxis spiral. Unlike a
 * diagonal seeding (x=i, y=i+1), no three nodes are collinear, so forces
 * immediately develop 2D structure.
 */
export function defaultNodeX(i: number): number {
    return Math.cos(i * GOLDEN_ANGLE) * Math.sqrt(i + 1);
}

export function defaultNodeY(i: number): number {
    return Math.sin(i * GOLDEN_ANGLE) * Math.sqrt(i + 1);
}

export interface GraphArrays {
    /** 8 f32 per node: [x, y, dx, dy, mass, convergence, size, fixed] */
    nodeArr: Float32Array;
    /**
     * 12 bytes per edge over one buffer: [source: u32, target: u32, ewc: f32]
     * where ewc = weight^edgeWeightInfluence is precomputed (it is constant
     * across iterations, so the shader never calls pow()).
     */
    edgeBuf: ArrayBuffer;
    /** CSR offsets: length = numNodes + 1 */
    csrOffsets: Uint32Array;
    /**
     * CSR entries: edge index, with CSR_DIR_BIT set when the node is the
     * edge's target. Length = 2 * numEdges.
     */
    csrEntries: Uint32Array;
    /** Average node mass — the reference's outboundAttCompensation. */
    outboundAttCompensation: number;
    numNodes: number;
    numEdges: number;
}

/**
 * Uniform parameter block shared by the WGSL kernels (48 bytes).
 * Mixed u32/f32, all 4-byte aligned:
 *   [numNodes, numEdges, adjustSizes, linLogMode,
 *    outbound, strongGravity, scalingRatio, gravity,
 *    slowDown, attractionCoefficient, theta, pad]
 *
 * attractionCoefficient is the reference's
 * `outboundAttractionDistribution ? outboundAttCompensation : 1`.
 */
export function packParams(
    opts: ForceAtlas2Options,
    numNodes: number,
    numEdges: number,
    attractionCoefficient: number,
): ArrayBuffer {
    const buf = new ArrayBuffer(48);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    u32[0] = numNodes;
    u32[1] = numEdges;
    u32[2] = opts.adjustSizes ? 1 : 0;
    u32[3] = opts.linLogMode ? 1 : 0;
    u32[4] = opts.outboundAttractionDistribution ? 1 : 0;
    u32[5] = opts.strongGravityMode ? 1 : 0;
    f32[6] = opts.scalingRatio;
    f32[7] = opts.gravity;
    f32[8] = opts.slowDown;
    f32[9] = attractionCoefficient;
    f32[10] = opts.barnesHutTheta;
    f32[11] = 0;
    return buf;
}

/**
 * Convert a graph into typed arrays suitable for GPU upload.
 *
 * Mass follows graphology's convention (1 + weighted degree) unless the
 * node carries an explicit mass. Edge weights are pre-exponentiated with
 * edgeWeightInfluence. A CSR adjacency is built so the apply kernel gathers
 * each node's incident edge forces in O(degree) without atomics.
 */
export function processGraphData(graph: IGraph, opts: ForceAtlas2Options): GraphArrays {
    const numNodes = graph.nodes.length;
    const numEdges = graph.edges.length;

    const nodeArr = new Float32Array(numNodes * NODE_FIELDS);
    const edgeBuf = new ArrayBuffer(Math.max(numEdges, 1) * EDGE_FIELDS * 4);
    const edgeU32 = new Uint32Array(edgeBuf);
    const edgeF32 = new Float32Array(edgeBuf);

    const index: Record<string, number> = Object.create(null);
    for (let i = 0; i < numNodes; i++) {
        index[graph.nodes[i].name] = i;
    }

    for (let i = 0; i < numNodes; i++) {
        const n = graph.nodes[i];
        const off = i * NODE_FIELDS;
        nodeArr[off + GPU_NODE_X] = n.x ?? defaultNodeX(i);
        nodeArr[off + GPU_NODE_Y] = n.y ?? defaultNodeY(i);
        nodeArr[off + GPU_NODE_DX] = 0;
        nodeArr[off + GPU_NODE_DY] = 0;
        nodeArr[off + GPU_NODE_MASS] = n.mass ?? 1; // degree added below
        nodeArr[off + GPU_NODE_CONVERGENCE] = 1;
        nodeArr[off + GPU_NODE_SIZE] = n.size ?? 1;
        nodeArr[off + GPU_NODE_FIXED] = n.fixed ? 1 : 0;
    }

    const degree = new Uint32Array(numNodes);
    for (let i = 0; i < numEdges; i++) {
        const e = graph.edges[i];
        const si = index[e.source];
        const ti = index[e.target];
        const w = e.weight ?? 1;

        edgeU32[i * EDGE_FIELDS] = si;
        edgeU32[i * EDGE_FIELDS + 1] = ti;
        edgeF32[i * EDGE_FIELDS + 2] = Math.pow(w, opts.edgeWeightInfluence);

        // mass = 1 + weighted degree (graphology convention), f32 rounding
        // per step; skipped when the caller fixed the mass
        if (graph.nodes[si].mass === undefined) nodeArr[si * NODE_FIELDS + GPU_NODE_MASS] += w;
        if (graph.nodes[ti].mass === undefined) nodeArr[ti * NODE_FIELDS + GPU_NODE_MASS] += w;

        degree[si]++;
        degree[ti]++;
    }

    // CSR adjacency
    const csrOffsets = new Uint32Array(numNodes + 1);
    for (let i = 0; i < numNodes; i++) {
        csrOffsets[i + 1] = csrOffsets[i] + degree[i];
    }
    const csrEntries = new Uint32Array(Math.max(csrOffsets[numNodes], 1));
    const cursor = new Uint32Array(numNodes);

    for (let ei = 0; ei < numEdges; ei++) {
        const si = edgeU32[ei * EDGE_FIELDS];
        const ti = edgeU32[ei * EDGE_FIELDS + 1];

        csrEntries[csrOffsets[si] + cursor[si]] = ei;
        cursor[si]++;

        csrEntries[csrOffsets[ti] + cursor[ti]] = ei | CSR_DIR_BIT;
        cursor[ti]++;
    }

    // Average mass, used by outboundAttractionDistribution
    let outboundAttCompensation = 0;
    for (let i = 0; i < numNodes; i++) {
        outboundAttCompensation += nodeArr[i * NODE_FIELDS + GPU_NODE_MASS];
    }
    outboundAttCompensation /= numNodes || 1;

    return {
        nodeArr,
        edgeBuf,
        csrOffsets,
        csrEntries,
        outboundAttCompensation,
        numNodes,
        numEdges,
    };
}
