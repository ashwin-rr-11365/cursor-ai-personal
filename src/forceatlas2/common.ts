import {
    IGraph,
    ForceAtlas2Options,
    NODE_FIELDS,
    EDGE_FIELDS,
} from "../types/graph-types";

export interface GraphArrays {
    nodeArr: Float32Array;
    edgeArr: Uint32Array;
    /** CSR offsets: length = numNodes + 1 */
    csrOffsets: Uint32Array;
    /** CSR edge indices (into original edge array) */
    csrEdges: Uint32Array;
    /** CSR direction flags: 0 = source, 1 = target */
    csrDirs: Uint32Array;
}

/**
 * Pack ForceAtlas2 options into a Float32Array aligned to 16 bytes
 * (vec4 alignment for both WGSL uniform blocks and std140 UBOs).
 */
export function packOptions(opts: ForceAtlas2Options): Float32Array {
    return new Float32Array([
        opts.adjustSizes ? 1.0 : 0.0,
        opts.barnesHutTheta,
        opts.outboundAttractionDistribution ? 1.0 : 0.0,
        opts.barnesHutOptimize ? 1.0 : 0.0,
        opts.scalingRatio,
        opts.gravity,
        opts.strongGravityMode ? 1.0 : 0.0,
        opts.edgeWeightInfluence,
        opts.linLogMode ? 1.0 : 0.0,
        opts.slowDown,
        0.0, // padding to align to 12 floats (3 x vec4)
        0.0,
    ]);
}

/**
 * Convert a graph into typed arrays suitable for GPU upload.
 *
 * Per-node layout (7 floats, 28 bytes):
 *   [x, y, dx, dy, mass, convergence, size]
 *
 * Per-edge layout (3 uint32, 12 bytes):
 *   [sourceIndex, targetIndex, weight]
 *
 * Additionally builds a CSR (compressed-sparse-row) adjacency so the
 * apply-attraction shader iterates only edges incident to a given node
 * instead of scanning all edges (O(degree) vs O(E) per thread).
 */
export function processGraphData(graph: IGraph): GraphArrays {
    const numNodes = graph.nodes.length;
    const numEdges = graph.edges.length;

    const nodeArr = new Float32Array(numNodes * NODE_FIELDS);
    const edgeArr = new Uint32Array(numEdges * EDGE_FIELDS);

    const index: Record<string, number> = Object.create(null);
    for (let i = 0; i < numNodes; i++) {
        index[graph.nodes[i].name] = i;
    }

    // Seed node positions with deterministic spread
    for (let i = 0; i < numNodes; i++) {
        const n = graph.nodes[i];
        const off = i * NODE_FIELDS;
        nodeArr[off] = n.x ?? i + 1;
        nodeArr[off + 1] = n.y ?? i + 2;
        nodeArr[off + 2] = 0; // dx
        nodeArr[off + 3] = 0; // dy
        nodeArr[off + 4] = n.mass ?? 1; // mass (will be incremented by edges below)
        nodeArr[off + 5] = 1; // convergence
        nodeArr[off + 6] = n.size ?? 1; // size
    }

    // Build degree counts while populating edge array
    const degree = new Uint32Array(numNodes);
    for (let i = 0; i < numEdges; i++) {
        const e = graph.edges[i];
        const si = index[e.source];
        const ti = index[e.target];
        const w = e.weight ?? 1;

        edgeArr[i * EDGE_FIELDS] = si;
        edgeArr[i * EDGE_FIELDS + 1] = ti;
        edgeArr[i * EDGE_FIELDS + 2] = w;

        nodeArr[si * NODE_FIELDS + 4] += w;
        nodeArr[ti * NODE_FIELDS + 4] += w;

        degree[si]++;
        degree[ti]++;
    }

    // Build CSR adjacency
    const csrOffsets = new Uint32Array(numNodes + 1);
    for (let i = 0; i < numNodes; i++) {
        csrOffsets[i + 1] = csrOffsets[i] + degree[i];
    }
    const totalEntries = csrOffsets[numNodes];
    const csrEdges = new Uint32Array(totalEntries);
    const csrDirs = new Uint32Array(totalEntries);
    const cursor = new Uint32Array(numNodes);

    for (let ei = 0; ei < numEdges; ei++) {
        const si = edgeArr[ei * EDGE_FIELDS];
        const ti = edgeArr[ei * EDGE_FIELDS + 1];

        // source side
        const sOff = csrOffsets[si] + cursor[si];
        csrEdges[sOff] = ei;
        csrDirs[sOff] = 0;
        cursor[si]++;

        // target side
        const tOff = csrOffsets[ti] + cursor[ti];
        csrEdges[tOff] = ei;
        csrDirs[tOff] = 1;
        cursor[ti]++;
    }

    return { nodeArr, edgeArr, csrOffsets, csrEdges, csrDirs };
}
