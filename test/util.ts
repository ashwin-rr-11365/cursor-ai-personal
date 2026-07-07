import { IGraph } from "../src/types/graph-types";

/** Deterministic PRNG (mulberry32) so every test run sees the same graph. */
export function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

export interface RandomGraphSpec {
    seed: number;
    numNodes: number;
    numEdges: number;
    /** Fraction of nodes marked fixed. */
    fixedRatio?: number;
    /** Random weights in [0.5, 3) instead of all 1. */
    randomWeights?: boolean;
    /** Random sizes in [1, 6) instead of all 1. */
    randomSizes?: boolean;
}

/** Random graph with explicit positions (both impls must start identically). */
export function randomGraph(spec: RandomGraphSpec): IGraph {
    const rng = mulberry32(spec.seed);
    const nodes = [];
    for (let i = 0; i < spec.numNodes; i++) {
        nodes.push({
            name: `n${i}`,
            x: Math.fround((rng() - 0.5) * 200),
            y: Math.fround((rng() - 0.5) * 200),
            size: spec.randomSizes ? Math.fround(1 + rng() * 5) : 1,
            fixed: spec.fixedRatio ? rng() < spec.fixedRatio : false,
        });
    }
    const edges = [];
    for (let i = 0; i < spec.numEdges; i++) {
        const s = Math.floor(rng() * spec.numNodes);
        let t = Math.floor(rng() * spec.numNodes);
        if (t === s) t = (t + 1) % spec.numNodes; // no self-loops
        edges.push({
            source: `n${s}`,
            target: `n${t}`,
            weight: spec.randomWeights ? Math.fround(0.5 + rng() * 2.5) : 1,
        });
    }
    return { nodes, edges };
}

export interface Diff {
    maxAbs: number;
    maxRel: number;
    nans: number;
}

/**
 * Compare two position lists. maxRel is the max absolute difference
 * normalised by the bounding-box diagonal of `a` (scale-free measure).
 */
export function comparePositions(a: Array<[number, number]>, b: Array<[number, number]>): Diff {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of a) {
        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
    }
    const diagonal = Math.hypot(maxX - minX, maxY - minY) || 1;

    let maxAbs = 0;
    let nans = 0;
    for (let i = 0; i < a.length; i++) {
        const dx = Math.abs(a[i][0] - b[i][0]);
        const dy = Math.abs(a[i][1] - b[i][1]);
        if (!Number.isFinite(dx) || !Number.isFinite(dy)) {
            nans++;
            continue;
        }
        maxAbs = Math.max(maxAbs, dx, dy);
    }
    return { maxAbs, maxRel: maxAbs / diagonal, nans };
}
