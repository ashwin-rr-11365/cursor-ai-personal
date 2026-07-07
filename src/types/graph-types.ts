export interface INode {
    name: string;
    x?: number;
    y?: number;
    size?: number;
    /**
     * Explicit mass. When omitted, mass follows graphology's convention:
     * 1 + weighted degree.
     */
    mass?: number;
    /** Fixed nodes accumulate forces but never move. */
    fixed?: boolean;
}

export interface IEdge {
    source: string;
    target: string;
    weight?: number;
}

export interface IGraph {
    nodes: INode[];
    edges: IEdge[];
}

export interface ForceAtlas2Options {
    /** Anti-collision mode: repulsion/attraction account for node sizes. */
    adjustSizes: boolean;
    /** Barnes-Hut approximation accuracy (higher = faster, less accurate). */
    barnesHutTheta: number;
    /** Distribute attraction along outbound edges (hubs attract less). */
    outboundAttractionDistribution: boolean;
    /** Approximate repulsion with a quadtree: O(N log N) instead of O(N²). */
    barnesHutOptimize: boolean;
    scalingRatio: number;
    gravity: number;
    strongGravityMode: boolean;
    edgeWeightInfluence: number;
    linLogMode: boolean;
    slowDown: number;
    iterations?: number;
}

export const DEFAULT_OPTIONS: ForceAtlas2Options = {
    adjustSizes: false,
    barnesHutTheta: 0.5,
    outboundAttractionDistribution: false,
    barnesHutOptimize: false,
    scalingRatio: 1.0,
    gravity: 1.0,
    strongGravityMode: false,
    edgeWeightInfluence: 1.0,
    linLogMode: false,
    slowDown: 1.0,
    iterations: 200,
};

export type Backend = "webgpu" | "webgl2" | "cpu";

export interface NodeLayout {
    x: number;
    y: number;
}

export interface ForceAtlas2Result {
    nodes: NodeLayout[];
    backend: Backend;
}

/**
 * GPU node layout (8 × f32 = 32 bytes, two vec4s):
 *   [x, y, dx, dy, mass, convergence, size, fixed]
 * dx/dy hold the previous iteration's applied displacement (the reference's
 * "old_dx/old_dy" at the start of an iteration).
 */
export const NODE_FIELDS = 8;
/** GPU edge layout: [source: u32, target: u32, ewc: f32] (12 bytes). */
export const EDGE_FIELDS = 3;
