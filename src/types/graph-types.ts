export interface INode {
    name: string;
    x?: number;
    y?: number;
    size?: number;
    mass?: number;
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
    adjustSizes: boolean;
    barnesHutTheta: number;
    outboundAttractionDistribution: boolean;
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
    barnesHutTheta: 1.2,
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

export type Backend = "webgpu" | "webgl2";

export interface NodeLayout {
    x: number;
    y: number;
}

export interface ForceAtlas2Result {
    nodes: NodeLayout[];
    backend: Backend;
}

export const NODE_FIELDS = 7;
export const EDGE_FIELDS = 3;
