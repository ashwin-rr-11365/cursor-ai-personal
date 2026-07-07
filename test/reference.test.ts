/**
 * Validates that src/forceatlas2/reference.ts is a faithful port of
 * graphology's iterate.js:
 *
 *  1. iterate-level: identical NodeMatrix/EdgeMatrix through N iterations of
 *     both implementations must produce bit-identical Float32Array output,
 *     for every option combination.
 *  2. pipeline-level: forceAtlas2CPU on an IGraph must equal the published
 *     graphology-layout-forceatlas2 package run on the equivalent
 *     graphology Graph (validates the mass/weight/position conventions in
 *     graphToMatrices too).
 */

import graphologyIterate from "graphology-layout-forceatlas2/iterate.js";
import forceAtlas2Lib from "graphology-layout-forceatlas2";
import Graph from "graphology";

import { iterate as portedIterate, graphToMatrices, forceAtlas2CPU, PPN, NODE_X, NODE_Y } from "../src/forceatlas2/reference";
import { DEFAULT_OPTIONS, ForceAtlas2Options, IGraph } from "../src/types/graph-types";
import { randomGraph } from "./util";

let failures = 0;

function check(name: string, cond: boolean, detail = ""): void {
    if (cond) {
        console.log(`  ok    ${name}`);
    } else {
        failures++;
        console.error(`  FAIL  ${name} ${detail}`);
    }
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
    let m = 0;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i] - b[i]);
        if (!Number.isFinite(d)) return Infinity;
        m = Math.max(m, d);
    }
    return m;
}

const OPTION_CASES: Array<{ name: string; opts: Partial<ForceAtlas2Options> }> = [
    { name: "defaults", opts: {} },
    { name: "linLogMode", opts: { linLogMode: true } },
    { name: "outboundAttractionDistribution", opts: { outboundAttractionDistribution: true } },
    { name: "adjustSizes", opts: { adjustSizes: true } },
    { name: "strongGravityMode", opts: { strongGravityMode: true } },
    { name: "barnesHut theta=0.5", opts: { barnesHutOptimize: true, barnesHutTheta: 0.5 } },
    { name: "barnesHut theta=1.2", opts: { barnesHutOptimize: true, barnesHutTheta: 1.2 } },
    { name: "edgeWeightInfluence=0", opts: { edgeWeightInfluence: 0 } },
    { name: "edgeWeightInfluence=2.5", opts: { edgeWeightInfluence: 2.5 } },
    { name: "linLog+outbound+adjustSizes", opts: { linLogMode: true, outboundAttractionDistribution: true, adjustSizes: true } },
    { name: "barnesHut+adjustSizes+strongGravity", opts: { barnesHutOptimize: true, adjustSizes: true, strongGravityMode: true } },
    { name: "scaled (slowDown=5, gravity=0.05, scalingRatio=10)", opts: { slowDown: 5, gravity: 0.05, scalingRatio: 10 } },
];

const ITERATIONS = 20;

function runIterateLevel(): void {
    console.log("iterate-level parity vs graphology iterate.js");

    const graph = randomGraph({
        seed: 1234,
        numNodes: 150,
        numEdges: 400,
        fixedRatio: 0.1,
        randomWeights: true,
        randomSizes: true,
    });

    for (const { name, opts } of OPTION_CASES) {
        const options: ForceAtlas2Options = { ...DEFAULT_OPTIONS, ...opts };

        const base = graphToMatrices(graph);
        const mineNodes = base.nodeMatrix.slice();
        const theirNodes = base.nodeMatrix.slice();
        const mineEdges = base.edgeMatrix.slice();
        const theirEdges = base.edgeMatrix.slice();

        for (let i = 0; i < ITERATIONS; i++) {
            portedIterate(options, mineNodes, mineEdges);
            (graphologyIterate as any)(options, theirNodes, theirEdges);
        }

        const diff = maxAbsDiff(mineNodes, theirNodes);
        check(name, diff === 0, `maxAbsDiff=${diff}`);
    }
}

function runPipelineLevel(): void {
    console.log("pipeline-level parity vs graphology-layout-forceatlas2 package");

    const igraph: IGraph = randomGraph({
        seed: 99,
        numNodes: 120,
        numEdges: 300,
        fixedRatio: 0.05,
        randomWeights: true,
        randomSizes: true,
    });

    const g = new (Graph as any)({ multi: true, type: "undirected" });
    for (const n of igraph.nodes) {
        g.addNode(n.name, { x: n.x, y: n.y, size: n.size, fixed: n.fixed });
    }
    for (const e of igraph.edges) {
        g.addEdge(e.source, e.target, { weight: e.weight });
    }

    const cases: Array<{ name: string; opts: Partial<ForceAtlas2Options> }> = [
        { name: "defaults", opts: {} },
        { name: "adjustSizes+linLog", opts: { adjustSizes: true, linLogMode: true } },
        { name: "outbound+strongGravity", opts: { outboundAttractionDistribution: true, strongGravityMode: true } },
        { name: "barnesHut", opts: { barnesHutOptimize: true } },
        { name: "edgeWeightInfluence=1.7", opts: { edgeWeightInfluence: 1.7 } },
    ];

    for (const { name, opts } of cases) {
        const options: ForceAtlas2Options = { ...DEFAULT_OPTIONS, ...opts, iterations: ITERATIONS };

        const theirPositions = (forceAtlas2Lib as any)(g, {
            iterations: ITERATIONS,
            getEdgeWeight: "weight",
            settings: {
                adjustSizes: options.adjustSizes,
                barnesHutOptimize: options.barnesHutOptimize,
                barnesHutTheta: options.barnesHutTheta,
                edgeWeightInfluence: options.edgeWeightInfluence,
                gravity: options.gravity,
                linLogMode: options.linLogMode,
                outboundAttractionDistribution: options.outboundAttractionDistribution,
                scalingRatio: options.scalingRatio,
                slowDown: options.slowDown,
                strongGravityMode: options.strongGravityMode,
            },
        });

        const mine = forceAtlas2CPU(igraph, options);

        let worst = 0;
        igraph.nodes.forEach((n, i) => {
            const theirs = theirPositions[n.name];
            const dx = Math.abs(mine[i * PPN + NODE_X] - theirs.x);
            const dy = Math.abs(mine[i * PPN + NODE_Y] - theirs.y);
            if (!Number.isFinite(dx) || !Number.isFinite(dy)) worst = Infinity;
            else worst = Math.max(worst, dx, dy);
        });
        check(name, worst === 0, `maxAbsDiff=${worst}`);
    }
}

runIterateLevel();
runPipelineLevel();

if (failures > 0) {
    console.error(`\n${failures} test(s) failed`);
    process.exit(1);
}
console.log("\nreference tests passed");
