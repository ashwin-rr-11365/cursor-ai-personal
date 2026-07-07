/**
 * GPU correctness tests: run the WebGPU and WebGL2 backends in headless
 * Chromium (SwiftShader) and compare their output against the CPU reference,
 * which is itself verified bit-exact against graphology (reference.test.ts).
 *
 * GPU float math is f32 with different summation orders than the CPU's
 * f64-computed / f32-stored reference, so positions drift slightly per
 * iteration; comparisons use a tolerance relative to the layout's
 * bounding-box diagonal.
 */

const path = require("path");
const http = require("http");
const esbuild = require("esbuild");
const { chromium } = require("playwright-core");

const ROOT = path.resolve(__dirname, "..");

function findChromium() {
    if (process.env.CHROMIUM_PATH) return process.env.CHROMIUM_PATH;
    const fs = require("fs");
    const base = process.env.PLAYWRIGHT_BROWSERS_PATH || "/opt/pw-browsers";
    if (fs.existsSync(base)) {
        for (const dir of fs.readdirSync(base)) {
            if (!dir.startsWith("chromium-")) continue;
            const p = path.join(base, dir, "chrome-linux", "chrome");
            if (fs.existsSync(p)) return p;
        }
    }
    throw new Error("Chromium not found — set CHROMIUM_PATH or PLAYWRIGHT_BROWSERS_PATH");
}
const CHROMIUM = findChromium();

// ── Test graph (mirror of test/util.ts randomGraph, kept in CJS) ─────

function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function fround(x) {
    return Math.fround(x);
}

function randomGraph({ seed, numNodes, numEdges, fixedRatio = 0, randomWeights = false, randomSizes = false }) {
    const rng = mulberry32(seed);
    const nodes = [];
    for (let i = 0; i < numNodes; i++) {
        nodes.push({
            name: `n${i}`,
            x: fround((rng() - 0.5) * 200),
            y: fround((rng() - 0.5) * 200),
            size: randomSizes ? fround(1 + rng() * 5) : 1,
            fixed: fixedRatio ? rng() < fixedRatio : false,
        });
    }
    const edges = [];
    for (let i = 0; i < numEdges; i++) {
        const s = Math.floor(rng() * numNodes);
        let t = Math.floor(rng() * numNodes);
        if (t === s) t = (t + 1) % numNodes;
        edges.push({
            source: `n${s}`,
            target: `n${t}`,
            weight: randomWeights ? fround(0.5 + rng() * 2.5) : 1,
        });
    }
    return { nodes, edges };
}

function comparePositions(a, b) {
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

// ── Cases ─────────────────────────────────────────────────────────────

const GRAPH = randomGraph({
    seed: 4242,
    numNodes: 150,
    numEdges: 350,
    fixedRatio: 0.1,
    randomWeights: true,
    randomSizes: true,
});

const NO_EDGES_GRAPH = randomGraph({ seed: 7, numNodes: 12, numEdges: 0 });

/**
 * ForceAtlas2 dynamics are chaotic: a 1-ulp f32 difference grows ~5-10× per
 * iteration, so semantic comparisons run at 3-5 iterations where a real
 * logic error (wrong formula/sign/mass) still shows up as an order-1
 * relative difference, while legitimate summation-order drift stays under
 * ~1e-3. A separate 20-iteration case checks long-run stability (finite,
 * fixed nodes immobile, deterministic) without position comparison.
 */
const CASES = [
    { name: "defaults (3 iters, tight)", opts: { iterations: 3 }, tol: 1e-4 },
    { name: "defaults", opts: { iterations: 5 }, tol: 5e-3 },
    { name: "linLog + outbound", opts: { iterations: 5, linLogMode: true, outboundAttractionDistribution: true }, tol: 5e-3 },
    { name: "adjustSizes", opts: { iterations: 5, adjustSizes: true }, tol: 5e-3 },
    { name: "strongGravity scaled", opts: { iterations: 5, strongGravityMode: true, scalingRatio: 4, slowDown: 2, gravity: 0.5 }, tol: 5e-3 },
    { name: "edgeWeightInfluence 2.5", opts: { iterations: 5, edgeWeightInfluence: 2.5 }, tol: 5e-3 },
    { name: "all-on (adjustSizes+linLog+outbound+strongGravity)", opts: { iterations: 5, adjustSizes: true, linLogMode: true, outboundAttractionDistribution: true, strongGravityMode: true }, tol: 5e-3 },
    { name: "no edges", opts: { iterations: 5 }, graph: NO_EDGES_GRAPH, tol: 1e-4 },
    // Barnes-Hut: WebGPU only (WebGL2 intentionally falls back to exact).
    // The uploaded tree is f32 while the CPU walks it in f64, so borderline
    // opening tests can flip — slightly looser tolerance.
    { name: "barnesHut", opts: { iterations: 5, barnesHutOptimize: true, barnesHutTheta: 0.5 }, tol: 1e-2, backends: ["webgpu"] },
    { name: "barnesHut theta=1.2 + adjustSizes", opts: { iterations: 5, barnesHutOptimize: true, barnesHutTheta: 1.2, adjustSizes: true }, tol: 1e-2, backends: ["webgpu"] },
];

// ── Harness ───────────────────────────────────────────────────────────

let failures = 0;
function check(name, cond, detail = "") {
    if (cond) console.log(`  ok    ${name}${detail ? `  (${detail})` : ""}`);
    else {
        failures++;
        console.error(`  FAIL  ${name} ${detail}`);
    }
}

(async () => {
    const bundle = esbuild.buildSync({
        entryPoints: [path.join(ROOT, "test", "gpu-page.ts")],
        bundle: true,
        format: "iife",
        write: false,
        logLevel: "warning",
    });
    const js = bundle.outputFiles[0].text;
    const html = `<!doctype html><html><head><title>fa2 gpu test</title></head><body><script>${js}</script></body></html>`;

    const server = http.createServer((req, res) => {
        res.setHeader("Content-Type", "text/html");
        res.end(html);
    });
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const port = server.address().port;

    const browser = await chromium.launch({
        executablePath: CHROMIUM,
        headless: true,
        args: [
            "--no-sandbox",
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-webgpu-adapter=swiftshader",
        ],
    });
    const page = await browser.newPage();
    page.on("console", (msg) => {
        if (msg.type() !== "error" && msg.type() !== "warning") return;
        if (msg.text().includes("GPU stall due to ReadPixels")) return; // benign SwiftShader perf note
        console.log(`  [browser ${msg.type()}] ${msg.text()}`);
    });
    page.on("pageerror", (err) => console.error("  [pageerror]", err.message));

    await page.goto(`http://127.0.0.1:${port}/`);
    await page.waitForFunction(() => window.__fa2Ready);

    const hasWebGPU = await page.evaluate(async () => {
        if (!("gpu" in navigator)) return false;
        return !!(await navigator.gpu.requestAdapter());
    });
    if (!hasWebGPU) {
        console.error("WebGPU adapter unavailable in this Chromium — cannot run GPU tests");
        process.exit(1);
    }

    const run = (graph, opts, backend) =>
        page.evaluate(
            ([g, o, b]) => window.__fa2.runBackend(g, o, b),
            [graph, opts, backend],
        );

    for (const c of CASES) {
        const graph = c.graph ?? GRAPH;
        const backends = c.backends ?? ["webgpu", "webgl2"];
        console.log(`case: ${c.name}`);

        const cpu = await run(graph, c.opts, "cpu");

        for (const backend of backends) {
            const gpu = await run(graph, c.opts, backend);
            const diff = comparePositions(cpu, gpu);
            check(
                `${backend} vs cpu`,
                diff.nans === 0 && diff.maxRel < c.tol,
                `maxRel=${diff.maxRel.toExponential(2)} maxAbs=${diff.maxAbs.toExponential(2)} nans=${diff.nans}`,
            );

            // Fixed nodes must not move, bit-exactly.
            if (graph.nodes.some((n) => n.fixed)) {
                let immobile = true;
                graph.nodes.forEach((n, i) => {
                    if (n.fixed && (gpu[i][0] !== n.x || gpu[i][1] !== n.y)) immobile = false;
                });
                check(`${backend} fixed nodes immobile`, immobile);
            }
        }
    }

    // Long-run stability: 20 iterations, every option that changes code paths.
    console.log("case: long-run stability (20 iters)");
    for (const backend of ["webgpu", "webgl2"]) {
        const gpu = await run(GRAPH, { iterations: 20, adjustSizes: true, linLogMode: true }, backend);
        const finite = gpu.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
        check(`${backend} positions finite`, finite);
        let immobile = true;
        GRAPH.nodes.forEach((n, i) => {
            if (n.fixed && (gpu[i][0] !== n.x || gpu[i][1] !== n.y)) immobile = false;
        });
        check(`${backend} fixed nodes immobile`, immobile);
    }

    // Determinism: two identical WebGPU runs must agree bitwise (no atomics).
    console.log("case: determinism");
    const a = await run(GRAPH, { iterations: 20 }, "webgpu");
    const b = await run(GRAPH, { iterations: 20 }, "webgpu");
    check(
        "webgpu bitwise deterministic",
        a.every((p, i) => p[0] === b[i][0] && p[1] === b[i][1]),
    );

    await browser.close();
    server.close();

    if (failures > 0) {
        console.error(`\n${failures} GPU test(s) failed`);
        process.exit(1);
    }
    console.log("\ngpu tests passed");
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
