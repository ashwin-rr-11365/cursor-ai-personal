/**
 * Benchmark harness: times each backend over a range of graph sizes in
 * headless Chromium.
 *
 *   npm run bench                 # default sizes
 *   node test/bench.cjs 1000 5000 20000
 *
 * NOTE: in a container this runs on SwiftShader (software rasteriser), so
 * absolute numbers are far below real-GPU performance — use this on a
 * machine with a hardware GPU for meaningful figures. Relative scaling
 * (exact vs Barnes-Hut crossover) is still indicative.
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

function randomGraph(numNodes, numEdges) {
    const rng = mulberry32(1);
    const nodes = [];
    for (let i = 0; i < numNodes; i++) {
        nodes.push({ name: `n${i}`, x: (rng() - 0.5) * 1000, y: (rng() - 0.5) * 1000 });
    }
    const edges = [];
    for (let i = 0; i < numEdges; i++) {
        const s = Math.floor(rng() * numNodes);
        let t = Math.floor(rng() * numNodes);
        if (t === s) t = (t + 1) % numNodes;
        edges.push({ source: `n${s}`, target: `n${t}` });
    }
    return { nodes, edges };
}

const ITERATIONS = 50;
const sizes = process.argv.slice(2).map(Number).filter(Boolean);
const SIZES = sizes.length ? sizes : [500, 2000];

(async () => {
    const bundle = esbuild.buildSync({
        entryPoints: [path.join(ROOT, "test", "gpu-page.ts")],
        bundle: true,
        format: "iife",
        write: false,
        logLevel: "warning",
    });
    const html = `<!doctype html><html><head><title>fa2 bench</title></head><body><script>${bundle.outputFiles[0].text}</script></body></html>`;

    const server = http.createServer((req, res) => {
        res.setHeader("Content-Type", "text/html");
        res.end(html);
    });
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const port = server.address().port;

    const browser = await chromium.launch({
        executablePath: findChromium(),
        headless: true,
        args: ["--no-sandbox", "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-webgpu-adapter=swiftshader"],
    });
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${port}/`);
    await page.waitForFunction(() => window.__fa2Ready);

    console.log(`iterations per run: ${ITERATIONS}`);
    console.log("nodes\tedges\tbackend\t\ttotal ms\tms/iter");

    for (const n of SIZES) {
        const graph = randomGraph(n, n * 3);
        const configs = [
            ["webgpu", {}],
            ["webgpu", { barnesHutOptimize: true }],
            ["webgl2", {}],
            ["cpu", {}],
            ["cpu", { barnesHutOptimize: true }],
        ];
        for (const [backend, extra] of configs) {
            const ms = await page.evaluate(
                async ([g, o, b]) => {
                    const t0 = performance.now();
                    await window.__fa2.runBackend(g, o, b);
                    return performance.now() - t0;
                },
                [graph, { iterations: ITERATIONS, ...extra }, backend],
            );
            const label = backend + (extra.barnesHutOptimize ? " (BH)" : "      ");
            console.log(`${n}\t${graph.edges.length}\t${label}\t${ms.toFixed(1)}\t\t${(ms / ITERATIONS).toFixed(2)}`);
        }
    }

    await browser.close();
    server.close();
})().catch((err) => {
    console.error(err);
    process.exit(1);
});
