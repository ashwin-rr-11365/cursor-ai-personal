# forceatlas2-gpu

ForceAtlas2 graph layout with full
[graphology](https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js)
feature parity, running on **WebGPU** (compute shaders), **WebGL2**
(GPGPU fragment passes) or the **CPU** (faithful reference port), behind one
auto-detecting API.

## Usage

```typescript
import { forceAtlas2Layout } from "./src";

const result = await forceAtlas2Layout({
    graph: {
        nodes: [{ name: "a" }, { name: "b", fixed: true, size: 2 }],
        edges: [{ source: "a", target: "b", weight: 1.5 }],
    },
    options: {
        iterations: 200,
        scalingRatio: 2,
        gravity: 1,
        barnesHutOptimize: false,
        adjustSizes: false,
        linLogMode: false,
        outboundAttractionDistribution: false,
        strongGravityMode: false,
        edgeWeightInfluence: 1,
        slowDown: 1,
    },
    // backend: "webgpu" | "webgl2" | "cpu"   // optional, auto-detects
});

result.nodes;   // [{ x, y }, ...]
result.backend; // which backend actually ran
```

Nodes may carry `x`, `y`, `size`, `mass`, `fixed`; edges may carry `weight`.
Unset positions are seeded deterministically on a phyllotaxis spiral. Mass
defaults to graphology's convention (1 + weighted degree).

## Feature matrix

| Option | WebGPU | WebGL2 | CPU |
|---|---|---|---|
| linLogMode | ✅ | ✅ | ✅ |
| outboundAttractionDistribution | ✅ | ✅ | ✅ |
| adjustSizes (anti-collision + MAX_FORCE) | ✅ | ✅ | ✅ |
| edgeWeightInfluence | ✅ | ✅ | ✅ |
| strongGravityMode / gravity | ✅ | ✅ | ✅ |
| slowDown / scalingRatio | ✅ | ✅ | ✅ |
| fixed nodes | ✅ | ✅ | ✅ |
| barnesHutOptimize (θ) | ✅ | falls back to exact¹ | ✅ |

¹ Barnes-Hut needs a position readback per iteration to rebuild the
quadtree; on WebGL2 that synchronous `readPixels` stalls the pipeline, so
the flag falls back to exact O(N²) repulsion with a console warning.

## How it works

- **WebGPU** (`src/forceatlas2/webgpu.ts`): 3 compute dispatches per
  iteration — tiled shared-memory repulsion+gravity (or Barnes-Hut region
  traversal), per-edge attraction, CSR-gather apply. No atomics: output is
  bitwise deterministic. Option flags are baked into the WGSL at pipeline
  creation; up to 50 iterations are encoded per command buffer.
- **WebGL2** (`src/forceatlas2/webgl2.ts`): the same math as fragment
  passes over float textures with ping-pong FBOs.
- **CPU** (`src/forceatlas2/reference.ts`): line-for-line port of
  graphology's `iterate.js` — verified bit-identical against the published
  package, and used as ground truth for the GPU tests.

See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for the bottleneck analysis
of the original implementation and the cost model of the current one.

## Development

```bash
npm install
npm run typecheck
npm test            # reference parity + GPU correctness (headless Chromium)
npm run bench       # timing harness (real GPU recommended)
```
