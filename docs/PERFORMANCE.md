# ForceAtlas2 GPU — Performance Analysis

Analysis of the original `forceAtlas2LayoutGPU` WebGPU implementation, the
bottlenecks found, and how the current implementation
(`src/forceatlas2/webgpu.ts`) addresses each of them. The reference for
semantics throughout is graphology's
[iterate.js](https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js).

## 1. Bottlenecks in the original implementation

### 1.1 O(N·E) attraction scatter (the dominant cost)

The original `applyAttractionForce` shader ran **one thread per node and
scanned every edge**:

```wgsl
for (var i = 0u; i < arrayLength(&edges); i++) {
    let edge = edges[i];
    if (edge.s == nodeIndex) { ... }
    if (edge.t == nodeIndex) { ... }
}
```

That is N × E global-memory reads per iteration purely to route per-edge
forces to their two endpoints. For a modest 10 000-node / 50 000-edge graph
that's 5×10⁸ uncached reads per iteration — orders of magnitude more work
than the actual force computation.

**Fix:** a CSR (compressed-sparse-row) adjacency is built once on the CPU.
The apply kernel walks only the node's own incident-edge slice —
O(degree) per thread, O(E) total, with no atomics and therefore fully
deterministic output.

### 1.2 Uncached O(N²) repulsion reads

Every thread read every other node's full 28-byte record straight from
global memory (N² strided struct reads). GPUs hide this badly: the loop is
memory-bound, not compute-bound.

**Fix:** tiled shared-memory repulsion. Each 256-thread workgroup stages a
tile of `(x, y, mass, size)` as a single `vec4f` in workgroup memory;
all 256 threads then iterate the tile from on-chip memory. Global traffic
drops by ~256× and becomes coalesced. This is the standard n-body tiling
pattern and typically gives a 5–20× kernel speedup on discrete GPUs.

### 1.3 No Barnes-Hut — O(N²) was the only choice

The reference's headline optimisation (`barnesHutOptimize`, O(N log N))
was absent, so large graphs paid full quadratic cost.

**Fix:** Barnes-Hut mode is now supported. The quadtree is built on the CPU
each iteration (the reference's exact region builder, shared with the CPU
port) and uploaded as a flat region array; the GPU walks it with the
reference's stack-free `firstChild`/`nextSibling` link traversal — one
thread per node. This costs one GPU→CPU position round-trip per iteration,
which is why it's opt-in exactly like the reference: below ~10–20k nodes
the tiled exact kernel wins; above, the O(N log N) asymptotics dominate.

### 1.4 One submit + five passes per iteration

The original called `device.queue.submit()` 200 times (once per iteration)
and opened **five** compute passes per iteration (repulsion, gravity,
attraction, apply-attraction, apply). Submit and pass overhead is
microseconds each, but at 200 iterations × 5 passes it adds milliseconds of
pure CPU/driver overhead — and worse, per-iteration submits prevent the
driver from pipelining iterations back-to-back.

**Fix:**
- Gravity is fused into the repulsion kernel (it needs the same inputs).
- The separate apply-attraction pass is gone (CSR gather happens in apply).
- 3 dispatches share **one** compute pass per iteration (WebGPU compute
  passes have per-dispatch usage scopes, so ordering is still guaranteed).
- Up to 50 iterations are encoded into a single command buffer: 200
  iterations = 4 submits, one readback at the very end.

### 1.5 Redundant clears and buffers

`clearBuffer(forceBuffer)` ran every iteration, and dedicated
`zeroBuffer`/debug buffers were allocated in the production path. The
ping-pong `nodesBufferIn/Out` pair doubled node memory and forced two
bind groups per pipeline.

**Fix:** both force kernels write every slot of their output buffers
unconditionally, so nothing is ever cleared. The apply kernel only writes
its own node, so a **single** node buffer suffices (dispatch ordering
provides the needed write→read ordering) — ping-pong removed entirely.
Debug plumbing is gone; all buffers are destroyed after the run.

### 1.6 Per-thread option branching and per-iteration `pow()`

Options were read from a uniform inside hot loops, and the attraction
shader computed `pow(weight, edgeWeightInfluence)` per edge per iteration —
a value that never changes across iterations.

**Fix:** boolean options are baked into the WGSL source as `const` at
pipeline-creation time (they cannot change mid-run), so the compiler
dead-code-eliminates unused branches. `weight^edgeWeightInfluence` is
precomputed once on the CPU and stored as the edge's weight.

### 1.7 Workgroup size 64

64 threads/workgroup underutilises most GPUs for memory-bound kernels.
Now 256, which also sets the shared-memory tile size (4 KB — well under
the 16 KB minimum guarantee).

### 1.8 Readback and API misuse

- `new Date().getTime()` timing and `Array.from(tempArr)` (copies the full
  node struct array into a boxed JS array) added CPU cost at the end.
- The promise never resolved through error paths, buffers other than the
  read buffer were never destroyed (GPU memory leak across runs).

**Fix:** single `mapAsync` readback into a typed array; every buffer is
destroyed; errors propagate.

## 2. Correctness issues found in the original (fixed)

These aren't performance items but changed results:

1. **`strongGravityMode` was always on:** the flag was packed as
   `foptions.strongGravityMode ? 1.0 : 0.1` and tested with `> 0.0` in the
   shader — `0.1 > 0` is true, so weak gravity was unreachable.
2. **Attraction ignored almost every option:** `linLogMode` /
   `outboundAttractionDistribution` / `adjustSizes` were never applied, and
   edge weights were stored as `u32`, truncating fractional weights.
3. **Degenerate default positions:** nodes were seeded on the diagonal
   (`x=i+1, y=i+2`). All initial forces are then collinear, so the layout
   can collapse to a line. Defaults now follow a phyllotaxis spiral
   (deterministic, no three nodes collinear).
4. **Missing reference features:** Barnes-Hut, anti-collision
   (`adjustSizes`, incl. the MAX_FORCE cap and the fixed 0.1 speed factor),
   outbound attraction compensation, `edgeWeightInfluence` on the CPU-side
   convention, fixed nodes — all now implemented in both GPU backends
   (Barnes-Hut: WebGPU + CPU; WebGL2 falls back to exact repulsion with a
   warning since per-iteration readbacks stall its pipeline).
5. **Mass convention:** mass = 1 + *weighted* degree, accumulated with f32
   rounding, exactly like graphology's `helpers.js`.

## 3. Cost model, before vs after

Per iteration, N nodes / E edges / d̄ average degree:

| Stage | Original | Current |
|---|---|---|
| Repulsion | O(N²) uncoalesced global reads | O(N²), tiled: N²/256 coalesced global reads, rest on-chip — or O(N log N) Barnes-Hut |
| Gravity | separate O(N) pass | fused into repulsion (free) |
| Attraction | O(E) + O(N·E) scatter pass | O(E) compute + O(E) CSR gather |
| Buffer clears | 1 clearBuffer/iter | none |
| Compute passes | 5 | 1 (3 dispatches) |
| Submits (200 iters) | 200 | 4 (exact mode) |
| CPU syncs | end of run | end of run (exact) / 1 per iter (Barnes-Hut, inherent) |
| Node buffers | 2 (ping-pong) | 1 |
| Determinism | atomic-free but N·E scatter | atomic-free, bitwise deterministic (verified by test) |

## 4. Verification

- `npm run test:reference` — the CPU port (`src/forceatlas2/reference.ts`)
  is **bit-identical** to the published `graphology-layout-forceatlas2`
  package across 12 option combinations at the iterate level, and across 5
  configurations through the full pipeline (validates the mass/weight/
  position conventions too).
- `npm run test:gpu` — WebGPU and WebGL2 backends run in headless Chromium
  and are compared against the CPU reference for every option combination.
  Because ForceAtlas2 is chaotic (f32 summation-order differences grow
  ~5–10× per iteration), semantic comparisons run at 3–5 iterations where
  real logic errors show up as order-1 relative error while legitimate
  drift stays under ~1e-3 of the layout diagonal. Long-run stability,
  fixed-node immobility (bit-exact) and bitwise determinism of the WebGPU
  backend are asserted separately.
- `npm run bench` — sizing harness (`node test/bench.cjs 1000 5000 20000`).
  Note that containers use SwiftShader (software GPU); run on real
  hardware for meaningful absolute numbers.
