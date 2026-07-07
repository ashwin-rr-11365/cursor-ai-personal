/**
 * @author ashwin.rr
 * @team APM
 * @description WebGL2 GPGPU ForceAtlas2 fallback with full graphology
 *   feature parity (adjustSizes, linLogMode, outboundAttractionDistribution,
 *   strongGravityMode, edgeWeightInfluence, fixed nodes).
 *
 * WebGL2 has no compute shaders, so GPGPU is emulated with:
 *   1. **Data textures** — node/edge/CSR data stored in RGBA32F / R32F textures.
 *   2. **Fullscreen passes** — fragment shaders read the data textures and
 *      write force / position updates to float FBOs.
 *   3. **Ping-pong FBOs** — double-buffered node state.
 *
 *   Pass structure per iteration:
 *     Pass 1 (repulsion + gravity): one fragment per node, O(N) loop.
 *     Pass 2 (attraction): one fragment per node, iterates its incident
 *       edges via CSR adjacency, additively blended onto the force texture.
 *     Pass 3 (apply): integrates forces into new node state.
 *
 * Option flags are baked into the GLSL source (they are constant per run).
 * barnesHutOptimize is NOT supported here: rebuilding the quadtree needs a
 * synchronous position readback every iteration, which stalls the WebGL
 * pipeline; the flag falls back to exact O(N²) repulsion with a warning
 * (same layout semantics, more accurate, slower for very large graphs).
 *
 * @reference https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js
 */

import {
    IGraph,
    ForceAtlas2Options,
    NODE_FIELDS,
    EDGE_FIELDS,
} from "../types/graph-types";
import { processGraphData, CSR_DIR_BIT } from "./common";

// ── GL helpers ────────────────────────────────────────────────────────

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s);
        gl.deleteShader(s);
        throw new Error(`Shader compile error: ${log}\nSource:\n${src}`);
    }
    return s;
}

function linkProgram(gl: WebGL2RenderingContext, vs: string, fs: string): WebGLProgram {
    const p = gl.createProgram()!;
    gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(p);
        gl.deleteProgram(p);
        throw new Error(`Program link error: ${log}`);
    }
    return p;
}

function createDataTexture(
    gl: WebGL2RenderingContext,
    width: number,
    height: number,
    data: Float32Array | null,
    internalFormat: number = gl.RGBA32F,
    format: number = gl.RGBA,
): WebGLTexture {
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, gl.FLOAT, data);
    return tex;
}

/**
 * Pack node data into an RGBA texture; each node occupies 2 texels:
 *   texel 0: (x, y, dx, dy)
 *   texel 1: (mass, convergence, size, fixed)
 */
function packNodesToTexture(nodeArr: Float32Array, numNodes: number): { data: Float32Array; width: number; height: number } {
    const totalTexels = numNodes * 2;
    const width = Math.min(totalTexels, 2048);
    const height = Math.ceil(totalTexels / width);
    const data = new Float32Array(width * height * 4);

    for (let i = 0; i < numNodes; i++) {
        const nOff = i * NODE_FIELDS;
        const t0 = i * 2 * 4;
        data[t0 + 0] = nodeArr[nOff + 0]; // x
        data[t0 + 1] = nodeArr[nOff + 1]; // y
        data[t0 + 2] = nodeArr[nOff + 2]; // dx
        data[t0 + 3] = nodeArr[nOff + 3]; // dy
        data[t0 + 4] = nodeArr[nOff + 4]; // mass
        data[t0 + 5] = nodeArr[nOff + 5]; // convergence
        data[t0 + 6] = nodeArr[nOff + 6]; // size
        data[t0 + 7] = nodeArr[nOff + 7]; // fixed
    }

    return { data, width, height };
}

// ── Shader sources ────────────────────────────────────────────────────

const FULLSCREEN_QUAD_VS = /* glsl */ `#version 300 es
precision highp float;
void main() {
    // Fullscreen triangle trick: 3 vertices cover the screen
    float x = float((gl_VertexID & 1) << 2) - 1.0;
    float y = float((gl_VertexID & 2) << 1) - 1.0;
    gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

interface BakedFlags {
    adjustSizes: boolean;
    linLogMode: boolean;
    outbound: boolean;
    strongGravity: boolean;
}

function glslFlags(flags: BakedFlags): string {
    return /* glsl */ `
const bool ADJUST_SIZES = ${flags.adjustSizes};
const bool LIN_LOG = ${flags.linLogMode};
const bool OUTBOUND = ${flags.outbound};
const bool STRONG_GRAVITY = ${flags.strongGravity};
const float MAX_FORCE = 10.0;
`;
}

/**
 * Repulsion + gravity: one fragment per node, output (forceX, forceY, 0, 0).
 */
function buildRepGravFS(flags: BakedFlags): string {
    return /* glsl */ `#version 300 es
precision highp float;
precision highp int;
${glslFlags(flags)}
uniform sampler2D uNodes;
uniform int uNumNodes;
uniform int uTexWidth;      // force texture width (1 texel per node)
uniform int uNodeTexWidth;  // node texture width (2 texels per node)

uniform float uScalingRatio;
uniform float uGravity;

layout(location = 0) out vec4 outForce;

ivec2 nodeTexel(int idx) {
    return ivec2(idx % uNodeTexWidth, idx / uNodeTexWidth);
}

void main() {
    int nodeIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    if (nodeIndex >= uNumNodes) { discard; }

    vec4 myPosVel = texelFetch(uNodes, nodeTexel(nodeIndex * 2), 0);
    vec4 myProps  = texelFetch(uNodes, nodeTexel(nodeIndex * 2 + 1), 0);

    vec2 myPos   = myPosVel.xy;
    float myMass = myProps.x;
    float mySize = myProps.z;

    vec2 acc = vec2(0.0);
    float coefficient = uScalingRatio;

    for (int i = 0; i < uNumNodes; i++) {
        vec4 otherPosVel = texelFetch(uNodes, nodeTexel(i * 2), 0);
        vec4 otherProps  = texelFetch(uNodes, nodeTexel(i * 2 + 1), 0);

        vec2 d = myPos - otherPosVel.xy;

        if (ADJUST_SIZES) {
            // Anticollision Linear Repulsion. Self/coincident pairs
            // contribute d * factor = 0, like the reference.
            float dist = length(d) - mySize - otherProps.z;
            if (dist > 0.0) {
                float factor = (coefficient * myMass * otherProps.x) / dist / dist;
                acc += d * factor;
            } else if (dist < 0.0) {
                float factor = 100.0 * coefficient * myMass * otherProps.x;
                acc += d * factor;
            }
        } else {
            // Linear Repulsion
            float dist2 = dot(d, d);
            if (dist2 > 0.0) {
                float factor = (coefficient * myMass * otherProps.x) / dist2;
                acc += d * factor;
            }
        }
    }

    // Gravity (fused)
    float g = uGravity / uScalingRatio;
    float distOrigin = length(myPos);
    if (distOrigin > 0.0) {
        float factor;
        if (STRONG_GRAVITY) {
            factor = coefficient * myMass * g;
        } else {
            factor = (coefficient * myMass * g) / distOrigin;
        }
        acc -= myPos * factor;
    }

    outForce = vec4(acc, 0.0, 0.0);
}
`;
}

/**
 * Attraction via CSR gather: one fragment per node, iterating only its
 * incident edges; additively blended onto the force texture.
 * Edge weights arrive pre-exponentiated (ewc), so factors are identical no
 * matter which endpoint computes them.
 */
function buildAttractionFS(flags: BakedFlags): string {
    return /* glsl */ `#version 300 es
precision highp float;
precision highp int;
${glslFlags(flags)}
uniform sampler2D uNodes;
uniform sampler2D uCSROffsets;  // R32F prefix offsets
uniform sampler2D uCSREdgeIdx;  // R32F edge indices
uniform sampler2D uCSRDirs;     // R32F 0.0 = node is source, 1.0 = target
uniform sampler2D uEdges;       // RGBA32F (source, target, ewc, 0)

uniform int uNumNodes;
uniform int uTexWidth;
uniform int uNodeTexWidth;
uniform int uCSRWidth;
uniform int uOffsetsWidth;
uniform int uEdgeTexWidth;

uniform float uAttractionCoefficient;

layout(location = 0) out vec4 outForce;

ivec2 nodeTexel(int idx) { return ivec2(idx % uNodeTexWidth, idx / uNodeTexWidth); }
ivec2 csrTexel(int idx) { return ivec2(idx % uCSRWidth, idx / uCSRWidth); }
ivec2 offsetsTexel(int idx) { return ivec2(idx % uOffsetsWidth, idx / uOffsetsWidth); }
ivec2 edgeTexel(int idx) { return ivec2(idx % uEdgeTexWidth, idx / uEdgeTexWidth); }

void main() {
    int nodeIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    if (nodeIndex >= uNumNodes) { discard; }

    int start = int(texelFetch(uCSROffsets, offsetsTexel(nodeIndex), 0).r);
    int end   = int(texelFetch(uCSROffsets, offsetsTexel(nodeIndex + 1), 0).r);

    vec2 acc = vec2(0.0);

    for (int ci = start; ci < end; ci++) {
        int edgeIdx   = int(texelFetch(uCSREdgeIdx, csrTexel(ci), 0).r);
        bool isTarget = texelFetch(uCSRDirs, csrTexel(ci), 0).r > 0.5;

        vec4 edgeData = texelFetch(uEdges, edgeTexel(edgeIdx), 0);
        int srcIdx = int(edgeData.x);
        int tgtIdx = int(edgeData.y);
        float ewc  = edgeData.z;

        vec4 srcPos   = texelFetch(uNodes, nodeTexel(srcIdx * 2), 0);
        vec4 srcProps = texelFetch(uNodes, nodeTexel(srcIdx * 2 + 1), 0);
        vec4 tgtPos   = texelFetch(uNodes, nodeTexel(tgtIdx * 2), 0);
        vec4 tgtProps = texelFetch(uNodes, nodeTexel(tgtIdx * 2 + 1), 0);

        float xDist = srcPos.x - tgtPos.x;
        float yDist = srcPos.y - tgtPos.y;

        float fdist;
        float factor = 0.0;

        if (ADJUST_SIZES) {
            fdist = sqrt(xDist * xDist + yDist * yDist) - srcProps.z - tgtProps.z;
            if (LIN_LOG) {
                if (fdist > 0.0) {
                    factor = (-uAttractionCoefficient * ewc * log(1.0 + fdist)) / fdist;
                    if (OUTBOUND) { factor = factor / srcProps.x; }
                }
            } else {
                if (fdist > 0.0) {
                    factor = -uAttractionCoefficient * ewc;
                    if (OUTBOUND) { factor = factor / srcProps.x; }
                }
            }
        } else {
            fdist = sqrt(xDist * xDist + yDist * yDist);
            if (LIN_LOG) {
                if (fdist > 0.0) {
                    factor = (-uAttractionCoefficient * ewc * log(1.0 + fdist)) / fdist;
                    if (OUTBOUND) { factor = factor / srcProps.x; }
                }
            } else {
                // Linear attraction always applies (reference sets fdist = 1)
                fdist = 1.0;
                factor = -uAttractionCoefficient * ewc;
                if (OUTBOUND) { factor = factor / srcProps.x; }
            }
        }

        if (fdist > 0.0) {
            vec2 f = vec2(xDist, yDist) * factor;
            if (isTarget) { acc -= f; } else { acc += f; }
        }
    }

    outForce = vec4(acc, 0.0, 0.0);
}
`;
}

/**
 * Apply-force pass: reads node + force textures, writes updated node state
 * (2 texels per node, same layout as the input).
 */
function buildApplyForceFS(flags: BakedFlags): string {
    return /* glsl */ `#version 300 es
precision highp float;
precision highp int;
${glslFlags(flags)}
uniform sampler2D uNodes;
uniform sampler2D uForces;
uniform int uNumNodes;
uniform int uTexWidth;       // node texture width
uniform int uForceTexWidth;
uniform float uSlowDown;

layout(location = 0) out vec4 outData;

ivec2 nodeTexel(int idx) { return ivec2(idx % uTexWidth, idx / uTexWidth); }
ivec2 forceTexel(int idx) { return ivec2(idx % uForceTexWidth, idx / uForceTexWidth); }

void main() {
    int pixelIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    int nodeIndex = pixelIndex / 2;
    int subTexel  = pixelIndex % 2;

    if (nodeIndex >= uNumNodes) { discard; }

    vec4 posVel = texelFetch(uNodes, nodeTexel(nodeIndex * 2), 0);
    vec4 props  = texelFetch(uNodes, nodeTexel(nodeIndex * 2 + 1), 0);
    vec4 force  = texelFetch(uForces, forceTexel(nodeIndex), 0);

    float mass        = props.x;
    float convergence = props.y;
    float sz          = props.z;
    float isFixed     = props.w;
    float oldDx = posVel.z;
    float oldDy = posVel.w;

    float dx = force.x;
    float dy = force.y;

    float newX = posVel.x;
    float newY = posVel.y;
    float newConv = convergence;

    if (ADJUST_SIZES) {
        if (isFixed != 1.0) {
            float f = sqrt(dx * dx + dy * dy);
            if (f > MAX_FORCE) {
                dx = (dx * MAX_FORCE) / f;
                dy = (dy * MAX_FORCE) / f;
            }

            float swinging = mass * sqrt((oldDx - dx) * (oldDx - dx) + (oldDy - dy) * (oldDy - dy));
            float traction = sqrt((oldDx + dx) * (oldDx + dx) + (oldDy + dy) * (oldDy + dy)) / 2.0;
            float nodespeed = (0.1 * log(1.0 + traction)) / (1.0 + sqrt(swinging));

            newX = posVel.x + dx * (nodespeed / uSlowDown);
            newY = posVel.y + dy * (nodespeed / uSlowDown);
        }
    } else {
        if (isFixed != 1.0) {
            float swinging = mass * sqrt((oldDx - dx) * (oldDx - dx) + (oldDy - dy) * (oldDy - dy));
            float traction = sqrt((oldDx + dx) * (oldDx + dx) + (oldDy + dy) * (oldDy + dy)) / 2.0;
            float nodespeed = (convergence * log(1.0 + traction)) / (1.0 + sqrt(swinging));

            newConv = min(1.0, sqrt((nodespeed * (dx * dx + dy * dy)) / (1.0 + sqrt(swinging))));
            newX = posVel.x + dx * (nodespeed / uSlowDown);
            newY = posVel.y + dy * (nodespeed / uSlowDown);
        }
    }

    if (subTexel == 0) {
        outData = vec4(newX, newY, dx, dy);
    } else {
        outData = vec4(mass, newConv, sz, isFixed);
    }
}
`;
}

// ── Public entry ──────────────────────────────────────────────────────

export async function forceAtlas2WebGL2(
    gl: WebGL2RenderingContext,
    graph: IGraph,
    options: ForceAtlas2Options,
): Promise<Float32Array> {
    const iterations = options.iterations ?? 200;

    if (!gl.getExtension("EXT_color_buffer_float")) {
        throw new Error("EXT_color_buffer_float is required for WebGL2 GPGPU");
    }

    if (options.barnesHutOptimize) {
        console.warn(
            "forceAtlas2WebGL2: barnesHutOptimize is not supported on the WebGL2 backend; " +
                "falling back to exact O(N²) repulsion. Use the WebGPU or CPU backend for Barnes-Hut.",
        );
    }

    const data = processGraphData(graph, options);
    const { nodeArr, numNodes, numEdges } = data;
    if (numNodes === 0) return new Float32Array(0);

    const flags: BakedFlags = {
        adjustSizes: options.adjustSizes,
        linLogMode: options.linLogMode,
        outbound: options.outboundAttractionDistribution,
        strongGravity: options.strongGravityMode,
    };
    const attractionCoefficient = options.outboundAttractionDistribution
        ? data.outboundAttCompensation
        : 1;

    // ── Node textures (ping-pong) ────────────────────────────────────

    const nodeTex = packNodesToTexture(nodeArr, numNodes);
    const nodeTexA = createDataTexture(gl, nodeTex.width, nodeTex.height, nodeTex.data);
    const nodeTexB = createDataTexture(gl, nodeTex.width, nodeTex.height, nodeTex.data);
    const nodeTexWidth = nodeTex.width;
    const nodeTexHeight = nodeTex.height;

    // ── Force texture (1 texel per node) ─────────────────────────────

    const forceTexWidth = Math.min(numNodes, 2048);
    const forceTexHeight = Math.ceil(numNodes / forceTexWidth);
    const forceTex = createDataTexture(gl, forceTexWidth, forceTexHeight, null);

    // ── Edge texture (source, target, ewc, 0) ────────────────────────

    const edgeU32 = new Uint32Array(data.edgeBuf);
    const edgeF32 = new Float32Array(data.edgeBuf);
    const edgeTexWidth = Math.min(numEdges || 1, 2048);
    const edgeTexHeight = Math.ceil((numEdges || 1) / edgeTexWidth);
    const edgeTexData = new Float32Array(edgeTexWidth * edgeTexHeight * 4);
    for (let i = 0; i < numEdges; i++) {
        edgeTexData[i * 4 + 0] = edgeU32[i * EDGE_FIELDS + 0];
        edgeTexData[i * 4 + 1] = edgeU32[i * EDGE_FIELDS + 1];
        edgeTexData[i * 4 + 2] = edgeF32[i * EDGE_FIELDS + 2];
    }
    const edgeTex = createDataTexture(gl, edgeTexWidth, edgeTexHeight, edgeTexData);

    // ── CSR textures ─────────────────────────────────────────────────

    const csrLen = data.csrOffsets.length; // numNodes + 1
    const offsetsWidth = Math.min(csrLen, 2048);
    const offsetsHeight = Math.ceil(csrLen / offsetsWidth);
    const offsetsData = new Float32Array(offsetsWidth * offsetsHeight);
    offsetsData.set(data.csrOffsets);
    const csrOffsetsTex = createDataTexture(gl, offsetsWidth, offsetsHeight, offsetsData, gl.R32F, gl.RED);

    const csrTotal = data.csrEntries.length;
    const csrWidth = Math.min(csrTotal, 2048);
    const csrHeight = Math.ceil(csrTotal / csrWidth);
    const csrEdgesData = new Float32Array(csrWidth * csrHeight);
    const csrDirsData = new Float32Array(csrWidth * csrHeight);
    for (let i = 0; i < csrTotal; i++) {
        const entry = data.csrEntries[i];
        csrEdgesData[i] = entry & ~CSR_DIR_BIT;
        csrDirsData[i] = entry & CSR_DIR_BIT ? 1 : 0;
    }
    const csrEdgesTex = createDataTexture(gl, csrWidth, csrHeight, csrEdgesData, gl.R32F, gl.RED);
    const csrDirsTex = createDataTexture(gl, csrWidth, csrHeight, csrDirsData, gl.R32F, gl.RED);

    // ── FBOs ─────────────────────────────────────────────────────────

    const nodeFBOs = [nodeTexA, nodeTexB].map((tex) => {
        const fbo = gl.createFramebuffer()!;
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
        return fbo;
    });

    const forceFBO = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, forceFBO);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, forceTex, 0);

    // ── Programs ─────────────────────────────────────────────────────

    const repGravProg = linkProgram(gl, FULLSCREEN_QUAD_VS, buildRepGravFS(flags));
    const attrProg = linkProgram(gl, FULLSCREEN_QUAD_VS, buildAttractionFS(flags));
    const applyProg = linkProgram(gl, FULLSCREEN_QUAD_VS, buildApplyForceFS(flags));

    const quadVAO = gl.createVertexArray()!;
    gl.bindVertexArray(quadVAO);

    const u = (p: WebGLProgram, name: string) => gl.getUniformLocation(p, name);

    // ── Iteration loop ───────────────────────────────────────────────

    const nodeTexes = [nodeTexA, nodeTexB];

    for (let step = 0; step < iterations; step++) {
        const readIdx = step & 1;
        const writeIdx = 1 - readIdx;
        const readNodeTex = nodeTexes[readIdx];

        // --- Pass 1: repulsion + gravity → force texture ---
        gl.bindFramebuffer(gl.FRAMEBUFFER, forceFBO);
        gl.viewport(0, 0, forceTexWidth, forceTexHeight);
        gl.disable(gl.BLEND);

        gl.useProgram(repGravProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
        gl.uniform1i(u(repGravProg, "uNodes"), 0);
        gl.uniform1i(u(repGravProg, "uNumNodes"), numNodes);
        gl.uniform1i(u(repGravProg, "uTexWidth"), forceTexWidth);
        gl.uniform1i(u(repGravProg, "uNodeTexWidth"), nodeTexWidth);
        gl.uniform1f(u(repGravProg, "uScalingRatio"), options.scalingRatio);
        gl.uniform1f(u(repGravProg, "uGravity"), options.gravity);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // --- Pass 2: attraction (additive blend onto force texture) ---
        if (numEdges > 0) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE);

            gl.useProgram(attrProg);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
            gl.uniform1i(u(attrProg, "uNodes"), 0);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, csrOffsetsTex);
            gl.uniform1i(u(attrProg, "uCSROffsets"), 1);
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D, csrEdgesTex);
            gl.uniform1i(u(attrProg, "uCSREdgeIdx"), 2);
            gl.activeTexture(gl.TEXTURE3);
            gl.bindTexture(gl.TEXTURE_2D, csrDirsTex);
            gl.uniform1i(u(attrProg, "uCSRDirs"), 3);
            gl.activeTexture(gl.TEXTURE4);
            gl.bindTexture(gl.TEXTURE_2D, edgeTex);
            gl.uniform1i(u(attrProg, "uEdges"), 4);

            gl.uniform1i(u(attrProg, "uNumNodes"), numNodes);
            gl.uniform1i(u(attrProg, "uTexWidth"), forceTexWidth);
            gl.uniform1i(u(attrProg, "uNodeTexWidth"), nodeTexWidth);
            gl.uniform1i(u(attrProg, "uCSRWidth"), csrWidth);
            gl.uniform1i(u(attrProg, "uOffsetsWidth"), offsetsWidth);
            gl.uniform1i(u(attrProg, "uEdgeTexWidth"), edgeTexWidth);
            gl.uniform1f(u(attrProg, "uAttractionCoefficient"), attractionCoefficient);

            gl.drawArrays(gl.TRIANGLES, 0, 3);
            gl.disable(gl.BLEND);
        }

        // --- Pass 3: apply force → write new node state ---
        gl.bindFramebuffer(gl.FRAMEBUFFER, nodeFBOs[writeIdx]);
        gl.viewport(0, 0, nodeTexWidth, nodeTexHeight);

        gl.useProgram(applyProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
        gl.uniform1i(u(applyProg, "uNodes"), 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, forceTex);
        gl.uniform1i(u(applyProg, "uForces"), 1);

        gl.uniform1i(u(applyProg, "uNumNodes"), numNodes);
        gl.uniform1i(u(applyProg, "uTexWidth"), nodeTexWidth);
        gl.uniform1i(u(applyProg, "uForceTexWidth"), forceTexWidth);
        gl.uniform1f(u(applyProg, "uSlowDown"), options.slowDown);

        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // ── Read back ────────────────────────────────────────────────────

    const finalIdx = iterations & 1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, nodeFBOs[finalIdx]);
    const readback = new Float32Array(nodeTexWidth * nodeTexHeight * 4);
    gl.readPixels(0, 0, nodeTexWidth, nodeTexHeight, gl.RGBA, gl.FLOAT, readback);

    const result = new Float32Array(numNodes * NODE_FIELDS);
    for (let i = 0; i < numNodes; i++) {
        const t0 = i * 2 * 4;
        const r = i * NODE_FIELDS;
        result[r + 0] = readback[t0 + 0]; // x
        result[r + 1] = readback[t0 + 1]; // y
        result[r + 2] = readback[t0 + 2]; // dx
        result[r + 3] = readback[t0 + 3]; // dy
        result[r + 4] = readback[t0 + 4]; // mass
        result[r + 5] = readback[t0 + 5]; // convergence
        result[r + 6] = readback[t0 + 6]; // size
        result[r + 7] = readback[t0 + 7]; // fixed
    }

    // ── Cleanup ──────────────────────────────────────────────────────

    gl.deleteTexture(nodeTexA);
    gl.deleteTexture(nodeTexB);
    gl.deleteTexture(forceTex);
    gl.deleteTexture(edgeTex);
    gl.deleteTexture(csrOffsetsTex);
    gl.deleteTexture(csrEdgesTex);
    gl.deleteTexture(csrDirsTex);
    gl.deleteFramebuffer(nodeFBOs[0]);
    gl.deleteFramebuffer(nodeFBOs[1]);
    gl.deleteFramebuffer(forceFBO);
    gl.deleteProgram(repGravProg);
    gl.deleteProgram(attrProg);
    gl.deleteProgram(applyProg);
    gl.deleteVertexArray(quadVAO);

    return result;
}
