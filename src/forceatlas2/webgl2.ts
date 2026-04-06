/**
 * @author ashwin.rr
 * @team APM
 * @description WebGL2 GPGPU ForceAtlas2 layout using transform-feedback
 *   and floating-point textures for force accumulation.
 *
 * Strategy:
 *   WebGL2 has no compute shaders, so we emulate GPGPU with:
 *   1. **Data textures** – node/edge data is stored in RGBA32F textures.
 *   2. **Fullscreen-quad passes** – a fragment shader reads data textures
 *      and writes force / position updates to an FBO.
 *   3. **Ping-pong FBOs** – double-buffered node state.
 *
 *   Pass structure per iteration:
 *     Pass 1 (repulsion + gravity): for each fragment (= node) accumulate
 *       repulsion from every other node + gravity. Output → force texture.
 *     Pass 2 (attraction):  for each fragment (= node) iterate its
 *       incident edges via CSR adjacency stored in a texture. Output →
 *       accumulated into the same force texture via additive blending.
 *     Pass 3 (apply force): read node state + force texture, compute
 *       new position. Output → next node state texture.
 *
 * @reference https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js
 */

import {
    IGraph,
    ForceAtlas2Options,
    NODE_FIELDS,
} from "../types/graph-types";
import { processGraphData, packOptions } from "./common";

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

function linkProgram(
    gl: WebGL2RenderingContext,
    vs: string,
    fs: string,
): WebGLProgram {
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
 * Pack node data into an RGBA texture.
 * Each node occupies 2 texels:
 *   texel 0: (x, y, dx, dy)
 *   texel 1: (mass, convergence, size, 0)
 */
function packNodesToTexture(nodeArr: Float32Array, numNodes: number): { data: Float32Array; width: number; height: number } {
    const texelsPerNode = 2;
    const totalTexels = numNodes * texelsPerNode;
    const width = Math.min(totalTexels, 2048);
    const height = Math.ceil(totalTexels / width);
    const data = new Float32Array(width * height * 4);

    for (let i = 0; i < numNodes; i++) {
        const nOff = i * NODE_FIELDS;
        const t0 = i * texelsPerNode;
        const t1 = t0 + 1;

        // texel 0
        data[t0 * 4 + 0] = nodeArr[nOff + 0]; // x
        data[t0 * 4 + 1] = nodeArr[nOff + 1]; // y
        data[t0 * 4 + 2] = nodeArr[nOff + 2]; // dx
        data[t0 * 4 + 3] = nodeArr[nOff + 3]; // dy

        // texel 1
        data[t1 * 4 + 0] = nodeArr[nOff + 4]; // mass
        data[t1 * 4 + 1] = nodeArr[nOff + 5]; // convergence
        data[t1 * 4 + 2] = nodeArr[nOff + 6]; // size
        data[t1 * 4 + 3] = 0;
    }

    return { data, width, height };
}

// ── Shader sources ────────────────────────────────────────────────────

const FULLSCREEN_QUAD_VS = /* glsl */ `#version 300 es
precision highp float;
out vec2 vUV;
void main() {
    // Fullscreen triangle trick: 3 vertices cover the screen
    float x = float((gl_VertexID & 1) << 2) - 1.0;
    float y = float((gl_VertexID & 2) << 1) - 1.0;
    vUV = vec2(x, y) * 0.5 + 0.5;
    gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

/**
 * Repulsion + Gravity fragment shader.
 * Each fragment = one node. Output = (forceX, forceY, 0, 0).
 */
function buildRepGravFS(numNodes: number): string {
    return /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D uNodes;
uniform int uNumNodes;
uniform int uTexWidth;

uniform float uScalingRatio;
uniform float uGravity;
uniform float uStrongGravity;

in vec2 vUV;
layout(location = 0) out vec4 outForce;

ivec2 texelCoord(int linearIndex) {
    return ivec2(linearIndex % uTexWidth, linearIndex / uTexWidth);
}

void main() {
    int pixelIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    int nodeIndex = pixelIndex; // 1 pixel per node in force texture
    if (nodeIndex >= uNumNodes) { discard; }

    int t0 = nodeIndex * 2;
    vec4 myPosVel = texelFetch(uNodes, texelCoord(t0), 0);
    vec4 myProps  = texelFetch(uNodes, texelCoord(t0 + 1), 0);

    vec2 myPos  = myPosVel.xy;
    float myMass = myProps.x;

    vec2 acc = vec2(0.0);

    for (int i = 0; i < uNumNodes; i++) {
        if (i == nodeIndex) continue;
        int it0 = i * 2;
        vec4 otherPosVel = texelFetch(uNodes, texelCoord(it0), 0);
        vec4 otherProps  = texelFetch(uNodes, texelCoord(it0 + 1), 0);

        vec2 d = myPos - otherPosVel.xy;
        float dist2 = dot(d, d);
        if (dist2 > 0.0) {
            float factor = (uScalingRatio * myMass * otherProps.x) / dist2;
            acc += d * factor;
        }
    }

    // Gravity
    float g = uGravity / uScalingRatio;
    float distOrigin = length(myPos);
    if (distOrigin > 0.0) {
        float gFactor;
        if (uStrongGravity > 0.5) {
            gFactor = uScalingRatio * myMass * g;
        } else {
            gFactor = (uScalingRatio * myMass * g) / distOrigin;
        }
        acc -= myPos * gFactor;
    }

    outForce = vec4(acc, 0.0, 0.0);
}
`;
}

/**
 * Attraction fragment shader using CSR adjacency.
 * This uses additive blending on the force texture.
 * Each fragment = one node. It iterates only edges incident to that node.
 */
function buildAttractionFS(maxDegree: number): string {
    return /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D uNodes;
uniform sampler2D uCSROffsets;  // R32F: prefix-sum offsets
uniform sampler2D uCSREdgeIdx; // R32F: edge indices
uniform sampler2D uCSRDirs;    // R32F: 0.0 = source, 1.0 = target
uniform sampler2D uEdges;      // RGBA32F: (source, target, weight, 0)

uniform int uNumNodes;
uniform int uTexWidth;
uniform int uCSRWidth;
uniform int uEdgeTexWidth;

uniform float uEdgeWeightInfluence;
uniform float uLinLogMode;

in vec2 vUV;
layout(location = 0) out vec4 outForce;

ivec2 nodeTexelCoord(int idx) {
    return ivec2(idx % uTexWidth, idx / uTexWidth);
}
ivec2 csrTexelCoord(int idx) {
    return ivec2(idx % uCSRWidth, idx / uCSRWidth);
}
ivec2 edgeTexelCoord(int idx) {
    return ivec2(idx % uEdgeTexWidth, idx / uEdgeTexWidth);
}

void main() {
    int pixelIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    int nodeIndex = pixelIndex;
    if (nodeIndex >= uNumNodes) { discard; }

    int t0 = nodeIndex * 2;
    vec4 myPosVel = texelFetch(uNodes, nodeTexelCoord(t0), 0);
    vec2 myPos = myPosVel.xy;

    float csrStart = texelFetch(uCSROffsets, csrTexelCoord(nodeIndex), 0).r;
    float csrEnd   = texelFetch(uCSROffsets, csrTexelCoord(nodeIndex + 1), 0).r;

    int start = int(csrStart);
    int end   = int(csrEnd);

    vec2 acc = vec2(0.0);

    for (int ci = start; ci < end; ci++) {
        float edgeIdxF = texelFetch(uCSREdgeIdx, csrTexelCoord(ci), 0).r;
        float dirF     = texelFetch(uCSRDirs, csrTexelCoord(ci), 0).r;
        int edgeIdx    = int(edgeIdxF);
        bool isTarget  = dirF > 0.5;

        vec4 edgeData = texelFetch(uEdges, edgeTexelCoord(edgeIdx), 0);
        int otherIdx;
        if (isTarget) {
            otherIdx = int(edgeData.x); // source
        } else {
            otherIdx = int(edgeData.y); // target
        }

        int ot0 = otherIdx * 2;
        vec4 otherPosVel = texelFetch(uNodes, nodeTexelCoord(ot0), 0);
        vec2 d = myPos - otherPosVel.xy;

        float w = edgeData.z;
        float ewc = pow(w, uEdgeWeightInfluence);

        float factor;
        if (uLinLogMode > 0.5) {
            float dist = length(d);
            if (dist > 0.0) {
                factor = -ewc * log(1.0 + dist) / dist;
            } else {
                factor = 0.0;
            }
        } else {
            factor = -ewc;
        }

        if (isTarget) {
            acc -= d * factor;
        } else {
            acc += d * factor;
        }
    }

    outForce = vec4(acc, 0.0, 0.0);
}
`;
}

/**
 * Apply-force fragment shader. Reads node texture + force texture,
 * writes updated node data to output node texture.
 * Output texel layout matches the input: 2 texels per node.
 */
const APPLY_FORCE_FS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D uNodes;
uniform sampler2D uForces;
uniform int uNumNodes;
uniform int uTexWidth;
uniform int uForceTexWidth;
uniform float uSlowDown;

in vec2 vUV;
layout(location = 0) out vec4 outData;

ivec2 nodeTexelCoord(int idx) {
    return ivec2(idx % uTexWidth, idx / uTexWidth);
}
ivec2 forceTexelCoord(int idx) {
    return ivec2(idx % uForceTexWidth, idx / uForceTexWidth);
}

void main() {
    int pixelIndex = int(gl_FragCoord.x) + int(gl_FragCoord.y) * uTexWidth;
    int nodeIndex = pixelIndex / 2;
    int subTexel  = pixelIndex % 2;

    if (nodeIndex >= uNumNodes) { discard; }

    int t0 = nodeIndex * 2;
    vec4 posVel = texelFetch(uNodes, nodeTexelCoord(t0), 0);
    vec4 props  = texelFetch(uNodes, nodeTexelCoord(t0 + 1), 0);

    vec4 force = texelFetch(uForces, forceTexelCoord(nodeIndex), 0);
    float velX = force.x;
    float velY = force.y;

    float mass = props.x;
    float convergence = props.y;
    float sz = props.z;
    float dx = posVel.z;
    float dy = posVel.w;

    float swinging = mass * sqrt(
        (dx - velX) * (dx - velX) +
        (dy - velY) * (dy - velY));
    float traction = sqrt(
        (dx + velX) * (dx + velX) +
        (dy + velY) * (dy + velY)) * 0.5;
    float nodespeed = (convergence * log(1.0 + traction)) / (1.0 + sqrt(swinging));
    float newConv = min(1.0, sqrt(nodespeed * (velX * velX + velY * velY) / (1.0 + sqrt(swinging))));
    float newX = posVel.x + velX * (nodespeed / uSlowDown);
    float newY = posVel.y + velY * (nodespeed / uSlowDown);

    if (subTexel == 0) {
        outData = vec4(newX, newY, velX, velY);
    } else {
        outData = vec4(mass, newConv, sz, 0.0);
    }
}
`;

// ── Public entry ──────────────────────────────────────────────────────

export async function forceAtlas2WebGL2(
    gl: WebGL2RenderingContext,
    graph: IGraph,
    options: ForceAtlas2Options,
): Promise<Float32Array> {
    const iterations = options.iterations ?? 200;
    const numNodes = graph.nodes.length;

    // Require EXT_color_buffer_float for rendering to float textures
    if (!gl.getExtension("EXT_color_buffer_float")) {
        throw new Error("EXT_color_buffer_float is required for WebGL2 GPGPU");
    }
    gl.getExtension("OES_texture_float_linear");

    const { nodeArr, edgeArr, csrOffsets, csrEdges, csrDirs } = processGraphData(graph);

    // ── Node textures (ping-pong) ────────────────────────────────────

    const nodeTex = packNodesToTexture(nodeArr, numNodes);
    const nodeTexA = createDataTexture(gl, nodeTex.width, nodeTex.height, nodeTex.data);
    const nodeTexB = createDataTexture(gl, nodeTex.width, nodeTex.height, nodeTex.data);
    const nodeTexWidth = nodeTex.width;
    const nodeTexHeight = nodeTex.height;

    // ── Force texture ────────────────────────────────────────────────

    const forceTexWidth = Math.min(numNodes, 2048);
    const forceTexHeight = Math.ceil(numNodes / forceTexWidth);
    const forceTex = createDataTexture(gl, forceTexWidth, forceTexHeight, null);

    // ── Edge texture ─────────────────────────────────────────────────

    const numEdges = graph.edges.length;
    const edgeTexWidth = Math.min(numEdges || 1, 2048);
    const edgeTexHeight = Math.ceil((numEdges || 1) / edgeTexWidth);
    const edgeTexData = new Float32Array(edgeTexWidth * edgeTexHeight * 4);
    for (let i = 0; i < numEdges; i++) {
        edgeTexData[i * 4 + 0] = edgeArr[i * 3 + 0]; // source
        edgeTexData[i * 4 + 1] = edgeArr[i * 3 + 1]; // target
        edgeTexData[i * 4 + 2] = edgeArr[i * 3 + 2]; // weight
        edgeTexData[i * 4 + 3] = 0;
    }
    const edgeTex = createDataTexture(gl, edgeTexWidth, edgeTexHeight, edgeTexData);

    // ── CSR textures (R32F for integer data packed as float) ─────────

    const csrLen = csrOffsets.length; // numNodes + 1
    const csrOffsetsWidth = Math.min(csrLen, 2048);
    const csrOffsetsHeight = Math.ceil(csrLen / csrOffsetsWidth);
    const csrOffsetsData = new Float32Array(csrOffsetsWidth * csrOffsetsHeight);
    for (let i = 0; i < csrLen; i++) csrOffsetsData[i] = csrOffsets[i];
    const csrOffsetsTex = createDataTexture(gl, csrOffsetsWidth, csrOffsetsHeight, csrOffsetsData, gl.R32F, gl.RED);

    const csrTotal = csrEdges.length;
    const csrWidth = Math.min(csrTotal || 1, 2048);
    const csrHeight = Math.ceil((csrTotal || 1) / csrWidth);

    const csrEdgesData = new Float32Array(csrWidth * csrHeight);
    for (let i = 0; i < csrTotal; i++) csrEdgesData[i] = csrEdges[i];
    const csrEdgesTex = createDataTexture(gl, csrWidth, csrHeight, csrEdgesData, gl.R32F, gl.RED);

    const csrDirsData = new Float32Array(csrWidth * csrHeight);
    for (let i = 0; i < csrTotal; i++) csrDirsData[i] = csrDirs[i];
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

    const maxDegree = Math.max(...Array.from(csrOffsets).slice(1).map((v, i) => v - csrOffsets[i]), 0);
    const repGravProg = linkProgram(gl, FULLSCREEN_QUAD_VS, buildRepGravFS(numNodes));
    const attrProg    = linkProgram(gl, FULLSCREEN_QUAD_VS, buildAttractionFS(maxDegree));
    const applyProg   = linkProgram(gl, FULLSCREEN_QUAD_VS, APPLY_FORCE_FS);

    // ── Fullscreen VAO (empty — vertex shader uses gl_VertexID) ──────

    const quadVAO = gl.createVertexArray()!;

    // ── Iteration loop ───────────────────────────────────────────────

    const nodeTexes = [nodeTexA, nodeTexB];

    for (let step = 0; step < iterations; step++) {
        const readIdx = step & 1;
        const writeIdx = 1 - readIdx;
        const readNodeTex = nodeTexes[readIdx];

        // --- Pass 1: repulsion + gravity → force texture ---
        gl.bindFramebuffer(gl.FRAMEBUFFER, forceFBO);
        gl.viewport(0, 0, forceTexWidth, forceTexHeight);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.BLEND);

        gl.useProgram(repGravProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
        gl.uniform1i(gl.getUniformLocation(repGravProg, "uNodes"), 0);
        gl.uniform1i(gl.getUniformLocation(repGravProg, "uNumNodes"), numNodes);
        gl.uniform1i(gl.getUniformLocation(repGravProg, "uTexWidth"), forceTexWidth);
        gl.uniform1f(gl.getUniformLocation(repGravProg, "uScalingRatio"), options.scalingRatio);
        gl.uniform1f(gl.getUniformLocation(repGravProg, "uGravity"), options.gravity);
        gl.uniform1f(gl.getUniformLocation(repGravProg, "uStrongGravity"), options.strongGravityMode ? 1.0 : 0.0);

        gl.bindVertexArray(quadVAO);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // --- Pass 2: attraction (additive blend onto force texture) ---
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE);

        gl.useProgram(attrProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uNodes"), 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, csrOffsetsTex);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uCSROffsets"), 1);

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, csrEdgesTex);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uCSREdgeIdx"), 2);

        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, csrDirsTex);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uCSRDirs"), 3);

        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, edgeTex);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uEdges"), 4);

        gl.uniform1i(gl.getUniformLocation(attrProg, "uNumNodes"), numNodes);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uTexWidth"), forceTexWidth);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uCSRWidth"), csrWidth);
        gl.uniform1i(gl.getUniformLocation(attrProg, "uEdgeTexWidth"), edgeTexWidth);
        gl.uniform1f(gl.getUniformLocation(attrProg, "uEdgeWeightInfluence"), options.edgeWeightInfluence);
        gl.uniform1f(gl.getUniformLocation(attrProg, "uLinLogMode"), options.linLogMode ? 1.0 : 0.0);

        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.disable(gl.BLEND);

        // --- Pass 3: apply force → write new node state ---
        gl.bindFramebuffer(gl.FRAMEBUFFER, nodeFBOs[writeIdx]);
        gl.viewport(0, 0, nodeTexWidth, nodeTexHeight);

        gl.useProgram(applyProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, readNodeTex);
        gl.uniform1i(gl.getUniformLocation(applyProg, "uNodes"), 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, forceTex);
        gl.uniform1i(gl.getUniformLocation(applyProg, "uForces"), 1);

        gl.uniform1i(gl.getUniformLocation(applyProg, "uNumNodes"), numNodes);
        gl.uniform1i(gl.getUniformLocation(applyProg, "uTexWidth"), nodeTexWidth);
        gl.uniform1i(gl.getUniformLocation(applyProg, "uForceTexWidth"), forceTexWidth);
        gl.uniform1f(gl.getUniformLocation(applyProg, "uSlowDown"), options.slowDown);

        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // ── Read back ────────────────────────────────────────────────────

    const finalIdx = iterations & 1;
    gl.bindFramebuffer(gl.FRAMEBUFFER, nodeFBOs[finalIdx]);
    const readback = new Float32Array(nodeTexWidth * nodeTexHeight * 4);
    gl.readPixels(0, 0, nodeTexWidth, nodeTexHeight, gl.RGBA, gl.FLOAT, readback);

    // Unpack from texture layout back to flat NODE_FIELDS array
    const result = new Float32Array(numNodes * NODE_FIELDS);
    for (let i = 0; i < numNodes; i++) {
        const t0 = i * 2;
        const t1 = t0 + 1;
        const r = i * NODE_FIELDS;
        result[r + 0] = readback[t0 * 4 + 0]; // x
        result[r + 1] = readback[t0 * 4 + 1]; // y
        result[r + 2] = readback[t0 * 4 + 2]; // dx
        result[r + 3] = readback[t0 * 4 + 3]; // dy
        result[r + 4] = readback[t1 * 4 + 0]; // mass
        result[r + 5] = readback[t1 * 4 + 1]; // convergence
        result[r + 6] = readback[t1 * 4 + 2]; // size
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
