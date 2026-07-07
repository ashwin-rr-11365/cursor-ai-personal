/**
 * @author ashwin.rr
 * @team APM
 * @description Faithful TypeScript port of graphology's ForceAtlas2 single
 *   iteration. This is the semantic ground truth for the GPU backends: every
 *   option combination (adjustSizes, linLogMode, outboundAttractionDistribution,
 *   barnesHutOptimize, strongGravityMode, edgeWeightInfluence, fixed nodes)
 *   behaves exactly like the reference, down to Float32Array store rounding.
 *
 *   Also exports the Barnes-Hut region builder, which the WebGPU backend
 *   reuses to build the quadtree on the CPU each iteration when
 *   barnesHutOptimize is enabled.
 *
 * @reference https://github.com/graphology/graphology/blob/master/src/layout-forceatlas2/iterate.js
 */

import { IGraph, ForceAtlas2Options } from "../types/graph-types";
import { defaultNodeX, defaultNodeY } from "./common";

// ── Matrix property accessors (identical to the reference) ───────────

export const NODE_X = 0;
export const NODE_Y = 1;
export const NODE_DX = 2;
export const NODE_DY = 3;
export const NODE_OLD_DX = 4;
export const NODE_OLD_DY = 5;
export const NODE_MASS = 6;
export const NODE_CONVERGENCE = 7;
export const NODE_SIZE = 8;
export const NODE_FIXED = 9;

export const EDGE_SOURCE = 0;
export const EDGE_TARGET = 1;
export const EDGE_WEIGHT = 2;

export const REGION_NODE = 0;
export const REGION_CENTER_X = 1;
export const REGION_CENTER_Y = 2;
export const REGION_SIZE = 3;
export const REGION_NEXT_SIBLING = 4;
export const REGION_FIRST_CHILD = 5;
export const REGION_MASS = 6;
export const REGION_MASS_CENTER_X = 7;
export const REGION_MASS_CENTER_Y = 8;

const SUBDIVISION_ATTEMPTS = 3;

/** Properties per node in the reference matrix layout. */
export const PPN = 10;
/** Properties per edge. */
export const PPE = 3;
/** Properties per Barnes-Hut region. */
export const PPR = 9;

export const MAX_FORCE = 10;

/**
 * Build the Barnes-Hut quadtree over the given node matrix.
 *
 * The matrix layout is parameterised (stride + field offsets) so the same
 * builder serves both the 10-field reference layout and the 8-field GPU
 * layout. `REGION_NODE` stores the node's *offset* into the matrix (i * ppn),
 * exactly like the reference.
 *
 * Region math intentionally runs in doubles (plain JS array), matching the
 * reference which uses a regular Array for RegionMatrix.
 */
export function buildRegionMatrix(
    NodeMatrix: ArrayLike<number>,
    ppn: number,
    xOff: number,
    yOff: number,
    massOff: number,
): number[] {
    const order = (NodeMatrix as { length: number }).length;
    const RegionMatrix: number[] = [];

    let l: number, r: number, n: number, w: number, g: number, q: number, q2: number;
    let subdivisionAttempts: number;

    let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity;

    for (n = 0; n < order; n += ppn) {
        minX = Math.min(minX, NodeMatrix[n + xOff]);
        maxX = Math.max(maxX, NodeMatrix[n + xOff]);
        minY = Math.min(minY, NodeMatrix[n + yOff]);
        maxY = Math.max(maxY, NodeMatrix[n + yOff]);
    }

    // squarify bounds, it's a quadtree
    const dx = maxX - minX,
        dy = maxY - minY;
    if (dx > dy) {
        minY -= (dx - dy) / 2;
        maxY = minY + dx;
    } else {
        minX -= (dy - dx) / 2;
        maxX = minX + dy;
    }

    // Build the Barnes Hut root region
    RegionMatrix[0 + REGION_NODE] = -1;
    RegionMatrix[0 + REGION_CENTER_X] = (minX + maxX) / 2;
    RegionMatrix[0 + REGION_CENTER_Y] = (minY + maxY) / 2;
    RegionMatrix[0 + REGION_SIZE] = Math.max(maxX - minX, maxY - minY);
    RegionMatrix[0 + REGION_NEXT_SIBLING] = -1;
    RegionMatrix[0 + REGION_FIRST_CHILD] = -1;
    RegionMatrix[0 + REGION_MASS] = 0;
    RegionMatrix[0 + REGION_MASS_CENTER_X] = 0;
    RegionMatrix[0 + REGION_MASS_CENTER_Y] = 0;

    // Add each node in the tree
    l = 1;
    for (n = 0; n < order; n += ppn) {
        // Current region, starting with root
        r = 0;
        subdivisionAttempts = SUBDIVISION_ATTEMPTS;

        while (true) {
            // Are there sub-regions?

            // We look at first child index
            if (RegionMatrix[r + REGION_FIRST_CHILD] >= 0) {
                // There are sub-regions

                // We just iterate to find a "leaf" of the tree
                // that is an empty region or a region with a single node
                // (see next case)

                // Find the quadrant of n
                if (NodeMatrix[n + xOff] < RegionMatrix[r + REGION_CENTER_X]) {
                    if (NodeMatrix[n + yOff] < RegionMatrix[r + REGION_CENTER_Y]) {
                        // Top Left quarter
                        q = RegionMatrix[r + REGION_FIRST_CHILD];
                    } else {
                        // Bottom Left quarter
                        q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR;
                    }
                } else {
                    if (NodeMatrix[n + yOff] < RegionMatrix[r + REGION_CENTER_Y]) {
                        // Top Right quarter
                        q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 2;
                    } else {
                        // Bottom Right quarter
                        q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 3;
                    }
                }

                // Update center of mass and mass (we only do it for non-leave regions)
                RegionMatrix[r + REGION_MASS_CENTER_X] =
                    (RegionMatrix[r + REGION_MASS_CENTER_X] * RegionMatrix[r + REGION_MASS] +
                        NodeMatrix[n + xOff] * NodeMatrix[n + massOff]) /
                    (RegionMatrix[r + REGION_MASS] + NodeMatrix[n + massOff]);

                RegionMatrix[r + REGION_MASS_CENTER_Y] =
                    (RegionMatrix[r + REGION_MASS_CENTER_Y] * RegionMatrix[r + REGION_MASS] +
                        NodeMatrix[n + yOff] * NodeMatrix[n + massOff]) /
                    (RegionMatrix[r + REGION_MASS] + NodeMatrix[n + massOff]);

                RegionMatrix[r + REGION_MASS] += NodeMatrix[n + massOff];

                // Iterate on the right quadrant
                r = q;
                continue;
            } else {
                // There are no sub-regions: we are in a "leaf"

                // Is there a node in this leave?
                if (RegionMatrix[r + REGION_NODE] < 0) {
                    // There is no node in region:
                    // we record node n and go on
                    RegionMatrix[r + REGION_NODE] = n;
                    break;
                } else {
                    // There is a node in this region

                    // We will need to create sub-regions, stick the two
                    // nodes (the old one r[0] and the new one n) in two
                    // subregions. If they fall in the same quadrant,
                    // we will iterate.

                    // Create sub-regions
                    RegionMatrix[r + REGION_FIRST_CHILD] = l * PPR;
                    w = RegionMatrix[r + REGION_SIZE] / 2; // new size (half)

                    // NOTE: we use screen coordinates
                    // from Top Left to Bottom Right

                    // Top Left sub-region
                    g = RegionMatrix[r + REGION_FIRST_CHILD];

                    RegionMatrix[g + REGION_NODE] = -1;
                    RegionMatrix[g + REGION_CENTER_X] = RegionMatrix[r + REGION_CENTER_X] - w;
                    RegionMatrix[g + REGION_CENTER_Y] = RegionMatrix[r + REGION_CENTER_Y] - w;
                    RegionMatrix[g + REGION_SIZE] = w;
                    RegionMatrix[g + REGION_NEXT_SIBLING] = g + PPR;
                    RegionMatrix[g + REGION_FIRST_CHILD] = -1;
                    RegionMatrix[g + REGION_MASS] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_X] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_Y] = 0;

                    // Bottom Left sub-region
                    g += PPR;
                    RegionMatrix[g + REGION_NODE] = -1;
                    RegionMatrix[g + REGION_CENTER_X] = RegionMatrix[r + REGION_CENTER_X] - w;
                    RegionMatrix[g + REGION_CENTER_Y] = RegionMatrix[r + REGION_CENTER_Y] + w;
                    RegionMatrix[g + REGION_SIZE] = w;
                    RegionMatrix[g + REGION_NEXT_SIBLING] = g + PPR;
                    RegionMatrix[g + REGION_FIRST_CHILD] = -1;
                    RegionMatrix[g + REGION_MASS] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_X] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_Y] = 0;

                    // Top Right sub-region
                    g += PPR;
                    RegionMatrix[g + REGION_NODE] = -1;
                    RegionMatrix[g + REGION_CENTER_X] = RegionMatrix[r + REGION_CENTER_X] + w;
                    RegionMatrix[g + REGION_CENTER_Y] = RegionMatrix[r + REGION_CENTER_Y] - w;
                    RegionMatrix[g + REGION_SIZE] = w;
                    RegionMatrix[g + REGION_NEXT_SIBLING] = g + PPR;
                    RegionMatrix[g + REGION_FIRST_CHILD] = -1;
                    RegionMatrix[g + REGION_MASS] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_X] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_Y] = 0;

                    // Bottom Right sub-region
                    g += PPR;
                    RegionMatrix[g + REGION_NODE] = -1;
                    RegionMatrix[g + REGION_CENTER_X] = RegionMatrix[r + REGION_CENTER_X] + w;
                    RegionMatrix[g + REGION_CENTER_Y] = RegionMatrix[r + REGION_CENTER_Y] + w;
                    RegionMatrix[g + REGION_SIZE] = w;
                    RegionMatrix[g + REGION_NEXT_SIBLING] = RegionMatrix[r + REGION_NEXT_SIBLING];
                    RegionMatrix[g + REGION_FIRST_CHILD] = -1;
                    RegionMatrix[g + REGION_MASS] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_X] = 0;
                    RegionMatrix[g + REGION_MASS_CENTER_Y] = 0;

                    l += 4;

                    // Now the goal is to find two different sub-regions
                    // for the two nodes: the one previously recorded (r[0])
                    // and the one we want to add (n)

                    // Find the quadrant of the old node
                    if (
                        NodeMatrix[RegionMatrix[r + REGION_NODE] + xOff] <
                        RegionMatrix[r + REGION_CENTER_X]
                    ) {
                        if (
                            NodeMatrix[RegionMatrix[r + REGION_NODE] + yOff] <
                            RegionMatrix[r + REGION_CENTER_Y]
                        ) {
                            // Top Left quarter
                            q = RegionMatrix[r + REGION_FIRST_CHILD];
                        } else {
                            // Bottom Left quarter
                            q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR;
                        }
                    } else {
                        if (
                            NodeMatrix[RegionMatrix[r + REGION_NODE] + yOff] <
                            RegionMatrix[r + REGION_CENTER_Y]
                        ) {
                            // Top Right quarter
                            q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 2;
                        } else {
                            // Bottom Right quarter
                            q = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 3;
                        }
                    }

                    // We remove r[0] from the region r, add its mass to r and record it in q
                    RegionMatrix[r + REGION_MASS] =
                        NodeMatrix[RegionMatrix[r + REGION_NODE] + massOff];
                    RegionMatrix[r + REGION_MASS_CENTER_X] =
                        NodeMatrix[RegionMatrix[r + REGION_NODE] + xOff];
                    RegionMatrix[r + REGION_MASS_CENTER_Y] =
                        NodeMatrix[RegionMatrix[r + REGION_NODE] + yOff];

                    RegionMatrix[q + REGION_NODE] = RegionMatrix[r + REGION_NODE];
                    RegionMatrix[r + REGION_NODE] = -1;

                    // Find the quadrant of n
                    if (NodeMatrix[n + xOff] < RegionMatrix[r + REGION_CENTER_X]) {
                        if (NodeMatrix[n + yOff] < RegionMatrix[r + REGION_CENTER_Y]) {
                            // Top Left quarter
                            q2 = RegionMatrix[r + REGION_FIRST_CHILD];
                        } else {
                            // Bottom Left quarter
                            q2 = RegionMatrix[r + REGION_FIRST_CHILD] + PPR;
                        }
                    } else {
                        if (NodeMatrix[n + yOff] < RegionMatrix[r + REGION_CENTER_Y]) {
                            // Top Right quarter
                            q2 = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 2;
                        } else {
                            // Bottom Right quarter
                            q2 = RegionMatrix[r + REGION_FIRST_CHILD] + PPR * 3;
                        }
                    }

                    if (q === q2) {
                        // If both nodes are in the same quadrant,
                        // we have to try it again on this quadrant
                        if (subdivisionAttempts--) {
                            r = q;
                            continue; // while
                        } else {
                            // we are out of precision here, and we cannot subdivide anymore
                            // but we have to break the loop anyway
                            subdivisionAttempts = SUBDIVISION_ATTEMPTS;
                            break; // while
                        }
                    }

                    // If both quadrants are different, we record n
                    // in its quadrant
                    RegionMatrix[q2 + REGION_NODE] = n;
                    break;
                }
            }
        }
    }

    return RegionMatrix;
}

/**
 * Perform a single ForceAtlas2 iteration on the given matrices.
 * Line-for-line port of graphology's iterate.js.
 */
export function iterate(
    options: ForceAtlas2Options,
    NodeMatrix: Float32Array,
    EdgeMatrix: Float32Array,
): void {
    // Initializing variables
    let r: number, n: number, n1: number, n2: number, rn: number, e: number, w: number, g: number, s: number;

    const order = NodeMatrix.length,
        size = EdgeMatrix.length;

    const adjustSizes = options.adjustSizes;

    const thetaSquared = options.barnesHutTheta * options.barnesHutTheta;

    let outboundAttCompensation = 0,
        coefficient: number,
        xDist: number,
        yDist: number,
        ewc: number,
        distance: number,
        factor = 0;

    let RegionMatrix: number[] = [];

    // 1) Initializing layout data
    //-----------------------------

    // Resetting positions & computing max values
    for (n = 0; n < order; n += PPN) {
        NodeMatrix[n + NODE_OLD_DX] = NodeMatrix[n + NODE_DX];
        NodeMatrix[n + NODE_OLD_DY] = NodeMatrix[n + NODE_DY];
        NodeMatrix[n + NODE_DX] = 0;
        NodeMatrix[n + NODE_DY] = 0;
    }

    // If outbound attraction distribution, compensate
    if (options.outboundAttractionDistribution) {
        outboundAttCompensation = 0;
        for (n = 0; n < order; n += PPN) {
            outboundAttCompensation += NodeMatrix[n + NODE_MASS];
        }

        outboundAttCompensation /= order / PPN;
    }

    // 1.bis) Barnes-Hut computation
    //------------------------------

    if (options.barnesHutOptimize) {
        RegionMatrix = buildRegionMatrix(NodeMatrix, PPN, NODE_X, NODE_Y, NODE_MASS);
    }

    // 2) Repulsion
    //--------------
    // NOTES: adjustSizes = antiCollision & scalingRatio = coefficient

    if (options.barnesHutOptimize) {
        coefficient = options.scalingRatio;

        // Applying repulsion through regions
        for (n = 0; n < order; n += PPN) {
            // Computing leaf quad nodes iteration

            r = 0; // Starting with root region
            while (true) {
                if (RegionMatrix[r + REGION_FIRST_CHILD] >= 0) {
                    // The region has sub-regions

                    // We run the Barnes Hut test to see if we are at the right distance
                    distance =
                        Math.pow(NodeMatrix[n + NODE_X] - RegionMatrix[r + REGION_MASS_CENTER_X], 2) +
                        Math.pow(NodeMatrix[n + NODE_Y] - RegionMatrix[r + REGION_MASS_CENTER_Y], 2);

                    s = RegionMatrix[r + REGION_SIZE];

                    if ((4 * s * s) / distance < thetaSquared) {
                        // We treat the region as a single body, and we repulse

                        xDist = NodeMatrix[n + NODE_X] - RegionMatrix[r + REGION_MASS_CENTER_X];
                        yDist = NodeMatrix[n + NODE_Y] - RegionMatrix[r + REGION_MASS_CENTER_Y];

                        if (adjustSizes === true) {
                            //-- Linear Anti-collision Repulsion
                            if (distance > 0) {
                                factor =
                                    (coefficient * NodeMatrix[n + NODE_MASS] * RegionMatrix[r + REGION_MASS]) /
                                    distance;

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            } else if (distance < 0) {
                                factor =
                                    (-coefficient * NodeMatrix[n + NODE_MASS] * RegionMatrix[r + REGION_MASS]) /
                                    Math.sqrt(distance);

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            }
                        } else {
                            //-- Linear Repulsion
                            if (distance > 0) {
                                factor =
                                    (coefficient * NodeMatrix[n + NODE_MASS] * RegionMatrix[r + REGION_MASS]) /
                                    distance;

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            }
                        }

                        // When this is done, we iterate. We have to look at the next sibling.
                        r = RegionMatrix[r + REGION_NEXT_SIBLING];
                        if (r < 0) break; // No next sibling: we have finished the tree

                        continue;
                    } else {
                        // The region is too close and we have to look at sub-regions
                        r = RegionMatrix[r + REGION_FIRST_CHILD];
                        continue;
                    }
                } else {
                    // The region has no sub-region
                    // If there is a node r[0] and it is not n, then repulse
                    rn = RegionMatrix[r + REGION_NODE];

                    if (rn >= 0 && rn !== n) {
                        xDist = NodeMatrix[n + NODE_X] - NodeMatrix[rn + NODE_X];
                        yDist = NodeMatrix[n + NODE_Y] - NodeMatrix[rn + NODE_Y];

                        distance = xDist * xDist + yDist * yDist;

                        if (adjustSizes === true) {
                            //-- Linear Anti-collision Repulsion
                            if (distance > 0) {
                                factor =
                                    (coefficient * NodeMatrix[n + NODE_MASS] * NodeMatrix[rn + NODE_MASS]) /
                                    distance;

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            } else if (distance < 0) {
                                factor =
                                    (-coefficient * NodeMatrix[n + NODE_MASS] * NodeMatrix[rn + NODE_MASS]) /
                                    Math.sqrt(distance);

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            }
                        } else {
                            //-- Linear Repulsion
                            if (distance > 0) {
                                factor =
                                    (coefficient * NodeMatrix[n + NODE_MASS] * NodeMatrix[rn + NODE_MASS]) /
                                    distance;

                                NodeMatrix[n + NODE_DX] += xDist * factor;
                                NodeMatrix[n + NODE_DY] += yDist * factor;
                            }
                        }
                    }

                    // When this is done, we iterate. We have to look at the next sibling.
                    r = RegionMatrix[r + REGION_NEXT_SIBLING];

                    if (r < 0) break; // No next sibling: we have finished the tree

                    continue;
                }
            }
        }
    } else {
        coefficient = options.scalingRatio;

        // Square iteration
        for (n1 = 0; n1 < order; n1 += PPN) {
            for (n2 = 0; n2 < n1; n2 += PPN) {
                // Common to both methods
                xDist = NodeMatrix[n1 + NODE_X] - NodeMatrix[n2 + NODE_X];
                yDist = NodeMatrix[n1 + NODE_Y] - NodeMatrix[n2 + NODE_Y];

                if (adjustSizes === true) {
                    //-- Anticollision Linear Repulsion
                    distance =
                        Math.sqrt(xDist * xDist + yDist * yDist) -
                        NodeMatrix[n1 + NODE_SIZE] -
                        NodeMatrix[n2 + NODE_SIZE];

                    if (distance > 0) {
                        factor =
                            (coefficient * NodeMatrix[n1 + NODE_MASS] * NodeMatrix[n2 + NODE_MASS]) /
                            distance /
                            distance;

                        // Updating nodes' dx and dy
                        NodeMatrix[n1 + NODE_DX] += xDist * factor;
                        NodeMatrix[n1 + NODE_DY] += yDist * factor;

                        NodeMatrix[n2 + NODE_DX] -= xDist * factor;
                        NodeMatrix[n2 + NODE_DY] -= yDist * factor;
                    } else if (distance < 0) {
                        factor = 100 * coefficient * NodeMatrix[n1 + NODE_MASS] * NodeMatrix[n2 + NODE_MASS];

                        // Updating nodes' dx and dy
                        NodeMatrix[n1 + NODE_DX] += xDist * factor;
                        NodeMatrix[n1 + NODE_DY] += yDist * factor;

                        NodeMatrix[n2 + NODE_DX] -= xDist * factor;
                        NodeMatrix[n2 + NODE_DY] -= yDist * factor;
                    }
                } else {
                    //-- Linear Repulsion
                    distance = Math.sqrt(xDist * xDist + yDist * yDist);

                    if (distance > 0) {
                        factor =
                            (coefficient * NodeMatrix[n1 + NODE_MASS] * NodeMatrix[n2 + NODE_MASS]) /
                            distance /
                            distance;

                        // Updating nodes' dx and dy
                        NodeMatrix[n1 + NODE_DX] += xDist * factor;
                        NodeMatrix[n1 + NODE_DY] += yDist * factor;

                        NodeMatrix[n2 + NODE_DX] -= xDist * factor;
                        NodeMatrix[n2 + NODE_DY] -= yDist * factor;
                    }
                }
            }
        }
    }

    // 3) Gravity
    //------------
    g = options.gravity / options.scalingRatio;
    coefficient = options.scalingRatio;
    for (n = 0; n < order; n += PPN) {
        factor = 0;

        // Common to both methods
        xDist = NodeMatrix[n + NODE_X];
        yDist = NodeMatrix[n + NODE_Y];
        distance = Math.sqrt(Math.pow(xDist, 2) + Math.pow(yDist, 2));

        if (options.strongGravityMode) {
            //-- Strong gravity
            if (distance > 0) factor = coefficient * NodeMatrix[n + NODE_MASS] * g;
        } else {
            //-- Linear Anti-collision Repulsion n
            if (distance > 0) factor = (coefficient * NodeMatrix[n + NODE_MASS] * g) / distance;
        }

        // Updating node's dx and dy
        NodeMatrix[n + NODE_DX] -= xDist * factor;
        NodeMatrix[n + NODE_DY] -= yDist * factor;
    }

    // 4) Attraction
    //---------------
    coefficient = 1 * (options.outboundAttractionDistribution ? outboundAttCompensation : 1);

    for (e = 0; e < size; e += PPE) {
        n1 = EdgeMatrix[e + EDGE_SOURCE];
        n2 = EdgeMatrix[e + EDGE_TARGET];
        w = EdgeMatrix[e + EDGE_WEIGHT];

        // Edge weight influence
        ewc = Math.pow(w, options.edgeWeightInfluence);

        // Common measures
        xDist = NodeMatrix[n1 + NODE_X] - NodeMatrix[n2 + NODE_X];
        yDist = NodeMatrix[n1 + NODE_Y] - NodeMatrix[n2 + NODE_Y];

        // Applying attraction to nodes
        if (adjustSizes === true) {
            distance =
                Math.sqrt(xDist * xDist + yDist * yDist) -
                NodeMatrix[n1 + NODE_SIZE] -
                NodeMatrix[n2 + NODE_SIZE];

            if (options.linLogMode) {
                if (options.outboundAttractionDistribution) {
                    //-- LinLog Degree Distributed Anti-collision Attraction
                    if (distance > 0) {
                        factor =
                            (-coefficient * ewc * Math.log(1 + distance)) /
                            distance /
                            NodeMatrix[n1 + NODE_MASS];
                    }
                } else {
                    //-- LinLog Anti-collision Attraction
                    if (distance > 0) {
                        factor = (-coefficient * ewc * Math.log(1 + distance)) / distance;
                    }
                }
            } else {
                if (options.outboundAttractionDistribution) {
                    //-- Linear Degree Distributed Anti-collision Attraction
                    if (distance > 0) {
                        factor = (-coefficient * ewc) / NodeMatrix[n1 + NODE_MASS];
                    }
                } else {
                    //-- Linear Anti-collision Attraction
                    if (distance > 0) {
                        factor = -coefficient * ewc;
                    }
                }
            }
        } else {
            distance = Math.sqrt(Math.pow(xDist, 2) + Math.pow(yDist, 2));

            if (options.linLogMode) {
                if (options.outboundAttractionDistribution) {
                    //-- LinLog Degree Distributed Attraction
                    if (distance > 0) {
                        factor =
                            (-coefficient * ewc * Math.log(1 + distance)) /
                            distance /
                            NodeMatrix[n1 + NODE_MASS];
                    }
                } else {
                    //-- LinLog Attraction
                    if (distance > 0) factor = (-coefficient * ewc * Math.log(1 + distance)) / distance;
                }
            } else {
                if (options.outboundAttractionDistribution) {
                    //-- Linear Attraction Mass Distributed
                    // NOTE: Distance is set to 1 to override next condition
                    distance = 1;
                    factor = (-coefficient * ewc) / NodeMatrix[n1 + NODE_MASS];
                } else {
                    //-- Linear Attraction
                    // NOTE: Distance is set to 1 to override next condition
                    distance = 1;
                    factor = -coefficient * ewc;
                }
            }
        }

        // Updating nodes' dx and dy
        if (distance > 0) {
            // Updating nodes' dx and dy
            NodeMatrix[n1 + NODE_DX] += xDist * factor;
            NodeMatrix[n1 + NODE_DY] += yDist * factor;

            NodeMatrix[n2 + NODE_DX] -= xDist * factor;
            NodeMatrix[n2 + NODE_DY] -= yDist * factor;
        }
    }

    // 5) Apply Forces
    //-----------------
    let force: number, swinging: number, traction: number, nodespeed: number, newX: number, newY: number;

    // MATH: sqrt and square distances
    if (adjustSizes === true) {
        for (n = 0; n < order; n += PPN) {
            if (NodeMatrix[n + NODE_FIXED] !== 1) {
                force = Math.sqrt(
                    Math.pow(NodeMatrix[n + NODE_DX], 2) + Math.pow(NodeMatrix[n + NODE_DY], 2),
                );

                if (force > MAX_FORCE) {
                    NodeMatrix[n + NODE_DX] = (NodeMatrix[n + NODE_DX] * MAX_FORCE) / force;
                    NodeMatrix[n + NODE_DY] = (NodeMatrix[n + NODE_DY] * MAX_FORCE) / force;
                }

                swinging =
                    NodeMatrix[n + NODE_MASS] *
                    Math.sqrt(
                        (NodeMatrix[n + NODE_OLD_DX] - NodeMatrix[n + NODE_DX]) *
                            (NodeMatrix[n + NODE_OLD_DX] - NodeMatrix[n + NODE_DX]) +
                            (NodeMatrix[n + NODE_OLD_DY] - NodeMatrix[n + NODE_DY]) *
                                (NodeMatrix[n + NODE_OLD_DY] - NodeMatrix[n + NODE_DY]),
                    );

                traction =
                    Math.sqrt(
                        (NodeMatrix[n + NODE_OLD_DX] + NodeMatrix[n + NODE_DX]) *
                            (NodeMatrix[n + NODE_OLD_DX] + NodeMatrix[n + NODE_DX]) +
                            (NodeMatrix[n + NODE_OLD_DY] + NodeMatrix[n + NODE_DY]) *
                                (NodeMatrix[n + NODE_OLD_DY] + NodeMatrix[n + NODE_DY]),
                    ) / 2;

                nodespeed = (0.1 * Math.log(1 + traction)) / (1 + Math.sqrt(swinging));

                // Updating node's positon
                newX = NodeMatrix[n + NODE_X] + NodeMatrix[n + NODE_DX] * (nodespeed / options.slowDown);
                NodeMatrix[n + NODE_X] = newX;

                newY = NodeMatrix[n + NODE_Y] + NodeMatrix[n + NODE_DY] * (nodespeed / options.slowDown);
                NodeMatrix[n + NODE_Y] = newY;
            }
        }
    } else {
        for (n = 0; n < order; n += PPN) {
            if (NodeMatrix[n + NODE_FIXED] !== 1) {
                swinging =
                    NodeMatrix[n + NODE_MASS] *
                    Math.sqrt(
                        (NodeMatrix[n + NODE_OLD_DX] - NodeMatrix[n + NODE_DX]) *
                            (NodeMatrix[n + NODE_OLD_DX] - NodeMatrix[n + NODE_DX]) +
                            (NodeMatrix[n + NODE_OLD_DY] - NodeMatrix[n + NODE_DY]) *
                                (NodeMatrix[n + NODE_OLD_DY] - NodeMatrix[n + NODE_DY]),
                    );

                traction =
                    Math.sqrt(
                        (NodeMatrix[n + NODE_OLD_DX] + NodeMatrix[n + NODE_DX]) *
                            (NodeMatrix[n + NODE_OLD_DX] + NodeMatrix[n + NODE_DX]) +
                            (NodeMatrix[n + NODE_OLD_DY] + NodeMatrix[n + NODE_DY]) *
                                (NodeMatrix[n + NODE_OLD_DY] + NodeMatrix[n + NODE_DY]),
                    ) / 2;

                nodespeed =
                    (NodeMatrix[n + NODE_CONVERGENCE] * Math.log(1 + traction)) / (1 + Math.sqrt(swinging));

                // Updating node convergence
                NodeMatrix[n + NODE_CONVERGENCE] = Math.min(
                    1,
                    Math.sqrt(
                        (nodespeed *
                            (Math.pow(NodeMatrix[n + NODE_DX], 2) + Math.pow(NodeMatrix[n + NODE_DY], 2))) /
                            (1 + Math.sqrt(swinging)),
                    ),
                );

                // Updating node's positon
                newX = NodeMatrix[n + NODE_X] + NodeMatrix[n + NODE_DX] * (nodespeed / options.slowDown);
                NodeMatrix[n + NODE_X] = newX;

                newY = NodeMatrix[n + NODE_Y] + NodeMatrix[n + NODE_DY] * (nodespeed / options.slowDown);
                NodeMatrix[n + NODE_Y] = newY;
            }
        }
    }
}

// ── Graph → matrix conversion (mirrors graphology's helpers.js) ──────

export interface ReferenceMatrices {
    nodeMatrix: Float32Array;
    edgeMatrix: Float32Array;
    /** node name → matrix offset (i * PPN) */
    index: Record<string, number>;
}

/**
 * Convert an IGraph into the reference 10-field matrices.
 * Mass follows graphology's convention: 1 + weighted degree.
 */
export function graphToMatrices(graph: IGraph): ReferenceMatrices {
    const numNodes = graph.nodes.length;
    const numEdges = graph.edges.length;

    const nodeMatrix = new Float32Array(numNodes * PPN);
    const edgeMatrix = new Float32Array(numEdges * PPE);
    const index: Record<string, number> = Object.create(null);

    for (let i = 0; i < numNodes; i++) {
        const node = graph.nodes[i];
        const n = i * PPN;
        index[node.name] = n;

        nodeMatrix[n + NODE_X] = node.x ?? defaultNodeX(i);
        nodeMatrix[n + NODE_Y] = node.y ?? defaultNodeY(i);
        nodeMatrix[n + NODE_DX] = 0;
        nodeMatrix[n + NODE_DY] = 0;
        nodeMatrix[n + NODE_OLD_DX] = 0;
        nodeMatrix[n + NODE_OLD_DY] = 0;
        nodeMatrix[n + NODE_MASS] = node.mass ?? 1; // degree added below
        nodeMatrix[n + NODE_CONVERGENCE] = 1;
        nodeMatrix[n + NODE_SIZE] = node.size ?? 1;
        nodeMatrix[n + NODE_FIXED] = node.fixed ? 1 : 0;
    }

    for (let i = 0; i < numEdges; i++) {
        const edge = graph.edges[i];
        const e = i * PPE;
        const sn = index[edge.source];
        const tn = index[edge.target];
        const w = edge.weight ?? 1;

        edgeMatrix[e + EDGE_SOURCE] = sn;
        edgeMatrix[e + EDGE_TARGET] = tn;
        edgeMatrix[e + EDGE_WEIGHT] = w;

        // mass = 1 + weighted degree, accumulated with f32 rounding like
        // graphology's helpers (skipped when the caller fixed the mass)
        if (graph.nodes[sn / PPN].mass === undefined) nodeMatrix[sn + NODE_MASS] += w;
        if (graph.nodes[tn / PPN].mass === undefined) nodeMatrix[tn + NODE_MASS] += w;
    }

    return { nodeMatrix, edgeMatrix, index };
}

/**
 * Run the full layout on the CPU. Semantically identical to running
 * graphology's synchronous layout. Returns the raw 10-field node matrix.
 */
export function forceAtlas2CPU(graph: IGraph, options: ForceAtlas2Options): Float32Array {
    const iterations = options.iterations ?? 200;
    const { nodeMatrix, edgeMatrix } = graphToMatrices(graph);

    for (let i = 0; i < iterations; i++) {
        iterate(options, nodeMatrix, edgeMatrix);
    }

    return nodeMatrix;
}
