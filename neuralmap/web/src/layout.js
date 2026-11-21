// Vertical-tower layout: input at the top, depth increases along -Y.

export const SPACING = 3.2;             // minimum centre-to-centre distance between consecutive layers
/** Tallest outline box any glyph may have. Every glyph keeps all of its geometry inside its own box,
 *  so with boxes <= 0.6 * SPACING there is always >= 0.4 * SPACING of empty slab between layers. */
export const SLAB = 0.6 * SPACING;

// Outline-box heights. Pillar kinds use the full slab so the unit pillars (which must stay inside the
// box) get the most vertical resolution.
const HEIGHT = {
  embedding: 0.8, linear: SLAB, conv: SLAB, attention: SLAB,
  norm: 0.4, activation: 1.0, pool: 0.6, other: 0.6,
};
// embedding/attention get a wider footprint (brief); conv too, so its feature-map tiles stay legible
const WIDE = new Set(['embedding', 'attention', 'conv']);

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// Isometric camera (scene.js ISO_DIR = (1, 0.82, 1)): elevation e with tan(e) = 0.82 / sqrt(2). A box of
// half-width a reaches sqrt(2) * a * sin(e) below its centre on screen, i.e. sqrt(2) * tan(e) * a in units
// of world height. A wide layer above a narrow one would cover it completely at the fixed SPACING (mnist
// fc1 over fc2), so the gap grows until the lower box protrudes PROTRUDE below the upper one's front corner.
const ISO_DROP = 0.82;                 // sqrt(2) * tan(e): screen drop per unit half-width, in world y
const PROTRUDE = 2.6;

/** Centre-to-centre distance between an upper layer box `u` and the next lower box `l` ({w, h}). */
export function gapBetween(u, l) {
  const need = (u.h - l.h) / 2 + ISO_DROP * (u.w - l.w) / 2 + PROTRUDE;
  return Math.max(SPACING, need);
}

export function footprint(node) {
  const n = Math.max(1, node.n_units || 1);
  let w = clamp(Math.sqrt(n), 2, 10);
  if (WIDE.has(node.kind)) w = clamp(Math.max(w * 1.4, 6), 2, 10);
  return w;
}

/**
 * computeLayout(graph) -> Map(id -> {x, y, z, w, d, h, depth})
 * Extra properties on the returned Map:
 *   skips  : [{src, dst}]           skip edges (drawn separately as arcs)
 *   order  : [id]                   tower order, top to bottom
 *   bounds : {min:{x,y,z}, max:{x,y,z}, maxW}
 */
export function computeLayout(graph) {
  const layout = new Map();
  const nodes = (graph?.nodes ?? [])
    .map((n, i) => ({ n, i }))
    .sort((a, b) => (a.n.depth ?? 0) - (b.n.depth ?? 0) || a.i - b.i)
    .map((e) => e.n);

  let maxW = 2, y = 0, prev = null;
  nodes.forEach((node, i) => {
    const w = footprint(node);
    const box = { x: 0, y: 0, z: 0, w, d: w, h: HEIGHT[node.kind] ?? HEIGHT.other, depth: node.depth ?? i };
    if (prev) y -= gapBetween(prev, box);
    box.y = y;
    maxW = Math.max(maxW, w);
    layout.set(node.id, box);
    prev = box;
  });

  const ids = new Set(layout.keys());
  layout.skips = (graph?.edges ?? [])
    .filter((e) => e.kind === 'skip' && ids.has(e.src) && ids.has(e.dst))
    .map((e) => ({ src: e.src, dst: e.dst }));
  layout.order = nodes.map((n) => n.id);
  const bottom = y;
  layout.bounds = {
    min: { x: -maxW / 2, y: bottom - 1, z: -maxW / 2 },
    max: { x: maxW / 2, y: 1, z: maxW / 2 },
    maxW,
  };
  return layout;
}
