// NeuralMap visual language: pure black field, primary palette, monospace instrument type.

export const C = { bg:0x000000, blue:0x1f3bff, yellow:0xf4e409, red:0xff2a1f, white:0xf2f2f2, grey:0x3a3a3a };
export const CSS = { bg:'#000', blue:'#1f3bff', yellow:'#f4e409', red:'#ff2a1f', white:'#f2f2f2', grey:'#3a3a3a', dim:'#8a8a8a' };

export const FONT = '"JetBrains Mono", "SFMono-Regular", Consolas, monospace';

// Accent colour per layer kind (used by placeholders now, glyphs later).
export const KIND_COLOR = {
  embedding: C.blue,
  linear: C.blue,
  conv: C.blue,
  attention: C.yellow,
  norm: C.white,
  activation: C.red,
  pool: C.white,
  other: C.grey,
};

export const kindColor = (kind) => KIND_COLOR[kind] ?? C.grey;
