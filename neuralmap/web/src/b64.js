// Allocation-free base64 decoding for the 16x16 uint8 thumbnails that arrive with every frame.

// base64 -> bytes without intermediate strings (thumbnails arrive every frame)
const B64 = new Int16Array(128).fill(-1);
'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.split('').forEach((ch, i) => { B64[ch.charCodeAt(0)] = i; });
/** Decode base64 `str` into `out` (Uint8Array). Returns bytes written. */
export function decodeB64Into(str, out) {
  let buf = 0, bits = 0, n = 0;
  for (let i = 0; i < str.length && n < out.length; i++) {
    const v = B64[str.charCodeAt(i) & 127];
    if (v < 0) continue;              // '=' padding / whitespace
    buf = ((buf << 6) | v) & 0xffffff;   // only the low bits are ever read
    bits += 6;
    if (bits >= 8) { bits -= 8; out[n++] = (buf >> bits) & 255; }
  }
  return n;
}

