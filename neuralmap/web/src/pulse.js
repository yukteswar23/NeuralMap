// Pure rule for when the signal flow may emit particles. Particles depict ONE step of training time,
// so they fire only for a single new live frame or a single replay step (play / scrub by one).
// Bulk loads, gap fills, replacements, follow-jumps and multi-frame scrubs never pulse.

/** @param {{source: string, prev: number, cursor: number, hasFrame?: boolean}} e  a store 'cursor' detail */
export function shouldPulse({ source, prev, cursor, hasFrame = true }) {
  if (!hasFrame || prev === undefined || prev < 0) return false;
  if (source === 'live') return cursor === prev + 1;   // exactly one newer frame
  if (source === 'user') return Math.abs(cursor - prev) === 1;
  return false;
}
