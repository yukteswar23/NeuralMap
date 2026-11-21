import { nearestNeighbors } from './atlasui.js';

self.onmessage = (event) => {
  const { id, buffer, query, k = 12, dims = 8 } = event.data;
  try {
    self.postMessage({ id, result: nearestNeighbors(new Float32Array(buffer), query, { k, dims }) });
  } catch (error) {
    self.postMessage({ id, error: String(error?.message ?? error) });
  }
};

