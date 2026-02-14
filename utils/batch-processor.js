/**
 * Batch translation processor
 * Ported from DeepLTestBench concurrency.py
 *
 * Processes multiple translation segments concurrently with rate limiting
 * using p-limit semaphore-based concurrency control
 */

const pLimit = require('p-limit');

/**
 * Process batch translation with concurrency control
 * @param {Array} segments - Array of text segments to translate
 * @param {Function} translateFn - Async function that translates a single segment
 * @param {number} maxConcurrent - Maximum concurrent requests (default: 5)
 * @returns {Promise<Object>} { results: Array, totalTimeSeconds: number }
 */
async function processBatchTranslation(segments, translateFn, maxConcurrent = 5) {
  const limit = pLimit(maxConcurrent);
  const startTime = Date.now();

  // Create tasks with concurrency limiting
  const tasks = segments.map((segment, index) =>
    limit(async () => {
      const segmentStart = process.hrtime.bigint();

      try {
        // Call the translation function
        const result = await translateFn(segment);
        const latencyMs = Number((process.hrtime.bigint() - segmentStart) / 1000000n);

        return {
          index,
          segment,
          translation: result.translation,
          success: true,
          latencyMs,
          charCount: segment.length,
          metadata: result.metadata || {}
        };
      } catch (error) {
        const latencyMs = Number((process.hrtime.bigint() - segmentStart) / 1000000n);

        return {
          index,
          segment,
          translation: null,
          success: false,
          error: error.message,
          latencyMs,
          charCount: segment.length,
          metadata: {}
        };
      }
    })
  );

  // Execute all tasks with concurrency limit
  const results = await Promise.all(tasks);
  const totalTimeSeconds = (Date.now() - startTime) / 1000;

  return {
    results,
    totalTimeSeconds
  };
}

module.exports = { processBatchTranslation };
