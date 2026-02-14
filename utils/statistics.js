/**
 * Statistics utility for batch translation metrics
 * Ported from DeepLTestBench latency.py
 *
 * Computes:
 * - Latency distribution: P50/P95/P99 percentiles, mean, std, min, max
 * - Throughput: Characters/second, requests/second
 * - Reliability: Success rate, error distribution
 * - Gates evaluation: Pass/fail based on thresholds
 */

const stats = require('simple-statistics');

/**
 * Compute latency metrics from translation results
 * @param {Array} results - Array of result objects with latencyMs and charCount
 * @param {number} totalTimeSeconds - Total elapsed time in seconds
 * @returns {Object} Latency and throughput metrics
 */
function computeLatencyMetrics(results, totalTimeSeconds) {
  if (!results || results.length === 0) {
    return {
      meanMs: 0,
      p50Ms: 0,
      p95Ms: 0,
      p99Ms: 0,
      stdMs: 0,
      minMs: 0,
      maxMs: 0,
      charsPerSecond: 0,
      requestsPerSecond: 0,
      totalRequests: 0,
      totalChars: 0
    };
  }

  const latencies = results.map(r => r.latencyMs);
  const totalChars = results.reduce((sum, r) => sum + r.charCount, 0);

  return {
    meanMs: stats.mean(latencies),
    p50Ms: stats.quantile(latencies, 0.50),
    p95Ms: stats.quantile(latencies, 0.95),
    p99Ms: stats.quantile(latencies, 0.99),
    stdMs: latencies.length > 1 ? stats.standardDeviation(latencies) : 0,
    minMs: stats.min(latencies),
    maxMs: stats.max(latencies),
    charsPerSecond: totalTimeSeconds > 0 ? totalChars / totalTimeSeconds : 0,
    requestsPerSecond: totalTimeSeconds > 0 ? results.length / totalTimeSeconds : 0,
    totalRequests: results.length,
    totalChars
  };
}

/**
 * Compute reliability metrics from translation results
 * @param {Array} results - Array of result objects with success flag
 * @returns {Object} Reliability metrics
 */
function computeReliabilityMetrics(results) {
  if (!results || results.length === 0) {
    return {
      successRate: 0,
      totalRequests: 0,
      successfulRequests: 0,
      failedRequests: 0
    };
  }

  const total = results.length;
  const successful = results.filter(r => r.success).length;

  return {
    successRate: (successful / total) * 100,
    totalRequests: total,
    successfulRequests: successful,
    failedRequests: total - successful
  };
}

/**
 * Check if metrics pass configured gates/thresholds
 * @param {Object} latencyMetrics - Latency metrics object
 * @param {Object} reliabilityMetrics - Reliability metrics object
 * @param {Object} gates - Gate configuration { p95LatencyMaxMs, successRateMin }
 * @returns {Object} { passed: boolean, failures: Array<string> }
 */
function checkGates(latencyMetrics, reliabilityMetrics, gates) {
  const failures = [];

  if (!gates) {
    return { passed: true, failures: [] };
  }

  // Check P95 latency gate
  if (gates.p95LatencyMaxMs && latencyMetrics.p95Ms > gates.p95LatencyMaxMs) {
    failures.push(
      `P95 latency ${latencyMetrics.p95Ms.toFixed(2)}ms exceeds threshold ${gates.p95LatencyMaxMs}ms`
    );
  }

  // Check success rate gate
  if (gates.successRateMin && reliabilityMetrics.successRate < gates.successRateMin) {
    failures.push(
      `Success rate ${reliabilityMetrics.successRate.toFixed(2)}% below threshold ${gates.successRateMin}%`
    );
  }

  return {
    passed: failures.length === 0,
    failures
  };
}

module.exports = {
  computeLatencyMetrics,
  computeReliabilityMetrics,
  checkGates
};
