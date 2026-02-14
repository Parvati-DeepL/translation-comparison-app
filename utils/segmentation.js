/**
 * Text segmentation utility
 * Ported from DeepLTestBench segmentation.py
 *
 * Supports three segmentation methods:
 * - sentence: Split on sentence-ending punctuation (. ! ?) followed by space
 * - line: Split on newlines
 * - paragraph: Split on double newlines
 */

function segmentText(text, method = "sentence") {
  if (!text || typeof text !== 'string') {
    return [];
  }

  // Line-based segmentation
  if (method === "line") {
    return text.split("\n")
      .map(line => line.trim())
      .filter(line => line.length > 0);
  }

  // Paragraph-based segmentation
  if (method === "paragraph") {
    return text.split(/\n\s*\n/)
      .map(p => p.trim())
      .filter(p => p.length > 0);
  }

  // Sentence-based segmentation (default)
  if (method === "sentence") {
    // Split on sentence-ending punctuation followed by space
    // Keep the punctuation with the sentence
    const sentences = text.split(/([.!?]+)\s+/);
    const result = [];

    // Recombine sentences with their punctuation
    for (let i = 0; i < sentences.length - 1; i += 2) {
      if (i + 1 < sentences.length) {
        const sentence = sentences[i] + sentences[i + 1];
        if (sentence.trim()) {
          result.push(sentence.trim());
        }
      }
    }

    // Handle last sentence if odd number of elements
    if (sentences.length % 2 === 1 && sentences[sentences.length - 1].trim()) {
      result.push(sentences[sentences.length - 1].trim());
    }

    // If no sentences found, return the whole text
    return result.length > 0 ? result : [text.trim()];
  }

  // Default fallback: return text as single segment
  return [text.trim()];
}

module.exports = { segmentText };
