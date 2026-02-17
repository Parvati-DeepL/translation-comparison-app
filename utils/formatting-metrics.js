/**
 * Formatting and Structure Integrity Metrics
 * Measures preservation of placeholders, HTML/XML tags, whitespace, and JSON structure
 */

/**
 * Extract placeholders from text
 * Supports: {name}, {0}, %s, %(name)s, ${var}, {{var}}, <x id="1">
 */
function extractPlaceholders(text) {
  const patterns = [
    /\{[^}]+\}/g,           // {name}, {0}, {name:format}
    /%\([^)]+\)[sd]/g,      // %(name)s, %(var)d
    /%[sd]/g,               // %s, %d
    /\$\{[^}]+\}/g,         // ${VAR}
    /\{\{[^}]+\}\}/g,       // {{var}}
    /<x\s+id=["'][^"']+["']\s*\/?>/g  // <x id="1">
  ];

  const placeholders = new Set();
  patterns.forEach(pattern => {
    const matches = text.match(pattern);
    if (matches) {
      matches.forEach(m => placeholders.add(m));
    }
  });

  return Array.from(placeholders);
}

/**
 * Extract HTML tags from text
 */
function extractHtmlTags(text) {
  const tagPattern = /<\/?([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>/g;
  const tags = [];
  let match;

  while ((match = tagPattern.exec(text)) !== null) {
    tags.push(match[1].toLowerCase());
  }

  return tags;
}

/**
 * Validate HTML nesting
 */
function isValidHtmlNesting(text) {
  const stack = [];
  const tagPattern = /<\/?([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>/g;
  let match;

  while ((match = tagPattern.exec(text)) !== null) {
    const fullTag = match[0];
    const tagName = match[1].toLowerCase();

    // Self-closing tags
    if (fullTag.endsWith('/>') || ['br', 'hr', 'img', 'input', 'meta', 'link'].includes(tagName)) {
      continue;
    }

    // Closing tag
    if (fullTag.startsWith('</')) {
      if (stack.length === 0 || stack[stack.length - 1] !== tagName) {
        return false;
      }
      stack.pop();
    } else {
      // Opening tag
      stack.push(tagName);
    }
  }

  return stack.length === 0;
}

/**
 * Compute whitespace similarity between source and target
 */
function computeWhitespaceSimilarity(source, target) {
  const sourceWs = source.replace(/\S/g, '');
  const targetWs = target.replace(/\S/g, '');

  if (sourceWs.length === 0 && targetWs.length === 0) return 100;
  if (sourceWs.length === 0 || targetWs.length === 0) return 0;

  // Simple character-level similarity
  const maxLen = Math.max(sourceWs.length, targetWs.length);
  const minLen = Math.min(sourceWs.length, targetWs.length);
  let matches = 0;

  for (let i = 0; i < minLen; i++) {
    if (sourceWs[i] === targetWs[i]) matches++;
  }

  return (matches / maxLen) * 100;
}

/**
 * Check if text is valid JSON
 */
function isValidJson(text) {
  try {
    JSON.parse(text);
    return true;
  } catch {
    return false;
  }
}

/**
 * Compute formatting metrics for a set of translation results
 */
function computeFormattingMetrics(results) {
  let totalSegments = 0;
  let segmentsWithPlaceholders = 0;
  let segmentsWithHtml = 0;
  let segmentsWithJson = 0;

  let placeholderMatches = 0;
  let placeholderTotal = 0;
  let htmlTagMatches = 0;
  let htmlTagTotal = 0;
  let htmlNestingValid = 0;
  let htmlNestingTotal = 0;
  let whitespaceScoreSum = 0;
  let jsonValidPreserved = 0;
  let jsonTotal = 0;

  results.forEach(result => {
    if (!result.success || !result.translation) return;

    totalSegments++;
    const source = result.segment;
    const target = result.translation;

    // Placeholder integrity
    const sourcePlaceholders = extractPlaceholders(source);
    const targetPlaceholders = extractPlaceholders(target);

    if (sourcePlaceholders.length > 0) {
      segmentsWithPlaceholders++;
      placeholderTotal += sourcePlaceholders.length;

      sourcePlaceholders.forEach(ph => {
        if (targetPlaceholders.includes(ph)) {
          placeholderMatches++;
        }
      });
    }

    // HTML tag preservation
    const sourceTags = extractHtmlTags(source);
    const targetTags = extractHtmlTags(target);

    if (sourceTags.length > 0) {
      segmentsWithHtml++;
      htmlTagTotal += sourceTags.length;

      // Count matching tags
      const sourceTagCounts = {};
      sourceTags.forEach(tag => {
        sourceTagCounts[tag] = (sourceTagCounts[tag] || 0) + 1;
      });

      const targetTagCounts = {};
      targetTags.forEach(tag => {
        targetTagCounts[tag] = (targetTagCounts[tag] || 0) + 1;
      });

      Object.keys(sourceTagCounts).forEach(tag => {
        const sourceCount = sourceTagCounts[tag];
        const targetCount = targetTagCounts[tag] || 0;
        htmlTagMatches += Math.min(sourceCount, targetCount);
      });

      // HTML nesting validation
      htmlNestingTotal++;
      if (isValidHtmlNesting(target)) {
        htmlNestingValid++;
      }
    }

    // Whitespace preservation
    whitespaceScoreSum += computeWhitespaceSimilarity(source, target);

    // JSON validity
    const sourceIsJson = isValidJson(source);
    const targetIsJson = isValidJson(target);

    if (sourceIsJson) {
      segmentsWithJson++;
      jsonTotal++;
      if (sourceIsJson === targetIsJson) {
        jsonValidPreserved++;
      }
    }
  });

  return {
    placeholderIntegrityRate: placeholderTotal > 0
      ? (placeholderMatches / placeholderTotal) * 100
      : 100,
    htmlTagPreservationRate: htmlTagTotal > 0
      ? (htmlTagMatches / htmlTagTotal) * 100
      : 100,
    htmlNestingValidRate: htmlNestingTotal > 0
      ? (htmlNestingValid / htmlNestingTotal) * 100
      : 100,
    whitespacePreservationScore: totalSegments > 0
      ? whitespaceScoreSum / totalSegments
      : 100,
    jsonValidityPreservedRate: jsonTotal > 0
      ? (jsonValidPreserved / jsonTotal) * 100
      : 100,
    segmentsWithPlaceholders,
    segmentsWithHtml,
    segmentsWithJson,
    totalSegments
  };
}

module.exports = {
  extractPlaceholders,
  extractHtmlTags,
  isValidHtmlNesting,
  computeWhitespaceSimilarity,
  isValidJson,
  computeFormattingMetrics
};
