// comment to test gitar
require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fetch = require('node-fetch');
const Anthropic = require('@anthropic-ai/sdk');
const { v4: uuidv4 } = require('uuid');
const { segmentText } = require('./utils/segmentation');
const { processBatchTranslation } = require('./utils/batch-processor');
const { computeLatencyMetrics, computeReliabilityMetrics, checkGates } = require('./utils/statistics');
const { computeFormattingMetrics } = require('./utils/formatting-metrics');
const { getSampleText, getAvailableTypes, generateBatchText, generateLargeText } = require('./utils/sample-text-generator');

const app = express();
const PORT = process.env.PORT || 8080;

app.use(cors());
app.use(express.json());
app.get('/', (req, res) => res.redirect('/home.html'));
app.use(express.static('public'));

const DEEPL_API_KEY   = process.env.DEEPL_API_KEY;
const OPENAI_API_KEY  = process.env.OPENAI_API_KEY;
const AZURE_API_KEY   = process.env.AZURE_API_KEY;

const batchJobs       = new Map();
const batchSSEClients = new Map();

// ─── Shared language maps ────────────────────────────────────────────────────

const LANG_NAMES = {
    'AR': 'Arabic', 'BG': 'Bulgarian', 'CS': 'Czech', 'DA': 'Danish',
    'DE': 'German', 'EL': 'Greek', 'EN-GB': 'British English',
    'EN-US': 'American English', 'EN': 'English', 'ES': 'Spanish',
    'ES-419': 'Latin American Spanish', 'ET': 'Estonian', 'FI': 'Finnish',
    'FR': 'French', 'HE': 'Hebrew', 'HU': 'Hungarian', 'ID': 'Indonesian',
    'IT': 'Italian', 'JA': 'Japanese', 'KO': 'Korean', 'LT': 'Lithuanian',
    'LV': 'Latvian', 'NB': 'Norwegian Bokmal', 'NL': 'Dutch', 'PL': 'Polish',
    'PT-BR': 'Brazilian Portuguese', 'PT-PT': 'European Portuguese',
    'PT': 'Portuguese', 'RO': 'Romanian', 'RU': 'Russian', 'SK': 'Slovak',
    'SL': 'Slovenian', 'SV': 'Swedish', 'TH': 'Thai', 'TR': 'Turkish',
    'UK': 'Ukrainian', 'VI': 'Vietnamese', 'ZH': 'Chinese',
    'ZH-HANS': 'Simplified Chinese', 'ZH-HANT': 'Traditional Chinese'
};

const GOOGLE_LANG_MAP = {
    'EN-GB': 'en', 'EN-US': 'en', 'PT-BR': 'pt', 'PT-PT': 'pt',
    'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW', 'ES-419': 'es', 'NB': 'no', 'HE': 'iw'
};

// Maps engine keys (as used in translations object) to display names
const ENGINE_DISPLAY = {
    deepl:   'DeepL',
    google:  'Google Translate',
    chatgpt: 'ChatGPT',
    azure:   'Azure Translator',
};

function normalizeDeepLSourceLang(lang) {
    return lang ? lang.split('-')[0] : undefined;
}

function mapToAzureLangCode(lang) {
    if (!lang) return undefined;
    const m = {
        'EN-GB': 'en', 'EN-US': 'en', 'EN': 'en', 'PT-BR': 'pt-br', 'PT-PT': 'pt-pt',
        'PT': 'pt', 'ZH-HANS': 'zh-Hans', 'ZH-HANT': 'zh-Hant', 'ZH': 'zh-Hans',
        'ES-419': 'es', 'NB': 'nb', 'HE': 'he'
    };
    return m[lang] || lang.toLowerCase();
}

// ─── Blind shuffle ───────────────────────────────────────────────────────────

function buildBlind(translations) {
    const engines = [
        { engine: 'DeepL',            text: translations.deepl   },
        { engine: 'Google Translate', text: translations.google  },
        { engine: 'ChatGPT',          text: translations.chatgpt },
        { engine: 'Azure Translator', text: translations.azure   },
    ].filter(e => e.text?.trim());

    // Fresh random order every request — no fixed positional bias
    for (let i = engines.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [engines[i], engines[j]] = [engines[j], engines[i]];
    }

    const labels  = ['A', 'B', 'C', 'D'].slice(0, engines.length);
    const mapping = Object.fromEntries(labels.map((l, i) => [l, engines[i].engine]));
    const ordered = engines.map(e => e.text);
    return { ordered, mapping, labels };
}

// ─── Pure analysis functions ─────────────────────────────────────────────────

async function runGemba(anthropicKey, { source_text, target_lang, source_lang, translations }) {
    const { ordered, mapping } = buildBlind(translations);
    if (ordered.length < 2) throw new Error('At least 2 translations required');

    const userAnthropic  = new Anthropic({ apiKey: anthropicKey });
    const candidateLines = ordered.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

    const message = await userAnthropic.messages.create({
        model: 'claude-sonnet-4-5-20250929',
        max_tokens: 2500,
        messages: [{ role: 'user', content:
`You are a professional translation evaluator. Score each candidate translation on five dimensions. Return ONLY a JSON array — no explanation, no markdown.

Source language: ${source_lang || 'unknown'}
Target language: ${target_lang}

Source:
${source_text}

Candidates:
${candidateLines}

---
Five Quality Dimensions
Each translation is evaluated independently on five dimensions:

1. Accuracy
Definition: Does the translation convey the same meaning as the source?

Key Issues to Identify:
Omissions
Additions
Mistranslations
Number/date errors
Negation errors

Scoring Criteria:
5: Complete, faithful rendering of source meaning. No omissions or additions.
4: Meaning preserved; minor imprecision that doesn't change intent (e.g., slight over-specification).
3: Core meaning preserved but with notable gaps — a secondary point is missed or slightly distorted.
2: Meaning partially conveyed; major omission or distortion of an important element.
1: Meaning lost, reversed, or dangerously incorrect (e.g., negation error in legal/medical context).

2. Fluency
Definition: Does the translation read naturally in the target language?

Key Issues to Identify:
Awkward phrasing
Unnatural word order
Grammatical errors
Calques (source language patterns forced into target language)

Scoring Criteria:
5: Reads perfectly naturally. Native speaker would not suspect it's a translation.
4: Reads well; one or two slightly unusual phrasings that don't impede reading.
3: Generally readable but with multiple awkward constructions or minor grammar issues.
2: Difficult to read. Frequent grammar errors, unnatural word order, or obvious "translationese."
1: Incomprehensible or riddled with errors. Cannot be understood without reference to source.

3. Terminology
Definition: Are domain-specific terms translated correctly and consistently?

Key Issues to Identify:
Incorrect technical terms
Inconsistent use of the same term
Failure to follow industry conventions

Scoring Criteria:
5: All domain terms translated correctly using industry-standard equivalents.
4: Terms mostly correct; one minor term uses an acceptable alternative.
3: Some terms correct but others use generic translations instead of domain-specific ones.
2: Multiple key terms wrong — would confuse a domain expert reading the translation.
1: Terminology completely wrong. Terms invented or sourced from wrong domain.

4. Style
Definition: Does the translation match the appropriate register, tone, and formality?

Key Issues to Identify:
Formal/informal mismatch
Overly literal rendering
Failure to adapt cultural references
Inappropriate level of directness

Note: Marketing copy requires creative adaptation; legal text requires precision.

5. Consistency
Definition: Are terms, style, and conventions applied uniformly across segments?

Key Issues to Identify:
Same source term translated differently across segments
Shifting formality levels
Inconsistent handling of brand names or technical concepts

Universal Scoring Scale (1-5):
5 Excellent: Indistinguishable from professional human translation. No errors detected.
4 Good: Minor issues that don't affect meaning or readability. Publishable with light review.
3 Adequate: Understandable but with noticeable issues. Usable for internal purposes; needs editing for external use.
2 Poor: Significant errors affecting meaning or readability. Requires substantial rewriting.
1 Unusable: Critical errors, nonsensical output, or dangerous mistranslation. Must be retranslated from scratch.

CRITICAL SCORING RULES — apply before assigning any score:
- Never give 5/5 unless the translation is genuinely indistinguishable from professional human output. When in doubt, score 4.
- Always cite a specific word, phrase, or construction from the actual translation text to justify each score — generic observations like "reads naturally" are not acceptable on their own.
- Be actively critical. Look for subtle calques, register mismatches, and near-misses in terminology even when the translation appears good at first glance.


Return ONLY a JSON object with one key: "scores" (array). No explanation, no markdown, no wrapper text.

"scores" is an array of exactly ${ordered.length} objects (1-based index), one per candidate.
Each object must include: index, the five dimension scores (accuracy, fluency, terminology, style, consistency), a corresponding reason field for each dimension (accuracy_reason, fluency_reason, terminology_reason, style_reason, consistency_reason), and overall (the numeric average of the five scores).

Example shape (do not copy the example values — evaluate the actual translations):
{
  "scores": [{
    "index": 1,
    "accuracy": 5, "accuracy_reason": "Preserves all source elements including the conditional 'should this occur'; no omissions detected.",
    "fluency": 4, "fluency_reason": "'Pursuant to the above' is slightly stilted — a native speaker would likely write 'as noted above'.",
    "terminology": 5, "terminology_reason": "Legal terms 'indemnification' and 'force majeure' are correctly retained.",
    "style": 4, "style_reason": "Formal register is maintained throughout; the opening clause is marginally over-literal.",
    "consistency": 5, "consistency_reason": "'Party' and 'agreement' are used uniformly with no drift.",
    "overall": 4.6
  }]
}`
        }]
    });

    const rawText   = message.content[0].text.trim();
    const jsonMatch = rawText.match(/\{[\s\S]*\}/);
    if (!jsonMatch) throw new Error('Invalid GEMBA response');
    const parsed = JSON.parse(jsonMatch[0]);
    const dims   = ['accuracy', 'fluency', 'terminology', 'style', 'consistency'];
    const scores = (parsed.scores || parsed)
        .sort((a, b) => a.index - b.index)
        .map(s => {
            const vals    = dims.map(d => parseFloat(s[d]) || 0);
            const overall = parseFloat((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1));
            return { ...s, overall };
        });
    return { scores, mapping };
}

async function runRank(anthropicKey, { source_text, target_lang, source_lang, translations }) {
    const { ordered, mapping, labels } = buildBlind(translations);
    if (ordered.length < 2) throw new Error('At least 2 translations required');

    const userAnthropic  = new Anthropic({ apiKey: anthropicKey });
    const candidateLines = ordered.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

    const message = await userAnthropic.messages.create({
        model: 'claude-sonnet-4-5-20250929',
        max_tokens: 300,
        messages: [{ role: 'user', content:
`You are a professional translation quality judge.

**Goal**

The goal of this project is to assess the quality of different translations, also referred to as system outputs, of a given text. The quality of a translation is defined by its fluency, accuracy, consistency and fidelity to the original message. There can be several complex aspects to consider when judging the quality of a translation, but we would like you to summarise your judgements by ranking the translations according to the scale provided.


**Your task**

You will be given an input text and some translations of it. Your task is to assign each translation to a rank based on its quality.


**Ranking scale**

Think of the ranks as a grading scale, with rank 1 reserved for perfect translations and rank 10 for outputs that are completely unintelligible.

Rank 1: Perfect translation. This should only be used if even a human translator could not come up with anything better.

Rank 2: You could think of better translations, but this one sounds human and conveys the meaning quite well.

Ranks 3–4: Translations may contain minor errors, including but not limited to punctuation or capitalisation mistakes, as long as the meaning of the original text is fully preserved. Additionally, translations with minor omissions that do not affect the meaning, e.g. an omitted filler word, can still be placed in these ranks.

Ranks 5–6: You can understand the full meaning of the sentence or paragraph, but the translation is clearly machine-translated. Outputs containing several minor errors could also be placed in these ranks. Translations with minor omissions that only have a minor effect on the meaning can also be placed in these ranks.

Rank 7: Most of the translation makes sense, but a part contains a severe translation error that alters the meaning in a significant way. There is a clear mismatch between the source and the target in a specific section of the text, though the majority of it still matches the source.

Ranks 8–9: While parts of the translation are accurate, the majority of the text is so inaccurate that the meaning is unclear. Translations should also be placed in these ranks if critical parts of the source text have been omitted. Translations in these ranks should contain multiple severe errors or obvious mistranslations, meaning they no longer match the source text. Rank 8 should be used for minor hallucinations too.

Rank 10: You cannot understand the meaning of the translation at all; there is no text or the text is still in the source language. Severe hallucinations fall under this rank too.

It is okay if some ranks have no assigned translation and remain empty.

It is also okay if several translations have the same rank, if they are of comparable quality.


**Judging the translation quality**

* The focus of this assignment is on well-written translations of the source text, in the specified output language. The translations should convey the meaning of the input text. When ranking the translations please pay particular attention to the following aspects:

* The meaning of the input text is fully preserved.

* Any meaning that has been added to, or omitted from, the translation should be considered a mistake.

* The output text follows correct grammar, spelling, and typography rules for the intended output language.

* The output text has a consistent and appropriate style throughout.

* In this case, appropriateness means maintaining the implied style and audience of the input text. Examples of this may be the degree of formality, usage of idiomatic expressions, or linguistic styles, etc.

* The output text should use idiomatic expressions to reflect target language conventions, i.e. avoids non-fluent language.

* The output text should not read like a translation.

* The output text should match the formatting of the input text, i.e. bullet points, bold etc.

* Often, the target audience or purpose of the input text will not be completely clear. Nevertheless, you should use your best judgement when ranking. For example, if a text can have multiple meanings, consider all realistic interpretations as correct translations.

* If the translation has any new content (aka hallucination), i.e. text in the translation that does not correspond to the source text, this is considered a severe mistake and should be ranked worse.

* Important: If you spot any hallucinations such as strange, made-up content or the repetition of words/phrases, this should be reflected in the ranking. If the hallucination is minor, the translation should be sent to rank 8. If it's more severe, place it in rank 10.

Source language: ${source_lang || 'unknown'}
Target language: ${target_lang}

Source:
${source_text}

Candidates:
${candidateLines}

Assign each candidate translation a quality score from 1 (best) to 10 (worst).
Return ONLY JSON. Prefer a compact array of objects [{"index": <int 1..N>, "score": <int 1-10>}, ...] where index refers to the numbered candidate above.
Alternatively, a JSON object mapping indices to scores is allowed, e.g. {"1": 3, "2": 5}. No extra commentary.`
        }]
    });

    const jsonMatch = message.content[0].text.trim().match(/[\[{][\s\S]*[\]}]/);
    if (!jsonMatch) throw new Error('Invalid ranking response');
    const parsed = JSON.parse(jsonMatch[0]);
    const scores = Array.isArray(parsed)
        ? parsed.map(({ index, score }) => ({ index, score }))
        : Object.entries(parsed).map(([k, v]) => ({ index: parseInt(k), score: v }));
    return { scores, mapping, labels };
}

async function runPair(anthropicKey, { source_text, target_lang, source_lang, text_a, text_b }) {
    const userAnthropic = new Anthropic({ apiKey: anthropicKey });

    // Fresh random position swap per request — no fixed positional bias
    const swap            = Math.random() < 0.5;
    const [first, second] = swap ? [text_b, text_a] : [text_a, text_b];

    const message = await userAnthropic.messages.create({
        model: 'claude-sonnet-4-5-20250929',
        max_tokens: 20,
        messages: [{ role: 'user', content:
            `Given a source text${source_lang ? ` in ${source_lang}` : ''} and two translations${target_lang ? ` in ${target_lang}` : ''}, determine which is superior.\n\nSource: ${source_text}\n\ntranslation_a: ${first}\n\ntranslation_b: ${second}\n\nOnly output "translation_a", "translation_b", or "tie".`
        }]
    });

    const raw = message.content[0].text.trim().toLowerCase().replace(/[`"'\s]+/g, ' ').trim();
    let winner = 'tie';
    if (/^(translation[_\s-]*a|a)$/.test(raw))      winner = swap ? 'b' : 'a';
    else if (/^(translation[_\s-]*b|b)$/.test(raw)) winner = swap ? 'a' : 'b';

    return { winner };
}

// Runs pairwise for every combination of engines, returns win counts keyed by engine display name.
async function runAllPairs(anthropicKey, context, translations) {
    const engines = Object.entries(translations)
        .filter(([, text]) => text?.trim())
        .map(([key, text]) => ({ key, name: ENGINE_DISPLAY[key] || key, text }));

    const pairs = [];
    for (let i = 0; i < engines.length; i++) {
        for (let j = i + 1; j < engines.length; j++) {
            pairs.push([engines[i], engines[j]]);
        }
    }

    // Run all pairs concurrently
    const results = await Promise.all(
        pairs.map(([a, b]) =>
            runPair(anthropicKey, { ...context, text_a: a.text, text_b: b.text })
                .then(({ winner }) => ({ nameA: a.name, nameB: b.name, winner }))
        )
    );

    // Tally wins keyed by display name
    const wins = Object.fromEntries(engines.map(({ name }) => [name, 0]));
    for (const { nameA, nameB, winner } of results) {
        if (winner === 'a') wins[nameA]++;
        else if (winner === 'b') wins[nameB]++;
        // ties add nothing
    }

    return { wins, pairs: results };
}

// ─── Translation endpoints ───────────────────────────────────────────────────

app.post('/api/translate/deepl', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const deeplKey = req.headers['x-deepl-api-key'];
        if (!deeplKey) return res.status(400).json({ error: 'DeepL API key required in X-DeepL-API-Key header' });

        const start = process.hrtime.bigint();
        const response = await fetch('https://api.deepl.com/v2/translate', {
            method: 'POST',
            headers: { 'Authorization': `DeepL-Auth-Key ${deeplKey}`, 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: [text], target_lang, source_lang: normalizeDeepLSourceLang(source_lang) })
        });
        const data    = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);
        if (response.ok) res.json({ translation: data.translations[0].text, detected_source: data.translations[0].detected_source_language, latency });
        else res.status(response.status).json({ error: data.message || 'DeepL translation failed' });
    } catch (error) { res.status(500).json({ error: error.message }); }
});

app.post('/api/translate/google', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const googleKey = req.headers['x-google-api-key'];
        if (!googleKey) return res.status(400).json({ error: 'Google API key required in X-Google-API-Key header' });

        const start   = process.hrtime.bigint();
        const tgt     = GOOGLE_LANG_MAP[target_lang] || target_lang.toLowerCase();
        const src     = source_lang ? (GOOGLE_LANG_MAP[source_lang] || source_lang.toLowerCase()) : undefined;
        const response = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${googleKey}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ q: text, target: tgt, source: src, format: 'text' })
        });
        const data    = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);
        if (response.ok && data.data) res.json({ translation: data.data.translations[0].translatedText, detected_source: data.data.translations[0].detectedSourceLanguage || source_lang, latency });
        else res.json({ translation: `[Google Translation Demo] ${text}`, detected_source: source_lang || 'unknown', latency });
    } catch (error) {
        res.json({ translation: `[Google Translation Demo] ${req.body.text}`, detected_source: req.body.source_lang || 'unknown', latency: 0 });
    }
});

app.post('/api/translate/chatgpt', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const openaiKey = req.headers['x-openai-api-key'];
        if (!openaiKey) return res.status(400).json({ error: 'OpenAI API key required in X-OpenAI-API-Key header' });

        const start    = process.hrtime.bigint();
        const response = await fetch('https://api.openai.com/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${openaiKey}` },
            body: JSON.stringify({
                model: 'gpt-5', max_completion_tokens: 2000,
                messages: [{ role: 'user', content: `Translate the following text to ${LANG_NAMES[target_lang] || target_lang}. Provide ONLY the translation, no explanation or additional text:\n\n${text}` }]
            })
        });
        const data    = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);
        if (!response.ok) return res.status(response.status).json({ error: data.error?.message || 'ChatGPT translation failed' });
        res.json({ translation: data.choices[0].message.content.trim(), detected_source: source_lang || 'auto', latency });
    } catch (error) { res.status(500).json({ error: error.message }); }
});

app.post('/api/translate/azure', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const azureKey = req.headers['x-azure-api-key'];
        if (!azureKey) return res.status(400).json({ error: 'Azure API key required in X-Azure-API-Key header' });

        const start       = process.hrtime.bigint();
        const azureTarget = mapToAzureLangCode(target_lang);
        const azureSource = source_lang ? mapToAzureLangCode(source_lang) : undefined;
        let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTarget}`;
        if (azureSource) url += `&from=${azureSource}`;

        const response = await fetch(url, {
            method: 'POST',
            headers: { 'Ocp-Apim-Subscription-Key': azureKey, 'Content-Type': 'application/json' },
            body: JSON.stringify([{ text }])
        });
        const data    = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);
        if (response.ok && data[0]?.translations?.[0]) res.json({ translation: data[0].translations[0].text, detected_source: data[0].detectedLanguage?.language || source_lang || 'auto', latency });
        else res.status(response.status).json({ error: data.error?.message || 'Azure translation failed' });
    } catch (error) { res.status(500).json({ error: error.message }); }
});

// ─── Export ──────────────────────────────────────────────────────────────────

app.post('/api/export-csv', (req, res) => {
    try {
        const { data } = req.body;
        const headers = Object.keys(data[0] || {}).join(',');
        const rows    = data.map(row => Object.values(row).map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n');
        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', 'attachment; filename=translation-comparison.csv');
        res.send(`${headers}\n${rows}`);
    } catch (error) { res.status(500).json({ error: error.message }); }
});

// ─── Analysis endpoints ──────────────────────────────────────────────────────

app.post('/api/analyze-gemba', async (req, res) => {
    try {
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if ((req.body.translations ? Object.values(req.body.translations).filter(t => t?.trim()).length : 0) < 2)
            return res.status(400).json({ error: 'At least 2 translations required' });
        res.json(await runGemba(anthropicKey, req.body));
    } catch (error) {
        console.error('GEMBA error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/analyze-pair', async (req, res) => {
    try {
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!req.body.text_a || !req.body.text_b) return res.status(400).json({ error: 'Both translations required' });
        res.json(await runPair(anthropicKey, req.body));
    } catch (error) {
        console.error('Pair error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/analyze-rank', async (req, res) => {
    try {
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if ((req.body.translations ? Object.values(req.body.translations).filter(t => t?.trim()).length : 0) < 2)
            return res.status(400).json({ error: 'At least 2 translations required' });
        res.json(await runRank(anthropicKey, req.body));
    } catch (error) {
        console.error('Rank error:', error);
        res.status(500).json({ error: error.message });
    }
});

// ─── Overall winner endpoint ─────────────────────────────────────────────────
// Fans out to all three analysis methods in parallel, normalizes each signal
// to [0,1], and combines with equal weights (1/3 each) to pick an overall winner.
//
// Normalization:
//   GEMBA  — overall score 1–5  → score / 5             (higher = better)
//   Rank   — score 1–10        → (10 - score) / 9       (lower rank = better, inverted)
//   Pair   — win count          → wins / maxWins         (more wins = better)

app.post('/api/analyze-overall', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });

        const context = { source_text, target_lang, source_lang, translations };

        // Fan out all three in parallel
        const [gembaResult, rankResult, pairwiseResult] = await Promise.all([
            runGemba(anthropicKey, context),
            runRank(anthropicKey, context),
            runAllPairs(anthropicKey, context, translations),
        ]);

        // ── Resolve blind index → engine display name ─────────────────────────
        // buildBlind assigns labels A/B/C/D positionally, so index 1 = label A, etc.
        const LABELS = ['A', 'B', 'C', 'D'];

        const gembaByEngine = {};
        for (const s of gembaResult.scores) {
            const engine = gembaResult.mapping[LABELS[s.index - 1]];
            if (engine) gembaByEngine[engine] = s.overall; // 1–5
        }

        const rankByEngine = {};
        for (const s of rankResult.scores) {
            const engine = rankResult.mapping[LABELS[s.index - 1]];
            if (engine) rankByEngine[engine] = s.score; // 1–10, lower = better
        }

        // pairwiseResult.wins is already keyed by display name
        const pairWins = pairwiseResult.wins;
        const maxWins  = Math.max(...Object.values(pairWins), 1);

        // ── Combine signals ───────────────────────────────────────────────────
        const engineNames = [...new Set([
            ...Object.keys(gembaByEngine),
            ...Object.keys(rankByEngine),
            ...Object.keys(pairWins),
        ])];

        const WEIGHT = 1 / 3;

        const combined = engineNames.map(engine => {
            const gembaRaw = gembaByEngine[engine];
            const rankRaw  = rankByEngine[engine];
            const pairRaw  = pairWins[engine] ?? 0;

            const gembaScore = gembaRaw !== undefined ? gembaRaw / 5          : null;
            const rankScore  = rankRaw  !== undefined ? (10 - rankRaw) / 9    : null;
            const pairScore  = pairRaw  / maxWins;

            // Re-weight if a signal is missing for this engine
            const signals = [
                { value: gembaScore, weight: WEIGHT },
                { value: rankScore,  weight: WEIGHT },
                { value: pairScore,  weight: WEIGHT },
            ].filter(s => s.value !== null);

            const totalWeight   = signals.reduce((sum, s) => sum + s.weight, 0);
            const weightedScore = signals.reduce((sum, s) => sum + s.value * s.weight, 0) / totalWeight;

            return {
                engine,
                weightedScore: parseFloat(weightedScore.toFixed(4)),
                breakdown: {
                    gemba: gembaRaw !== undefined ? { raw: gembaRaw, normalized: parseFloat(gembaScore.toFixed(4)) } : null,
                    rank:  rankRaw  !== undefined ? { raw: rankRaw,  normalized: parseFloat(rankScore.toFixed(4))  } : null,
                    pair:                           { wins: pairRaw, normalized: parseFloat(pairScore.toFixed(4))  },
                },
            };
        });

        combined.sort((a, b) => b.weightedScore - a.weightedScore);

        res.json({
            winner:   combined[0]?.engine ?? null,
            rankings: combined,
            detail: {
                gemba:    gembaResult,
                rank:     rankResult,
                pairwise: pairwiseResult,
            },
        });
    } catch (error) {
        console.error('Overall analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// ─── Shuffle endpoint (used by pairwise in results.html) ─────────────────────

app.post('/api/shuffle', (req, res) => {
    try {
        const { translations } = req.body;
        res.json(buildBlind(translations));
    } catch (error) { res.status(500).json({ error: error.message }); }
});

// ─── Sample text ─────────────────────────────────────────────────────────────

app.get('/api/sample-text/types', (req, res) => {
    try { res.json({ types: getAvailableTypes() }); }
    catch (error) { res.status(500).json({ error: error.message }); }
});

app.get('/api/sample-text/:type', async (req, res) => {
    try {
        const { type } = req.params;
        const { batch, count, large, tagHandling } = req.query;
        if (large === 'true') {
            const text = await generateLargeText(type, tagHandling);
            return res.json({ text, type, mode: 'large', tagHandling: tagHandling || 'none', estimatedSegments: Math.floor(text.split(/[.!?]+\s+/).length) });
        }
        if (batch === 'true') return res.json({ text: generateBatchText(type, parseInt(count) || 3), type, paragraphs: parseInt(count) || 3 });
        res.json({ text: getSampleText(type, false), type });
    } catch (error) {
        console.error('Sample text error:', error);
        res.status(500).json({ error: error.message });
    }
});

// ─── Batch translation ───────────────────────────────────────────────────────

async function callProviderAPI(provider, text, sourceLang, targetLang, options = {}) {
    if (provider === 'deepl') {
        const body = { text: [text], target_lang: targetLang, source_lang: normalizeDeepLSourceLang(sourceLang) };
        if (options.tagHandling) { body.tag_handling = options.tagHandling; body.tag_handling_version = 'v2'; }
        const r = await fetch('https://api.deepl.com/v2/translate', { method: 'POST', headers: { 'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`, 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        const d = await r.json();
        if (r.ok && d.translations?.[0]) return { translation: d.translations[0].text, metadata: {} };
        throw new Error(d.message || 'DeepL failed');
    }
    if (provider === 'google') {
        const tgt = GOOGLE_LANG_MAP[targetLang] || targetLang.toLowerCase();
        const src = sourceLang ? (GOOGLE_LANG_MAP[sourceLang] || sourceLang.toLowerCase()) : undefined;
        const r = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ q: text, target: tgt, source: src }) });
        const d = await r.json();
        if (r.ok && d.data?.translations?.[0]) return { translation: d.data.translations[0].translatedText, metadata: {} };
        throw new Error('Google failed');
    }
    if (provider === 'chatgpt') {
        const r = await fetch('https://api.openai.com/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` }, body: JSON.stringify({ model: 'gpt-5', max_completion_tokens: 2000, messages: [{ role: 'user', content: `Translate to ${LANG_NAMES[targetLang] || targetLang}. ONLY the translation:\n\n${text}` }] }) });
        const d = await r.json();
        if (r.ok && d.choices?.[0]) return { translation: d.choices[0].message.content.trim(), metadata: {} };
        throw new Error(d.error?.message || 'ChatGPT failed');
    }
    if (provider === 'azure') {
        const azureTarget = mapToAzureLangCode(targetLang);
        const azureSource = sourceLang ? mapToAzureLangCode(sourceLang) : undefined;
        let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTarget}`;
        if (azureSource) url += `&from=${azureSource}`;
        const r = await fetch(url, { method: 'POST', headers: { 'Ocp-Apim-Subscription-Key': AZURE_API_KEY, 'Content-Type': 'application/json' }, body: JSON.stringify([{ text }]) });
        const d = await r.json();
        if (r.ok && d[0]?.translations?.[0]) return { translation: d[0].translations[0].text, metadata: {} };
        throw new Error(d.error?.message || 'Azure failed');
    }
    throw new Error(`Unknown provider: ${provider}`);
}

function broadcastToJobClients(jobId, eventType, data) {
    const clients = batchSSEClients.get(jobId);
    if (!clients?.length) return;
    const msg = `event: ${eventType}\ndata: ${JSON.stringify(data)}\n\n`;
    clients.forEach(c => { try { c.write(msg); } catch (e) { console.error('SSE write error:', e); } });
}

async function processBatchJob(jobId) {
    const job = batchJobs.get(jobId);
    if (!job) return;
    const { segments, config: { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates } } = job;
    try {
        for (const provider of providers) {
            for (const targetLang of targetLanguages) {
                const { results, totalTimeSeconds } = await processBatchTranslation(
                    segments,
                    seg => callProviderAPI(provider, seg, sourceLanguage, targetLang, { tagHandling }),
                    concurrency || 5
                );
                const latencyMetrics     = computeLatencyMetrics(results, totalTimeSeconds);
                const reliabilityMetrics = computeReliabilityMetrics(results);
                const formattingMetrics  = computeFormattingMetrics(results);
                const gateCheck          = checkGates(latencyMetrics, reliabilityMetrics, gates || {});
                job.results.push({ provider, targetLanguage: targetLang, segments: results, latencyMetrics, reliabilityMetrics, formattingMetrics, passedGates: gateCheck.passed, gateFailures: gateCheck.failures });
                job.completed += segments.length;
                broadcastToJobClients(jobId, 'progress', { completed: job.completed, total: segments.length * providers.length * targetLanguages.length });
            }
        }
        job.status = 'completed';
        broadcastToJobClients(jobId, 'complete', { jobId, summary: { results: job.results } });
    } catch (error) {
        console.error(`Job ${jobId} failed:`, error);
        job.status = 'failed'; job.error = error.message;
        broadcastToJobClients(jobId, 'error', { message: error.message });
    }
}

app.post('/api/batch/start', async (req, res) => {
    try {
        const { text, sourceLanguage, targetLanguages, providers, segmentationMethod, concurrency, tagHandling, gates } = req.body;
        if (!text || !sourceLanguage || !targetLanguages || !providers) return res.status(400).json({ error: 'Missing required fields' });
        if (!targetLanguages.length) return res.status(400).json({ error: 'targetLanguages must be non-empty' });
        if (!providers.length)       return res.status(400).json({ error: 'providers must be non-empty' });

        const segments = segmentText(text, segmentationMethod || 'sentence');
        if (!segments.length) return res.status(400).json({ error: 'No segments found' });

        const jobId = uuidv4();
        batchJobs.set(jobId, { jobId, status: 'running', segments, totalSegments: segments.length, completed: 0, results: [], config: { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates }, createdAt: new Date() });
        processBatchJob(jobId).catch(e => console.error(`Job ${jobId} error:`, e));
        res.json({ jobId, totalSegments: segments.length, segments: segments.slice(0, 5) });
    } catch (error) { res.status(500).json({ error: error.message }); }
});

app.get('/api/batch/stream/:jobId', (req, res) => {
    const { jobId } = req.params;
    if (!batchJobs.has(jobId)) return res.status(404).json({ error: 'Job not found' });
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();
    if (!batchSSEClients.has(jobId)) batchSSEClients.set(jobId, []);
    batchSSEClients.get(jobId).push(res);
    res.write(`event: status\ndata: ${JSON.stringify({ status: batchJobs.get(jobId).status })}\n\n`);
    req.on('close', () => {
        const clients = batchSSEClients.get(jobId);
        if (clients) { const i = clients.indexOf(res); if (i !== -1) clients.splice(i, 1); }
    });
});

app.get('/api/batch/export/:jobId', (req, res) => {
    try {
        const job = batchJobs.get(req.params.jobId);
        if (!job) return res.status(404).json({ error: 'Job not found' });
        if (job.status !== 'completed') return res.status(400).json({ error: 'Job not completed yet' });

        const rows = [['Provider','Language','P50_ms','P95_ms','P99_ms','Mean_ms','Success_Rate_%','Chars_Per_Sec','Req_Per_Sec','Placeholder_Integrity_%','HTML_Tag_Preservation_%','HTML_Nesting_Valid_%','Whitespace_Preservation_%','JSON_Validity_Preserved_%','Gates_Passed']];
        job.results.forEach(r => {
            const f = r.formattingMetrics || {};
            rows.push([r.provider, r.targetLanguage, r.latencyMetrics.p50Ms.toFixed(2), r.latencyMetrics.p95Ms.toFixed(2), r.latencyMetrics.p99Ms.toFixed(2), r.latencyMetrics.meanMs.toFixed(2), r.reliabilityMetrics.successRate.toFixed(2), r.latencyMetrics.charsPerSecond.toFixed(2), r.latencyMetrics.requestsPerSecond.toFixed(2), (f.placeholderIntegrityRate||100).toFixed(2), (f.htmlTagPreservationRate||100).toFixed(2), (f.htmlNestingValidRate||100).toFixed(2), (f.whitespacePreservationScore||100).toFixed(2), (f.jsonValidityPreservedRate||100).toFixed(2), r.passedGates ? 'Yes' : 'No']);
        });
        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', `attachment; filename=batch-results-${req.params.jobId}.csv`);
        res.send(rows.map(r => r.join(',')).join('\n'));
    } catch (error) { res.status(500).json({ error: error.message }); }
});

app.listen(PORT, () => console.log(`Translation Quality Dashboard running on http://localhost:${PORT}`));
