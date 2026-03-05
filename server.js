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

// ─── Deterministic shuffle ───────────────────────────────────────────────────

function seededRandom(seed) {
    let h = 0;
    for (let i = 0; i < seed.length; i++) h = Math.imul(31, h) + seed.charCodeAt(i) | 0;
    return () => {
        h |= 0; h = h + 0x6D2B79F5 | 0;
        let t = Math.imul(h ^ h >>> 15, 1 | h);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
}

function deterministicShuffle(arr, seed) {
    const rng = seededRandom(seed);
    const out = [...arr];
    for (let i = out.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
}

// Builds shuffled candidates from a translations object.
// Same source_text + lang pair always yields the same label assignment.
function buildShuffled(translations, source_text, source_lang, target_lang) {
    const seed = `${source_lang || ''}::${target_lang || ''}::${source_text || ''}`;
    const engines = deterministicShuffle(
        [
            { engine: 'DeepL',            text: translations.deepl   },
            { engine: 'Google Translate', text: translations.google  },
            { engine: 'ChatGPT',          text: translations.chatgpt },
            { engine: 'Azure Translator', text: translations.azure   },
        ].filter(e => e.text?.trim()),
        seed
    );
    const labels  = ['A', 'B', 'C', 'D'].slice(0, engines.length);
    const mapping = Object.fromEntries(labels.map((l, i) => [l, engines[i].engine]));
    const ordered = engines.map(e => e.text);
    return { ordered, mapping, labels };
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
// Each endpoint calls buildShuffled internally and returns `mapping` alongside
// its results — the frontend never needs a separate /api/shuffle call.

app.post('/api/analyze-gemba', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });

        const { ordered, mapping } = buildShuffled(translations, source_text, source_lang, target_lang);
        if (ordered.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic  = new Anthropic({ apiKey: anthropicKey });
        const candidateLines = ordered.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 1000,
            messages: [{ role: 'user', content:
`You are a professional translation evaluator. Score each candidate translation on five dimensions. Return ONLY a JSON array — no explanation, no markdown.

Source language: ${source_lang || 'unknown'}
Target language: ${target_lang}

Source:
${source_text}

Candidates:
${candidateLines}

---
Dimensions (score 1–5 each):

1. Accuracy — meaning faithfully preserved?
5: Perfect. 4: Minor imprecision. 3: Core meaning preserved, gaps present. 2: Major omission/distortion. 1: Meaning lost or reversed.

2. Fluency — reads naturally in target language?
5: Native-quality. 4: Minor oddities. 3: Readable but awkward. 2: Difficult to read. 1: Incomprehensible.

3. Terminology — domain-specific terms correct and consistent?
5: All correct. 4: One minor alternative. 3: Some generic substitutions. 2: Multiple key terms wrong. 1: Completely wrong.

4. Style — appropriate register, tone, formality?
5: Perfect match. 4: Minor slip. 3: Noticeable mismatch. 2: Clear mismatch. 1: Completely wrong register.

5. Consistency — terms, style, conventions uniform?
5: Fully consistent. 4: One minor inconsistency. 3: Several. 2: Frequent. 1: None.

Return ONLY a JSON array with exactly ${ordered.length} objects (1-based index):
[{"index": 1, "accuracy": 5, "fluency": 4, "terminology": 5, "style": 4, "consistency": 5}, ...]`
            }]
        });

        const jsonMatch = message.content[0].text.trim().match(/\[[\s\S]*\]/);
        if (!jsonMatch) throw new Error('Invalid GEMBA response');
        const dims = ["accuracy", "fluency", "terminology", "style", "consistency"];
        const scores = JSON.parse(jsonMatch[0])
            .sort((a, b) => a.index - b.index)
            .map(s => {
                const vals = dims.map(d => parseFloat(s[d]) || 0);
                const overall = parseFloat((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1));
                return { ...s, overall };
            });
        res.json({ scores, mapping });
    } catch (error) {
        console.error('GEMBA error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/analyze-pair', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, text_a, text_b, pair_key } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!text_a || !text_b) return res.status(400).json({ error: 'Both translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        // Deterministic position swap per pair eliminates position bias
        const rng  = seededRandom(`${pair_key || 'pair'}::${source_text}`);
        const swap = rng() < 0.5;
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

        res.json({ winner });
    } catch (error) {
        console.error('Pair error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/api/analyze-rank', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];
        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });

        const { ordered, mapping } = buildShuffled(translations, source_text, source_lang, target_lang);
        if (ordered.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic  = new Anthropic({ apiKey: anthropicKey });
        const candidateLines = ordered.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 300,
            messages: [{ role: 'user', content:
`You are a professional translation quality judge. Assign each translation a rank from 1 (perfect) to 10 (unintelligible).

Rank 1: Perfect — a human couldn't do better.
Rank 2: Good — sounds human, conveys meaning well.
Ranks 3–4: Minor errors but full meaning preserved.
Ranks 5–6: Understandable but clearly machine-translated; several minor errors.
Rank 7: Mostly sensible but one severe error alters meaning significantly.
Ranks 8–9: Majority inaccurate, critical omissions, or multiple severe errors. Rank 8 for minor hallucinations.
Rank 10: Incomprehensible, untranslated, or severe hallucination.

Multiple translations may share a rank. Some ranks may be empty.

Source language: ${source_lang || 'unknown'}
Target language: ${target_lang}

Source:
${source_text}

Candidates:
${candidateLines}

Return ONLY a JSON array: [{"index": <1..N>, "score": <1-10>}, ...]`
            }]
        });

        const jsonMatch = message.content[0].text.trim().match(/[\[{][\s\S]*[\]}]/);
        if (!jsonMatch) throw new Error('Invalid ranking response');
        const parsed = JSON.parse(jsonMatch[0]);
        const scores = Array.isArray(parsed)
            ? parsed.map(({ index, score }) => ({ index, score }))
            : Object.entries(parsed).map(([k, v]) => ({ index: parseInt(k), score: v }));
        res.json({ scores, mapping });
    } catch (error) {
        console.error('Rank error:', error);
        res.status(500).json({ error: error.message });
    }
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