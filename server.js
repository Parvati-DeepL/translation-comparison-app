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

const DEEPL_API_KEY = process.env.DEEPL_API_KEY;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;
const AZURE_API_KEY = process.env.AZURE_API_KEY;

const batchJobs = new Map();
const batchSSEClients = new Map();

//language codes
function normalizeDeepLSourceLang(lang) {
    if (!lang) return undefined;
    return lang.split('-')[0];
}

function mapToAzureLangCode(lang) {
    if (!lang) return undefined;
    const azureMap = {
        'EN-GB': 'en', 'EN-US': 'en', 'EN': 'en',
        'PT-BR': 'pt-br', 'PT-PT': 'pt-pt', 'PT': 'pt',
        'ZH-HANS': 'zh-Hans', 'ZH-HANT': 'zh-Hant', 'ZH': 'zh-Hans',
        'ES-419': 'es', 'NB': 'nb', 'HE': 'he'
    };
    return azureMap[lang] || lang.toLowerCase();
}

function fisherYatesShuffle(arr) {
    const shuffled = [...arr];
    for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return shuffled;
}

// DeepL Translation
app.post('/api/translate/deepl', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const deeplKey = req.headers['x-deepl-api-key'];

        if (!deeplKey) {
            return res.status(400).json({ error: 'DeepL API key required in X-DeepL-API-Key header' });
        }

        const start = process.hrtime.bigint();

        const response = await fetch('https://api.deepl.com/v2/translate', {
            method: 'POST',
            headers: {
                'Authorization': `DeepL-Auth-Key ${deeplKey}`,
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                text: [text],
                target_lang,
                source_lang: normalizeDeepLSourceLang(source_lang)
            })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);

        if (response.ok) {
            res.json({
                translation: data.translations[0].text,
                detected_source: data.translations[0].detected_source_language,
                latency
            });
        } else {
            res.status(response.status).json({ error: data.message || 'DeepL translation failed' });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Google Translate
app.post('/api/translate/google', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const googleKey = req.headers['x-google-api-key'];

        if (!googleKey) {
            return res.status(400).json({ error: 'Google API key required in X-Google-API-Key header' });
        }

        const start = process.hrtime.bigint();

        const langMap = {
            'EN-GB': 'en', 'EN-US': 'en',
            'PT-BR': 'pt', 'PT-PT': 'pt',
            'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW',
            'ES-419': 'es', 'NB': 'no', 'HE': 'iw'
        };

        const googleTargetLang = langMap[target_lang] || target_lang.toLowerCase();
        const googleSourceLang = source_lang ? (langMap[source_lang] || source_lang.toLowerCase()) : undefined;

        const response = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${googleKey}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ q: text, target: googleTargetLang, source: googleSourceLang, format: 'text' })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);

        if (response.ok && data.data) {
            res.json({
                translation: data.data.translations[0].translatedText,
                detected_source: data.data.translations[0].detectedSourceLanguage || source_lang,
                latency
            });
        } else {
            res.json({ translation: `[Google Translation Demo] ${text}`, detected_source: source_lang || 'unknown', latency });
        }
    } catch (error) {
        res.json({ translation: `[Google Translation Demo] ${req.body.text}`, detected_source: req.body.source_lang || 'unknown', latency: 0 });
    }
});

// ChatGPT Translation
app.post('/api/translate/chatgpt', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const openaiKey = req.headers['x-openai-api-key'];

        if (!openaiKey) {
            return res.status(400).json({ error: 'OpenAI API key required in X-OpenAI-API-Key header' });
        }

        const start = process.hrtime.bigint();

        const langNameMap = {
            'AR': 'Arabic', 'BG': 'Bulgarian', 'CS': 'Czech', 'DA': 'Danish',
            'DE': 'German', 'EL': 'Greek', 'EN-GB': 'British English',
            'EN-US': 'American English', 'EN': 'English', 'ES': 'Spanish',
            'ES-419': 'Latin American Spanish', 'ET': 'Estonian', 'FI': 'Finnish',
            'FR': 'French', 'HE': 'Hebrew', 'HU': 'Hungarian', 'ID': 'Indonesian',
            'IT': 'Italian', 'JA': 'Japanese', 'KO': 'Korean', 'LT': 'Lithuanian',
            'LV': 'Latvian', 'NB': 'Norwegian Bokmål', 'NL': 'Dutch', 'PL': 'Polish',
            'PT-BR': 'Brazilian Portuguese', 'PT-PT': 'European Portuguese',
            'PT': 'Portuguese', 'RO': 'Romanian', 'RU': 'Russian', 'SK': 'Slovak',
            'SL': 'Slovenian', 'SV': 'Swedish', 'TH': 'Thai', 'TR': 'Turkish',
            'UK': 'Ukrainian', 'VI': 'Vietnamese', 'ZH': 'Chinese',
            'ZH-HANS': 'Simplified Chinese', 'ZH-HANT': 'Traditional Chinese'
        };

        const response = await fetch('https://api.openai.com/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${openaiKey}` },
            body: JSON.stringify({
                model: 'gpt-5',
                max_completion_tokens: 2000,
                messages: [{
                    role: 'user',
                    content: `Translate the following text to ${langNameMap[target_lang] || target_lang}. Provide ONLY the translation, no explanation or additional text:\n\n${text}`
                }]
            })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);

        if (!response.ok) {
            return res.status(response.status).json({ error: data.error?.message || 'ChatGPT translation failed' });
        }

        res.json({
            translation: data.choices[0].message.content.trim(),
            detected_source: source_lang || 'auto',
            latency
        });
    } catch (error) {
        console.error('ChatGPT endpoint error:', error.message);
        res.status(500).json({ error: error.message });
    }
});

// Azure Translator
app.post('/api/translate/azure', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const azureKey = req.headers['x-azure-api-key'];

        if (!azureKey) {
            return res.status(400).json({ error: 'Azure API key required in X-Azure-API-Key header' });
        }

        const start = process.hrtime.bigint();
        const azureTarget = mapToAzureLangCode(target_lang);
        const azureSource = source_lang ? mapToAzureLangCode(source_lang) : undefined;

        let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTarget}`;
        if (azureSource) url += `&from=${azureSource}`;

        const response = await fetch(url, {
            method: 'POST',
            headers: { 'Ocp-Apim-Subscription-Key': azureKey, 'Content-Type': 'application/json' },
            body: JSON.stringify([{ text }])
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);

        if (response.ok && Array.isArray(data) && data[0]?.translations?.[0]) {
            res.json({ translation: data[0].translations[0].text, detected_source: data[0].detectedLanguage?.language || source_lang || 'auto', latency });
        } else {
            const errorMsg = data.error?.message || (Array.isArray(data) ? 'Azure translation failed' : JSON.stringify(data));
            res.status(response.status).json({ error: errorMsg });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Export to CSV
app.post('/api/export-csv', async (req, res) => {
    try {
        const { data } = req.body;
        const headers = Object.keys(data[0] || {}).join(',');
        const rows = data.map(row =>
            Object.values(row).map(val => `"${String(val).replace(/"/g, '""')}"`).join(',')
        ).join('\n');

        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', 'attachment; filename=translation-comparison.csv');
        res.send(`${headers}\n${rows}`);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Shuffle — returns randomised texts, a label→engine mapping, and orderedLabels
// orderedLabels[i] tells you which label corresponds to ordered[i], so Claude's
// 1-based index can be correctly mapped back to the right engine.
app.post('/api/shuffle', (req, res) => {
    try {
        const { translations } = req.body;

        const engines = fisherYatesShuffle([
            { engine: 'DeepL',            text: translations.deepl   },
            { engine: 'Google Translate', text: translations.google  },
            { engine: 'ChatGPT',          text: translations.chatgpt },
            { engine: 'Azure Translator', text: translations.azure   },
        ].filter(e => e.text && e.text.trim().length > 0));

        const labels = ['A', 'B', 'C', 'D'].slice(0, engines.length);

        // mapping:       label  → engine name  (for display)
        // orderedLabels: index  → label         (to decode Claude's 1-based scores)
        const mapping       = Object.fromEntries(labels.map((l, i) => [l, engines[i].engine]));
        const orderedLabels = labels;                          // labels[i] matches ordered[i]
        const ordered       = engines.map(e => e.text);

        res.json({ ordered, mapping, orderedLabels });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// GEMBA Rating — rates each translation 1–5 on six dimensions
app.post('/api/analyze-gemba', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!translations || translations.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });
        const candidateLines = translations.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

        const prompt = `You are a professional translation evaluator. Score each candidate translation on the five dimensions below based solely on the text provided. Return ONLY a JSON array — no explanation, no markdown.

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
- Omissions
- Additions
- Mistranslations
- Number/date errors
- Negation errors

Scoring Criteria:
5: Complete, faithful rendering of source meaning. No omissions or additions.
4: Meaning preserved; minor imprecision that doesn't change intent (e.g., slight over-specification).
3: Core meaning preserved but with notable gaps — a secondary point is missed or slightly distorted.
2: Meaning partially conveyed; major omission or distortion of an important element.
1: Meaning lost, reversed, or dangerously incorrect (e.g., negation error in legal/medical context).

2. Fluency
Definition: Does the translation read naturally in the target language?

Key Issues to Identify:
- Awkward phrasing
- Unnatural word order
- Grammatical errors
- Calques (source language patterns forced into target language)

Scoring Criteria:
5: Reads perfectly naturally. Native speaker would not suspect it's a translation.
4: Reads well; one or two slightly unusual phrasings that don't impede reading.
3: Generally readable but with multiple awkward constructions or minor grammar issues.
2: Difficult to read. Frequent grammar errors, unnatural word order, or obvious "translationese."
1: Incomprehensible or riddled with errors. Cannot be understood without reference to source.

3. Terminology
Definition: Are domain-specific terms translated correctly and consistently?

Key Issues to Identify:
- Incorrect technical terms
- Inconsistent use of the same term
- Failure to follow industry conventions

Scoring Criteria:
5: All domain terms translated correctly using industry-standard equivalents.
4: Terms mostly correct; one minor term uses an acceptable alternative.
3: Some terms correct but others use generic translations instead of domain-specific ones.
2: Multiple key terms wrong — would confuse a domain expert reading the translation.
1: Terminology completely wrong. Terms invented or sourced from wrong domain.

4. Style
Definition: Does the translation match the appropriate register, tone, and formality?

Key Issues to Identify:
- Formal/informal mismatch
- Overly literal rendering
- Failure to adapt cultural references
- Inappropriate level of directness

Note: Marketing copy requires creative adaptation; legal text requires precision.

5. Consistency
Definition: Are terms, style, and conventions applied uniformly across segments?

Key Issues to Identify:
- Same source term translated differently across segments
- Shifting formality levels
- Inconsistent handling of brand names or technical concepts

Universal Scoring Scale (1–5):
5 Excellent — Indistinguishable from professional human translation. No errors detected.
4 Good — Minor issues that don't affect meaning or readability. Publishable with light review.
3 Adequate — Understandable but with noticeable issues. Usable for internal purposes; needs editing for external use.
2 Poor — Significant errors affecting meaning or readability. Requires substantial rewriting.
1 Unusable — Critical errors, nonsensical output, or dangerous mistranslation. Must be retranslated from scratch.
---

// Return ONLY a JSON array with exactly ${translations.length} objects, each with an "index" field (1-based):
// [{"index": 1, "accuracy": 5, "fluency": 4, "terminology": 5, "style": 4, "consistency": 5, "overall": 5}, ...]`;

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 1000,
            messages: [{ role: 'user', content: prompt }]
        });

        const text = message.content[0].text.trim();
        const jsonMatch = text.match(/\[[\s\S]*\]/);
        if (!jsonMatch) throw new Error('Invalid GEMBA response from Claude');

        const scores = JSON.parse(jsonMatch[0]).sort((a, b) => a.index - b.index);
        res.json({ scores });
    } catch (error) {
        console.error('GEMBA analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Pairwise Analysis — one pair at a time, independent swap per call to eliminate position bias
app.post('/api/analyze-pair', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, text_a, text_b } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!text_a || !text_b) return res.status(400).json({ error: 'Both translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        const swap = Math.random() < 0.5;
        const first = swap ? text_b : text_a;
        const second = swap ? text_a : text_b;

        const srcSpec = source_lang ? ` that is supposed to be in ${source_lang}` : '';
        const trgSpec = target_lang ? ` that are supposed to be in ${target_lang},` : '';

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 20,
            messages: [{
                role: 'user',
                content: [
                    `Given a source text${srcSpec} and two translations${trgSpec} determine which translation is superior.`,
                    `Source: ${source_text}`,
                    `translation_a: ${first}`,
                    `translation_b: ${second}`,
                    `Only output "translation_a", "translation_b", or "tie" in case of a tie. Do not provide explanations.`
                ].join('\n\n')
            }]
        });

        const response = message.content[0].text.trim().toLowerCase();
        const normalized = response.replace(/[`"']/g, '').replace(/\s+/g, ' ');

        let winner;
        if (/^tie$/.test(normalized)) {
            winner = 'tie';
        } else if (/^(translation[_\s-]*a|a)$/.test(normalized)) {
            winner = swap ? 'b' : 'a';
        } else if (/^(translation[_\s-]*b|b)$/.test(normalized)) {
            winner = swap ? 'a' : 'b';
        } else {
            winner = 'tie';
        }

        res.json({ winner });
    } catch (error) {
        console.error('Pair analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Ranking — scores all translations 1–10 using a comprehensive quality rubric
app.post('/api/analyze-rank', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!translations || translations.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });
        const candidateLines = translations.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

        const prompt = `You are a professional translation quality judge.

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

Source language: ${source_lang || 'the source language'}
Target language: ${target_lang}
Assign each candidate translation a quality score from 1 (best) to 10 (worst).
Return ONLY JSON. Prefer a compact array of objects [{"index": <int 1..N>, "score": <int 1-10>}, ...] where index refers to the numbered candidate below.
Alternatively, a JSON object mapping indices to scores is allowed, e.g. {"1": 3, "2": 5}. No extra commentary.

Source:
${source_text}

Candidates:
${candidateLines}`;

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 300,
            messages: [{ role: 'user', content: prompt }]
        });

        const text = message.content[0].text.trim();
        const jsonMatch = text.match(/[\[{][\s\S]*[\]}]/);
        if (!jsonMatch) throw new Error('Invalid ranking response from Claude');

        const parsed = JSON.parse(jsonMatch[0]);
        const scores = Array.isArray(parsed)
            ? parsed.map(item => ({ index: item.index, score: item.score }))
            : Object.entries(parsed).map(([k, v]) => ({ index: parseInt(k), score: v }));

        res.json({ scores });
    } catch (error) {
        console.error('Rank analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Sample text generation
app.get('/api/sample-text/types', (req, res) => {
    try {
        res.json({ types: getAvailableTypes() });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.get('/api/sample-text/:type', async (req, res) => {
    try {
        const { type } = req.params;
        const { batch, count, large, tagHandling } = req.query;

        if (large === 'true') {
            const text = await generateLargeText(type, tagHandling);
            res.json({ text, type, mode: 'large', tagHandling: tagHandling || 'none', estimatedSegments: Math.floor(text.split(/[.!?]+\s+/).length) });
            return;
        }

        if (batch === 'true') {
            const paragraphCount = parseInt(count) || 3;
            res.json({ text: generateBatchText(type, paragraphCount), type, paragraphs: paragraphCount });
            return;
        }

        res.json({ text: getSampleText(type, false), type });
    } catch (error) {
        console.error('Sample text generation error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Batch translation
async function callProviderAPI(provider, text, sourceLang, targetLang, options = {}) {
    if (provider === 'deepl') {
        const requestBody = { text: [text], target_lang: targetLang, source_lang: normalizeDeepLSourceLang(sourceLang) };
        if (options.tagHandling) {
            requestBody.tag_handling = options.tagHandling;
            requestBody.tag_handling_version = 'v2';
        }
        const response = await fetch('https://api.deepl.com/v2/translate', {
            method: 'POST',
            headers: { 'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`, 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });
        const data = await response.json();
        if (response.ok && data.translations?.[0]) return { translation: data.translations[0].text, metadata: {} };
        throw new Error(data.message || 'DeepL translation failed');
    }

    if (provider === 'google') {
        const langMap = { 'EN-GB': 'en', 'EN-US': 'en', 'PT-BR': 'pt', 'PT-PT': 'pt', 'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW', 'ES-419': 'es', 'NB': 'no', 'HE': 'iw' };
        const googleTargetLang = langMap[targetLang] || targetLang.toLowerCase();
        const googleSourceLang = sourceLang ? (langMap[sourceLang] || sourceLang.toLowerCase()) : undefined;
        const response = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ q: text, target: googleTargetLang, source: googleSourceLang })
        });
        const data = await response.json();
        if (response.ok && data.data?.translations?.[0]) return { translation: data.data.translations[0].translatedText, metadata: {} };
        throw new Error('Google translation failed');
    }

    if (provider === 'chatgpt') {
        const langNameMap = {
            'AR': 'Arabic', 'BG': 'Bulgarian', 'CS': 'Czech', 'DA': 'Danish', 'DE': 'German', 'EL': 'Greek',
            'EN-GB': 'British English', 'EN-US': 'American English', 'EN': 'English', 'ES': 'Spanish',
            'ES-419': 'Latin American Spanish', 'ET': 'Estonian', 'FI': 'Finnish', 'FR': 'French',
            'HE': 'Hebrew', 'HU': 'Hungarian', 'ID': 'Indonesian', 'IT': 'Italian', 'JA': 'Japanese',
            'KO': 'Korean', 'LT': 'Lithuanian', 'LV': 'Latvian', 'NB': 'Norwegian Bokmål', 'NL': 'Dutch',
            'PL': 'Polish', 'PT-BR': 'Brazilian Portuguese', 'PT-PT': 'European Portuguese', 'PT': 'Portuguese',
            'RO': 'Romanian', 'RU': 'Russian', 'SK': 'Slovak', 'SL': 'Slovenian', 'SV': 'Swedish',
            'TH': 'Thai', 'TR': 'Turkish', 'UK': 'Ukrainian', 'VI': 'Vietnamese', 'ZH': 'Chinese',
            'ZH-HANS': 'Simplified Chinese', 'ZH-HANT': 'Traditional Chinese'
        };
        const response = await fetch('https://api.openai.com/v1/chat/completions', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${OPENAI_API_KEY}` },
            body: JSON.stringify({
                model: 'gpt-5', max_completion_tokens: 2000,
                messages: [{ role: 'user', content: `Translate the following text to ${langNameMap[targetLang] || targetLang}. Provide ONLY the translation, no explanation or additional text:\n\n${text}` }]
            })
        });
        const data = await response.json();
        if (response.ok && data.choices?.[0]) return { translation: data.choices[0].message.content.trim(), metadata: {} };
        throw new Error(data.error?.message || 'ChatGPT translation failed');
    }

    if (provider === 'azure') {
        const azureTarget = mapToAzureLangCode(targetLang);
        const azureSource = sourceLang ? mapToAzureLangCode(sourceLang) : undefined;
        let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTarget}`;
        if (azureSource) url += `&from=${azureSource}`;
        const response = await fetch(url, {
            method: 'POST',
            headers: { 'Ocp-Apim-Subscription-Key': AZURE_API_KEY, 'Content-Type': 'application/json' },
            body: JSON.stringify([{ text }])
        });
        const data = await response.json();
        if (response.ok && Array.isArray(data) && data[0]?.translations?.[0]) return { translation: data[0].translations[0].text, metadata: {} };
        throw new Error(data.error?.message || 'Azure translation failed');
    }

    throw new Error(`Unknown provider: ${provider}`);
}

function broadcastToJobClients(jobId, eventType, data) {
    const clients = batchSSEClients.get(jobId);
    if (!clients || clients.length === 0) return;
    const message = `event: ${eventType}\ndata: ${JSON.stringify(data)}\n\n`;
    clients.forEach(client => {
        try { client.write(message); } catch (error) { console.error('Error broadcasting to client:', error); }
    });
}

async function processBatchJob(jobId) {
    const job = batchJobs.get(jobId);
    if (!job) return;

    const { segments, config } = job;
    const { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates } = config;

    try {
        for (const provider of providers) {
            for (const targetLang of targetLanguages) {
                console.log(`Processing ${provider} → ${targetLang} for job ${jobId}`);

                const translateFn = async (segment) => callProviderAPI(provider, segment, sourceLanguage, targetLang, { tagHandling });
                const { results, totalTimeSeconds } = await processBatchTranslation(segments, translateFn, concurrency || 5);

                const latencyMetrics = computeLatencyMetrics(results, totalTimeSeconds);
                const reliabilityMetrics = computeReliabilityMetrics(results);
                const formattingMetrics = computeFormattingMetrics(results);
                const gateCheck = checkGates(latencyMetrics, reliabilityMetrics, gates || {});

                job.results.push({ provider, targetLanguage: targetLang, segments: results, latencyMetrics, reliabilityMetrics, formattingMetrics, passedGates: gateCheck.passed, gateFailures: gateCheck.failures });
                job.completed += segments.length;
                broadcastToJobClients(jobId, 'progress', { completed: job.completed, total: segments.length * providers.length * targetLanguages.length });
            }
        }

        job.status = 'completed';
        broadcastToJobClients(jobId, 'complete', { jobId, summary: { results: job.results } });
        console.log(`Job ${jobId} completed successfully`);
    } catch (error) {
        console.error(`Job ${jobId} failed:`, error);
        job.status = 'failed';
        job.error = error.message;
        broadcastToJobClients(jobId, 'error', { message: error.message });
    }
}

app.post('/api/batch/start', async (req, res) => {
    try {
        const { text, sourceLanguage, targetLanguages, providers, segmentationMethod, concurrency, tagHandling, gates } = req.body;

        if (!text || !sourceLanguage || !targetLanguages || !providers) {
            return res.status(400).json({ error: 'Missing required fields: text, sourceLanguage, targetLanguages, providers' });
        }
        if (!Array.isArray(targetLanguages) || targetLanguages.length === 0) {
            return res.status(400).json({ error: 'targetLanguages must be a non-empty array' });
        }
        if (!Array.isArray(providers) || providers.length === 0) {
            return res.status(400).json({ error: 'providers must be a non-empty array' });
        }

        const segments = segmentText(text, segmentationMethod || 'sentence');
        if (segments.length === 0) return res.status(400).json({ error: 'No segments found after text segmentation' });

        const jobId = uuidv4();
        batchJobs.set(jobId, {
            jobId, status: 'running', segments, totalSegments: segments.length, completed: 0, results: [],
            config: { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates },
            createdAt: new Date()
        });

        console.log(`Created batch job ${jobId} with ${segments.length} segments`);
        processBatchJob(jobId).catch(error => console.error(`Background job ${jobId} error:`, error));

        res.json({ jobId, totalSegments: segments.length, segments: segments.slice(0, 5) });
    } catch (error) {
        console.error('Error starting batch job:', error);
        res.status(500).json({ error: error.message });
    }
});

app.get('/api/batch/stream/:jobId', (req, res) => {
    const jobId = req.params.jobId;
    if (!batchJobs.has(jobId)) return res.status(404).json({ error: 'Job not found' });

    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    if (!batchSSEClients.has(jobId)) batchSSEClients.set(jobId, []);
    batchSSEClients.get(jobId).push(res);
    console.log(`Client connected to job ${jobId} SSE stream`);

    const job = batchJobs.get(jobId);
    res.write(`event: status\ndata: ${JSON.stringify({ status: job.status })}\n\n`);

    req.on('close', () => {
        const clients = batchSSEClients.get(jobId);
        if (clients) {
            const index = clients.indexOf(res);
            if (index !== -1) clients.splice(index, 1);
        }
        console.log(`Client disconnected from job ${jobId} SSE stream`);
    });
});

app.get('/api/batch/export/:jobId', (req, res) => {
    try {
        const jobId = req.params.jobId;
        const job = batchJobs.get(jobId);

        if (!job) return res.status(404).json({ error: 'Job not found' });
        if (job.status !== 'completed') return res.status(400).json({ error: 'Job not completed yet' });

        const csvRows = [
            ['Provider', 'Language', 'P50_ms', 'P95_ms', 'P99_ms', 'Mean_ms', 'Success_Rate_%', 'Chars_Per_Sec', 'Req_Per_Sec', 'Placeholder_Integrity_%', 'HTML_Tag_Preservation_%', 'HTML_Nesting_Valid_%', 'Whitespace_Preservation_%', 'JSON_Validity_Preserved_%', 'Gates_Passed']
        ];

        job.results.forEach(result => {
            const fmt = result.formattingMetrics || {};
            csvRows.push([
                result.provider, result.targetLanguage,
                result.latencyMetrics.p50Ms.toFixed(2), result.latencyMetrics.p95Ms.toFixed(2),
                result.latencyMetrics.p99Ms.toFixed(2), result.latencyMetrics.meanMs.toFixed(2),
                result.reliabilityMetrics.successRate.toFixed(2),
                result.latencyMetrics.charsPerSecond.toFixed(2), result.latencyMetrics.requestsPerSecond.toFixed(2),
                (fmt.placeholderIntegrityRate || 100).toFixed(2), (fmt.htmlTagPreservationRate || 100).toFixed(2),
                (fmt.htmlNestingValidRate || 100).toFixed(2), (fmt.whitespacePreservationScore || 100).toFixed(2),
                (fmt.jsonValidityPreservedRate || 100).toFixed(2), result.passedGates ? 'Yes' : 'No'
            ]);
        });

        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', `attachment; filename=batch-results-${jobId}.csv`);
        res.send(csvRows.map(row => row.join(',')).join('\n'));
    } catch (error) {
        console.error('Error exporting CSV:', error);
        res.status(500).json({ error: error.message });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 Translation Quality Dashboard running on http://localhost:${PORT}`);
});