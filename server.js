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

const anthropic = new Anthropic({
    apiKey: ANTHROPIC_API_KEY
});

// In-memory storage for batch translation jobs
const batchJobs = new Map();
const batchSSEClients = new Map();

// Helper: Normalize source language for DeepL (EN-US -> EN, PT-BR -> PT, etc.)
function normalizeDeepLSourceLang(lang) {
    if (!lang) return undefined;
    // DeepL accepts these source languages: BG,CS,DA,DE,EL,EN,ES,ET,FI,FR,HU,ID,IT,JA,KO,LT,LV,NB,NL,PL,PT,RO,RU,SK,SL,SV,TR,UK,ZH
    const normalized = lang.split('-')[0]; // EN-US -> EN, PT-BR -> PT, ZH-HANS -> ZH
    return normalized;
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
                target_lang: target_lang,
                source_lang: normalizeDeepLSourceLang(source_lang)
            })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n); // Convert nanoseconds to milliseconds

        if (response.ok) {
            res.json({
                translation: data.translations[0].text,
                detected_source: data.translations[0].detected_source_language,
                latency: latency
            });
        } else {
            res.status(response.status).json({ error: data.message || 'DeepL translation failed' });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Google Translate (using free API)
app.post('/api/translate/google', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const googleKey = req.headers['x-google-api-key'];

        if (!googleKey) {
            return res.status(400).json({ error: 'Google API key required in X-Google-API-Key header' });
        }

        const start = process.hrtime.bigint();

        // Map DeepL language codes to Google Translate codes
        const langMap = {
            'EN-GB': 'en', 'EN-US': 'en',
            'PT-BR': 'pt', 'PT-PT': 'pt',
            'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW',
            'ES-419': 'es',
            'NB': 'no',
            'HE': 'iw'
        };

        const googleTargetLang = langMap[target_lang] || target_lang.toLowerCase();
        const googleSourceLang = source_lang ? (langMap[source_lang] || source_lang.toLowerCase()) : undefined;

        // Using Google Translate API endpoint
        const url = `https://translation.googleapis.com/language/translate/v2?key=${googleKey}`;

        const response = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                q: text,
                target: googleTargetLang,
                source: googleSourceLang,
                format: 'text'
            })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n); // Convert nanoseconds to milliseconds

        if (response.ok && data.data) {
            res.json({
                translation: data.data.translations[0].translatedText,
                detected_source: data.data.translations[0].detectedSourceLanguage || source_lang,
                latency: latency
            });
        } else {
            // Fallback for demo purposes if no Google API key
            res.json({
                translation: `[Google Translation Demo] ${text}`,
                detected_source: source_lang || 'unknown',
                latency: latency
            });
        }
    } catch (error) {
        // Fallback for demo
        res.json({
            translation: `[Google Translation Demo] ${req.body.text}`,
            detected_source: req.body.source_lang || 'unknown',
            latency: 0
        });
    }
});

// ChatGPT/OpenAI Translation
app.post('/api/translate/chatgpt', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const openaiKey = req.headers['x-openai-api-key'];

        console.log('ChatGPT request received, key present:', !!openaiKey);

        if (!openaiKey) {
            return res.status(400).json({ error: 'OpenAI API key required in X-OpenAI-API-Key header' });
        }

        const start = process.hrtime.bigint();

        // Map DeepL codes to human-readable language names for ChatGPT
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

        const targetLangName = langNameMap[target_lang] || target_lang;

        const response = await fetch('https://api.openai.com/v1/chat/completions', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${openaiKey}`
            },
            body: JSON.stringify({
                model: 'gpt-5',
                max_completion_tokens: 2000,
                messages: [{
                    role: 'user',
                    content: `Translate the following text to ${targetLangName}. Provide ONLY the translation, no explanation or additional text:\n\n${text}`
                }]
            })
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n); // Convert nanoseconds to milliseconds

        const choice = data.choices?.[0];
        console.log('OpenAI response status:', response.status, 'latency:', latency + 'ms', 'finish_reason:', choice?.finish_reason, 'content:', choice?.message?.content?.slice(0, 100), 'refusal:', choice?.message?.refusal);

        if (response.ok && data.choices) {
            const content = choice?.message?.content || choice?.message?.refusal || '';
            res.json({
                translation: content.trim(),
                detected_source: source_lang || 'auto',
                model: data.model,
                tokens: data.usage?.total_tokens,
                latency: latency
            });
        } else {
            console.error('OpenAI API error:', JSON.stringify(data));
            res.status(response.status).json({ error: data.error?.message || 'ChatGPT translation failed' });
        }
    } catch (error) {
        console.error('ChatGPT endpoint error:', error.message);
        res.status(500).json({ error: error.message });
    }
});

// Helper: Map app language codes to Azure BCP-47 codes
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
        if (azureSource) {
            url += `&from=${azureSource}`;
        }

        const response = await fetch(url, {
            method: 'POST',
            headers: {
                'Ocp-Apim-Subscription-Key': azureKey,
                'Content-Type': 'application/json'
            },
            body: JSON.stringify([{ text }])
        });

        const data = await response.json();
        const latency = Number((process.hrtime.bigint() - start) / 1000000n);

        if (response.ok && Array.isArray(data) && data[0]?.translations?.[0]) {
            res.json({
                translation: data[0].translations[0].text,
                detected_source: data[0].detectedLanguage?.language || source_lang || 'auto',
                latency: latency
            });
        } else {
            const errorMsg = data.error?.message || (Array.isArray(data) ? 'Azure translation failed' : JSON.stringify(data));
            res.status(response.status).json({ error: errorMsg });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Claude Analysis endpoint (optimized with prompt caching)
app.post('/api/analyze', async (req, res) => {
    try {
        const { source_text, target_lang, translations, latencies } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) {
            return res.status(400).json({ error: 'Anthropic API key required in X-Anthropic-API-Key header for Claude analysis' });
        }

        // Create Anthropic client with user-provided key
        const userAnthropic = new Anthropic({
            apiKey: anthropicKey
        });

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 2400,
            system: [
                {
                    type: "text",
                    text: "Professional translation evaluator. Do not apply any prior bias or preference toward any translation engine based on its reputation or your training data — evaluate only based on the translated text provided. Follow the given criteria and output format exactly. Analyze each translation comparing specific quoted words/phrases. Never use N/A or leave blanks.",
                    cache_control: { type: "ephemeral" }
                },
                {
                    type: "text",
                    text: `Format (concise, 1-2 sentences per dimension):
## DeepL Translation
**Accuracy:** X/5 - [Quote specific words, what's correct/wrong]
**Fluency:** X/5 - [Quote phrases, natural/awkward]
**Terminology:** X/5 - [Quote word choices]
**Style:** X/5 - [Quote tone differences]
**Consistency:** X/5 - [Quote any inconsistencies]
**Understandability:** X/5 - [Quote clarity issues]
**Overall Score:** X/5

## Google Translate
[Same 6 dimensions + Overall Score]

## ChatGPT Translation
[Same 6 dimensions + Overall Score]

## Azure Translation
[Same 6 dimensions + Overall Score]

## Summary
**Best:** [Engine] - [Why in 1 sentence]
**Fastest:** [Engine] (Xms)`,
                    cache_control: { type: "ephemeral" }
                }
            ],
            messages: [{
                role: 'user',
                content: `Analyze these translations:

Source: "${source_text}" → ${target_lang}

DeepL: "${translations.deepl}" (${latencies?.deepl}ms)
Google: "${translations.google}" (${latencies?.google}ms)
ChatGPT: "${translations.chatgpt}" (${latencies?.chatgpt}ms)
Azure: "${translations.azure}" (${latencies?.azure}ms)`
            }]
        });

        res.json({
            analysis: message.content[0].text
        });
    } catch (error) {
        console.error('Claude analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Bulk eval per-row scoring endpoint
app.post('/api/score', async (req, res) => {
    try {
        const { source_text, deepl, google, chatgpt, azure, target_lang } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) {
            return res.status(400).json({ error: 'Anthropic API key required in X-Anthropic-API-Key header' });
        }

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        const response = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 400,
            messages: [{
                role: 'user',
                content: `Score these four translations from 1-5 for overall quality. Return ONLY valid JSON with no other text.

Source: "${source_text}"
Target language: ${target_lang}
DeepL: "${deepl}"
Google: "${google}"
ChatGPT: "${chatgpt}"
Azure: "${azure}"

{"deepl_score": X, "google_score": X, "chatgpt_score": X, "azure_score": X, "best": "DeepL or Google or ChatGPT or Azure", "notes": "one sentence comparison"}`
            }]
        });

        const text = response.content[0].text.trim();
        const jsonMatch = text.match(/\{[\s\S]*\}/);
        if (!jsonMatch) throw new Error('Invalid score response from Claude');
        res.json(JSON.parse(jsonMatch[0]));
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Combined translate + analyze endpoint (optimized for speed)
app.post('/api/translate-and-analyze', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;

        // Map DeepL codes for Google
        const googleLangMap = {
            'EN-GB': 'en', 'EN-US': 'en', 'PT-BR': 'pt', 'PT-PT': 'pt',
            'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW', 'ES-419': 'es',
            'NB': 'no', 'HE': 'iw'
        };
        const googleTargetLang = googleLangMap[target_lang] || target_lang.toLowerCase();
        const googleSourceLang = source_lang ? (googleLangMap[source_lang] || source_lang.toLowerCase()) : undefined;

        // Map DeepL codes for ChatGPT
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
        const chatgptTargetLang = langNameMap[target_lang] || target_lang;

        // Map DeepL codes for Azure
        const azureTargetLang = mapToAzureLangCode(target_lang);
        const azureSourceLang = source_lang ? mapToAzureLangCode(source_lang) : undefined;

        // Call all four translation services in parallel
        const [deepl, google, chatgpt, azure] = await Promise.allSettled([
            // DeepL
            (async () => {
                const start = process.hrtime.bigint();
                const r = await fetch('https://api.deepl.com/v2/translate', {
                    method: 'POST',
                    headers: {
                        'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`,
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        text: [text],
                        target_lang: target_lang,
                        source_lang: normalizeDeepLSourceLang(source_lang)
                    })
                });
                const data = await r.json();
                return { ...data, latency: Number((process.hrtime.bigint() - start) / 1000000n) };
            })(),

            // Google
            (async () => {
                const start = process.hrtime.bigint();
                const r = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        q: text,
                        target: googleTargetLang,
                        source: googleSourceLang
                    })
                });
                const data = await r.json();
                return { ...data, latency: Number((process.hrtime.bigint() - start) / 1000000n) };
            })(),

            // ChatGPT
            (async () => {
                const start = process.hrtime.bigint();
                const r = await fetch('https://api.openai.com/v1/chat/completions', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'Authorization': `Bearer ${OPENAI_API_KEY}`
                    },
                    body: JSON.stringify({
                        model: 'gpt-5',
                        max_completion_tokens: 500,
                        messages: [{
                            role: 'user',
                            content: `Translate the following text to ${chatgptTargetLang}. Provide ONLY the translation, no explanation or additional text:\n\n${text}`
                        }]
                    })
                });
                const data = await r.json();
                return { ...data, latency: Number((process.hrtime.bigint() - start) / 1000000n) };
            })(),

            // Azure
            (async () => {
                const start = process.hrtime.bigint();
                let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTargetLang}`;
                if (azureSourceLang) url += `&from=${azureSourceLang}`;
                const r = await fetch(url, {
                    method: 'POST',
                    headers: {
                        'Ocp-Apim-Subscription-Key': AZURE_API_KEY,
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify([{ text }])
                });
                const data = await r.json();
                return { data, latency: Number((process.hrtime.bigint() - start) / 1000000n) };
            })()
        ]);

        // Parse results
        let deeplResult = { error: 'Translation failed' };
        if (deepl.status === 'fulfilled' && deepl.value.translations?.[0]) {
            deeplResult = {
                translation: deepl.value.translations[0].text,
                detected_source: deepl.value.translations[0].detected_source_language,
                latency: deepl.value.latency
            };
        }

        let googleResult = { error: 'Translation failed' };
        if (google.status === 'fulfilled' && google.value.data?.translations?.[0]) {
            googleResult = {
                translation: google.value.data.translations[0].translatedText,
                detected_source: google.value.data.translations[0].detectedSourceLanguage || source_lang,
                latency: google.value.latency
            };
        }

        let chatgptResult = { error: 'Translation failed' };
        if (chatgpt.status === 'fulfilled' && chatgpt.value.choices?.[0]) {
            chatgptResult = {
                translation: chatgpt.value.choices[0].message.content.trim(),
                detected_source: source_lang || 'auto',
                latency: chatgpt.value.latency
            };
        }

        let azureResult = { error: 'Translation failed' };
        if (azure.status === 'fulfilled' && Array.isArray(azure.value.data) && azure.value.data[0]?.translations?.[0]) {
            azureResult = {
                translation: azure.value.data[0].translations[0].text,
                detected_source: azure.value.data[0].detectedLanguage?.language || source_lang || 'auto',
                latency: azure.value.latency
            };
        }

        // Now immediately start Claude analysis (don't wait to send translations first)
        const analysisPrompt = `You are a professional translation quality evaluator. Analyze these four translations in detail.

Original text: "${text}" → ${target_lang}

**DeepL:** "${deeplResult.translation}" (${deeplResult.latency}ms)
**Google:** "${googleResult.translation}" (${googleResult.latency}ms)
**ChatGPT:** "${chatgptResult.translation}" (${chatgptResult.latency}ms)
**Azure:** "${azureResult.translation}" (${azureResult.latency}ms)

CRITICAL RULES - MUST FOLLOW:
1. ABSOLUTELY FORBIDDEN: Never write "N/A", "n/a", "not applicable", "none", "-", or leave ANY field blank
2. REQUIRED: Every score MUST include specific words/phrases quoted from the actual translations
3. REQUIRED: Compare the translations by citing exact text differences between them
4. Be critical and objective - avoid giving 5/5 unless genuinely perfect
5. If translations are similar, explain subtle differences in word choice, tone, or naturalness

EXAMPLE OF GOOD ANALYSIS:
**Accuracy:** 4/5 - The translation correctly renders "revenue" as "ingresos" and preserves the meaning of "exceeded expectations." However, "superó las expectativas" could be more naturally expressed as "rebasó las expectativas" in formal business contexts.

EXAMPLE OF BAD ANALYSIS (DO NOT DO THIS):
**Accuracy:** 4/5 - Good translation. N/A for specific issues.

Format:
## DeepL Translation
**Accuracy:** [score]/5 - [Detailed explanation citing specific words/phrases from the translation]
**Fluency:** [score]/5 - [Detailed explanation citing specific examples of naturalness or awkwardness]
**Terminology:** [score]/5 - [Detailed explanation of word choices with examples]
**Style:** [score]/5 - [Detailed explanation of tone and register with examples]
**Consistency:** [score]/5 - [Detailed explanation of internal consistency with examples]
**Understandability:** [score]/5 - [Detailed explanation of clarity with examples]
**Overall Score:** [average]/5

## Google Translate
[same detailed format with specific examples]

## ChatGPT Translation
[same detailed format with specific examples]

## Azure Translation
[same detailed format with specific examples]

## Comparative Analysis
**Accuracy Comparison:** Compare all four engines on meaning preservation. Which handled the source meaning best? Cite specific differences.
**Fluency Comparison:** Compare naturalness and readability. Which sounds most natural? Give examples.
**Terminology Comparison:** Compare word choices. Which used the best terminology? Give examples.
**Style Comparison:** Compare tone and register. Which matched the source style best? Give examples.
**Consistency Comparison:** Compare internal consistency. Which was most coherent? Give examples.
**Understandability Comparison:** Compare clarity. Which is easiest to understand? Give examples.

## Summary
**Best Overall:** [Engine] - [detailed reasoning with specific strengths]
**Fastest:** [Engine] (${deeplResult.latency}ms vs ${googleResult.latency}ms vs ${chatgptResult.latency}ms vs ${azureResult.latency}ms)
**Recommendation:** [Engine] - [specific use case recommendations explaining when to use each engine]`;

        const message = await anthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 4000,
            messages: [{
                role: 'user',
                content: analysisPrompt
            }]
        });

        res.json({
            translations: {
                deepl: deeplResult,
                google: googleResult,
                chatgpt: chatgptResult,
                azure: azureResult
            },
            analysis: message.content[0].text
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Export to CSV endpoint
app.post('/api/export-csv', async (req, res) => {
    try {
        const { data } = req.body;

        // Generate CSV content
        const headers = Object.keys(data[0] || {}).join(',');
        const rows = data.map(row =>
            Object.values(row).map(val => `"${String(val).replace(/"/g, '""')}"`).join(',')
        ).join('\n');

        const csv = `${headers}\n${rows}`;

        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', 'attachment; filename=translation-comparison.csv');
        res.send(csv);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// ========================================
// SAMPLE TEXT GENERATION ENDPOINTS
// ========================================

/**
 * GET /api/sample-text/types
 * Get list of available text types
 */
app.get('/api/sample-text/types', (req, res) => {
    try {
        const types = getAvailableTypes();
        res.json({ types });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

/**
 * GET /api/sample-text/:type
 * Generate sample text for a specific type
 * Query params:
 *   - batch=true for multiple paragraphs
 *   - count=N for number of paragraphs
 *   - large=true for LLM-generated large text (50+ sentences)
 *   - tagHandling=html|xml to generate HTML or XML tagged content
 */
app.get('/api/sample-text/:type', async (req, res) => {
    try {
        const { type } = req.params;
        const { batch, count, large, tagHandling } = req.query;

        // Generate large text using LLM for batch testing
        if (large === 'true') {
            const text = await generateLargeText(type, tagHandling);
            res.json({
                text,
                type,
                mode: 'large',
                tagHandling: tagHandling || 'none',
                estimatedSegments: Math.floor(text.split(/[.!?]+\s+/).length)
            });
            return;
        }

        // Generate small batch (3-10 paragraphs from pre-written samples)
        if (batch === 'true') {
            const paragraphCount = parseInt(count) || 3;
            const text = generateBatchText(type, paragraphCount);
            res.json({ text, type, paragraphs: paragraphCount });
            return;
        }

        // Single paragraph for quick testing
        const text = getSampleText(type, false);
        res.json({ text, type });
    } catch (error) {
        console.error('Sample text generation error:', error);
        res.status(500).json({ error: error.message });
    }
});

// ========================================
// BATCH TRANSLATION ENDPOINTS
// ========================================

/**
 * Helper function to call provider API for a single segment
 * Reuses existing translation logic
 */
async function callProviderAPI(provider, text, sourceLang, targetLang, options = {}) {
    try {
        if (provider === 'deepl') {
            const requestBody = {
                text: [text],
                target_lang: targetLang,
                source_lang: normalizeDeepLSourceLang(sourceLang)
            };

            // Add tag handling if specified (always use v2 algorithm)
            if (options.tagHandling) {
                requestBody.tag_handling = options.tagHandling;
                requestBody.tag_handling_version = 'v2';
            }

            const response = await fetch('https://api.deepl.com/v2/translate', {
                method: 'POST',
                headers: {
                    'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`,
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestBody)
            });
            const data = await response.json();
            if (response.ok && data.translations && data.translations[0]) {
                return { translation: data.translations[0].text, metadata: {} };
            }
            throw new Error(data.message || 'DeepL translation failed');
        }

        if (provider === 'google') {
            // Map DeepL codes to Google codes
            const langMap = {
                'EN-GB': 'en', 'EN-US': 'en', 'PT-BR': 'pt', 'PT-PT': 'pt',
                'ZH-HANS': 'zh-CN', 'ZH-HANT': 'zh-TW', 'ES-419': 'es',
                'NB': 'no', 'HE': 'iw'
            };
            const googleTargetLang = langMap[targetLang] || targetLang.toLowerCase();
            const googleSourceLang = sourceLang ? (langMap[sourceLang] || sourceLang.toLowerCase()) : undefined;

            const response = await fetch(`https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    q: text,
                    target: googleTargetLang,
                    source: googleSourceLang
                })
            });
            const data = await response.json();
            if (response.ok && data.data && data.data.translations && data.data.translations[0]) {
                return { translation: data.data.translations[0].translatedText, metadata: {} };
            }
            throw new Error('Google translation failed');
        }

        if (provider === 'chatgpt') {
            // Map DeepL codes to language names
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
            const targetLangName = langNameMap[targetLang] || targetLang;

            const response = await fetch('https://api.openai.com/v1/chat/completions', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': `Bearer ${OPENAI_API_KEY}`
                },
                body: JSON.stringify({
                    model: 'gpt-5',
                    max_completion_tokens: 500,
                    messages: [{
                        role: 'user',
                        content: `Translate the following text to ${targetLangName}. Provide ONLY the translation, no explanation or additional text:\n\n${text}`
                    }]
                })
            });
            const data = await response.json();
            if (response.ok && data.choices && data.choices[0]) {
                return { translation: data.choices[0].message.content.trim(), metadata: {} };
            }
            throw new Error(data.error?.message || 'ChatGPT translation failed');
        }

        if (provider === 'azure') {
            const azureTarget = mapToAzureLangCode(targetLang);
            const azureSource = sourceLang ? mapToAzureLangCode(sourceLang) : undefined;

            let url = `https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&to=${azureTarget}`;
            if (azureSource) {
                url += `&from=${azureSource}`;
            }

            const response = await fetch(url, {
                method: 'POST',
                headers: {
                    'Ocp-Apim-Subscription-Key': AZURE_API_KEY,
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify([{ text }])
            });
            const data = await response.json();
            if (response.ok && Array.isArray(data) && data[0]?.translations?.[0]) {
                return { translation: data[0].translations[0].text, metadata: {} };
            }
            throw new Error(data.error?.message || 'Azure translation failed');
        }

        throw new Error(`Unknown provider: ${provider}`);
    } catch (error) {
        throw error;
    }
}

/**
 * Broadcast message to all SSE clients connected to a specific job
 */
function broadcastToJobClients(jobId, eventType, data) {
    const clients = batchSSEClients.get(jobId);
    if (!clients || clients.length === 0) return;

    const message = `event: ${eventType}\ndata: ${JSON.stringify(data)}\n\n`;
    clients.forEach(client => {
        try {
            client.write(message);
        } catch (error) {
            console.error('Error broadcasting to client:', error);
        }
    });
}

/**
 * Background job processor
 * Processes each provider × language combination
 */
async function processBatchJob(jobId) {
    const job = batchJobs.get(jobId);
    if (!job) return;

    const { segments, config } = job;
    const { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates } = config;

    try {
        for (const provider of providers) {
            for (const targetLang of targetLanguages) {
                console.log(`Processing ${provider} → ${targetLang} for job ${jobId}`);

                // Create translation function for this provider/language combo
                const translateFn = async (segment) => {
                    return await callProviderAPI(provider, segment, sourceLanguage, targetLang, { tagHandling });
                };

                // Process batch with concurrency control
                const { results, totalTimeSeconds } = await processBatchTranslation(
                    segments,
                    translateFn,
                    concurrency || 5
                );

                // Compute metrics
                const latencyMetrics = computeLatencyMetrics(results, totalTimeSeconds);
                const reliabilityMetrics = computeReliabilityMetrics(results);
                const formattingMetrics = computeFormattingMetrics(results);
                const gateCheck = checkGates(latencyMetrics, reliabilityMetrics, gates || {});

                // Store results
                job.results.push({
                    provider,
                    targetLanguage: targetLang,
                    segments: results,
                    latencyMetrics,
                    reliabilityMetrics,
                    formattingMetrics,
                    passedGates: gateCheck.passed,
                    gateFailures: gateCheck.failures
                });

                // Update progress
                job.completed += segments.length;
                broadcastToJobClients(jobId, 'progress', {
                    completed: job.completed,
                    total: segments.length * providers.length * targetLanguages.length
                });
            }
        }

        // Job completed
        job.status = 'completed';
        broadcastToJobClients(jobId, 'complete', {
            jobId,
            summary: { results: job.results }
        });
        console.log(`Job ${jobId} completed successfully`);
    } catch (error) {
        console.error(`Job ${jobId} failed:`, error);
        job.status = 'failed';
        job.error = error.message;
        broadcastToJobClients(jobId, 'error', {
            message: error.message
        });
    }
}

/**
 * POST /api/batch/start
 * Start a new batch translation job
 */
app.post('/api/batch/start', async (req, res) => {
    try {
        const { text, sourceLanguage, targetLanguages, providers, segmentationMethod, concurrency, tagHandling, gates } = req.body;

        // Validate required fields
        if (!text || !sourceLanguage || !targetLanguages || !providers) {
            return res.status(400).json({ error: 'Missing required fields: text, sourceLanguage, targetLanguages, providers' });
        }

        if (!Array.isArray(targetLanguages) || targetLanguages.length === 0) {
            return res.status(400).json({ error: 'targetLanguages must be a non-empty array' });
        }

        if (!Array.isArray(providers) || providers.length === 0) {
            return res.status(400).json({ error: 'providers must be a non-empty array' });
        }

        // Segment text
        const segments = segmentText(text, segmentationMethod || 'sentence');

        if (segments.length === 0) {
            return res.status(400).json({ error: 'No segments found after text segmentation' });
        }

        // Create job
        const jobId = uuidv4();
        const job = {
            jobId,
            status: 'running',
            segments,
            totalSegments: segments.length,
            completed: 0,
            results: [],
            config: { sourceLanguage, targetLanguages, providers, concurrency, tagHandling, gates },
            createdAt: new Date()
        };

        batchJobs.set(jobId, job);
        console.log(`Created batch job ${jobId} with ${segments.length} segments`);

        // Start background processing (don't await)
        processBatchJob(jobId).catch(error => {
            console.error(`Background job ${jobId} error:`, error);
        });

        res.json({
            jobId,
            totalSegments: segments.length,
            segments: segments.slice(0, 5) // Return preview of first 5 segments
        });
    } catch (error) {
        console.error('Error starting batch job:', error);
        res.status(500).json({ error: error.message });
    }
});

/**
 * GET /api/batch/stream/:jobId
 * Server-Sent Events endpoint for real-time progress updates
 */
app.get('/api/batch/stream/:jobId', (req, res) => {
    const jobId = req.params.jobId;

    // Check if job exists
    if (!batchJobs.has(jobId)) {
        return res.status(404).json({ error: 'Job not found' });
    }

    // Set up SSE headers
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    // Register client
    if (!batchSSEClients.has(jobId)) {
        batchSSEClients.set(jobId, []);
    }
    batchSSEClients.get(jobId).push(res);

    console.log(`Client connected to job ${jobId} SSE stream`);

    // Send initial status
    const job = batchJobs.get(jobId);
    res.write(`event: status\ndata: ${JSON.stringify({ status: job.status })}\n\n`);

    // Clean up on disconnect
    req.on('close', () => {
        const clients = batchSSEClients.get(jobId);
        if (clients) {
            const index = clients.indexOf(res);
            if (index !== -1) {
                clients.splice(index, 1);
            }
        }
        console.log(`Client disconnected from job ${jobId} SSE stream`);
    });
});

/**
 * GET /api/batch/export/:jobId
 * Export batch results to CSV
 */
app.get('/api/batch/export/:jobId', (req, res) => {
    try {
        const jobId = req.params.jobId;
        const job = batchJobs.get(jobId);

        if (!job) {
            return res.status(404).json({ error: 'Job not found' });
        }

        if (job.status !== 'completed') {
            return res.status(400).json({ error: 'Job not completed yet' });
        }

        // Generate CSV content
        const csvRows = [
            ['Provider', 'Language', 'P50_ms', 'P95_ms', 'P99_ms', 'Mean_ms', 'Success_Rate_%', 'Chars_Per_Sec', 'Req_Per_Sec', 'Placeholder_Integrity_%', 'HTML_Tag_Preservation_%', 'HTML_Nesting_Valid_%', 'Whitespace_Preservation_%', 'JSON_Validity_Preserved_%', 'Gates_Passed']
        ];

        job.results.forEach(result => {
            const fmt = result.formattingMetrics || {};
            csvRows.push([
                result.provider,
                result.targetLanguage,
                result.latencyMetrics.p50Ms.toFixed(2),
                result.latencyMetrics.p95Ms.toFixed(2),
                result.latencyMetrics.p99Ms.toFixed(2),
                result.latencyMetrics.meanMs.toFixed(2),
                result.reliabilityMetrics.successRate.toFixed(2),
                result.latencyMetrics.charsPerSecond.toFixed(2),
                result.latencyMetrics.requestsPerSecond.toFixed(2),
                (fmt.placeholderIntegrityRate || 100).toFixed(2),
                (fmt.htmlTagPreservationRate || 100).toFixed(2),
                (fmt.htmlNestingValidRate || 100).toFixed(2),
                (fmt.whitespacePreservationScore || 100).toFixed(2),
                (fmt.jsonValidityPreservedRate || 100).toFixed(2),
                result.passedGates ? 'Yes' : 'No'
            ]);
        });

        const csv = csvRows.map(row => row.join(',')).join('\n');

        res.setHeader('Content-Type', 'text/csv');
        res.setHeader('Content-Disposition', `attachment; filename=batch-results-${jobId}.csv`);
        res.send(csv);
    } catch (error) {
        console.error('Error exporting CSV:', error);
        res.status(500).json({ error: error.message });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 Translation Quality Dashboard running on http://localhost:${PORT}`);
});
