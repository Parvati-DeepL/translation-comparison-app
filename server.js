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

// Claude Analysis endpoint — blind pairwise comparison
app.post('/api/analyze', async (req, res) => {
    try {
        const { source_text, target_lang, translations, latencies } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) {
            return res.status(400).json({ error: 'Anthropic API key required in X-Anthropic-API-Key header for Claude analysis' });
        }

        // Shuffle translations so Claude has no positional bias
        const engines = [
            { engine: 'DeepL', text: translations.deepl, latency: latencies?.deepl },
            { engine: 'Google Translate', text: translations.google, latency: latencies?.google },
            { engine: 'ChatGPT', text: translations.chatgpt, latency: latencies?.chatgpt },
            { engine: 'Azure Translator', text: translations.azure, latency: latencies?.azure },
        ];
        for (let i = engines.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [engines[i], engines[j]] = [engines[j], engines[i]];
        }

        const labels = ['A', 'B', 'C', 'D'];
        const mapping = {}; // A -> 'DeepL', etc.
        engines.forEach((e, i) => { mapping[labels[i]] = e.engine; });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 4000,
            messages: [{
                role: 'user',
                content: `You are a neutral translation quality evaluator. You do not know which translation engine produced each translation — evaluate based solely on the text content provided. Do not apply any prior bias or preference toward any engine based on reputation or training data. Follow the given criteria and output format exactly. Never use N/A or leave any field blank.

Analyze these four translations using pairwise comparison. You are evaluating blind — the engine identities are hidden.

Source: "${source_text}" → ${target_lang}

Translation A: "${engines[0].text}" (${engines[0].latency}ms)
Translation B: "${engines[1].text}" (${engines[1].latency}ms)
Translation C: "${engines[2].text}" (${engines[2].latency}ms)
Translation D: "${engines[3].text}" (${engines[3].latency}ms)

RULES:
1. Quote specific words/phrases from the actual translations when comparing
2. Compare translations by citing exact text differences
3. Be critical and objective — if translations are similar, explain subtle differences in word choice, tone, or naturalness

## Pairwise Comparisons
For each pair below, pick the winner and explain why, quoting specific text.

**A vs B:** Winner: [A or B] — [Why, citing specific quoted differences]
**A vs C:** Winner: [A or C] — [Why, citing specific quoted differences]
**A vs D:** Winner: [A or D] — [Why, citing specific quoted differences]
**B vs C:** Winner: [B or C] — [Why, citing specific quoted differences]
**B vs D:** Winner: [B or D] — [Why, citing specific quoted differences]
**C vs D:** Winner: [C or D] — [Why, citing specific quoted differences]

## Summary
**Best Overall:** Translation [letter] — [Reasoning based on pairwise results]
**Recommendation:** [Specific use case recommendations]`
            }]
        });

        res.json({ analysis: message.content[0].text, mapping });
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
                    max_completion_tokens: 2000,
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

// Claude GEMBA endpoint — rates each translation 1–5 on five dimensions
app.post('/api/analyze-gemba', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!translations || translations.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        const candidateLines = translations.map((t, i) => `${i + 1}.\n${t}`).join('\n\n');

        const prompt = `You are a professional translation quality evaluator using the GEMBA 5-star framework. Rate each translation on five dimensions, each scored 1–5.

**Dimensions:**

Meaning — Extent to which the translation accurately conveys the intended meaning.
  5: Perfectly conveys meaning with no gaps or distortions.
  4: Core meaning preserved with minor gaps.
  3: Core meaning preserved but with notable gaps.
  2: Meaning partially conveyed; major omission or distortion.
  1: Meaning lost, reversed, or dangerously incorrect.

Fluency — Naturalness and readability in the target language.
  5: Reads perfectly naturally; indistinguishable from native writing.
  4: Reads well with minor unusual phrasings.
  3: Generally readable but has multiple awkward constructions.
  2: Difficult to read; frequent grammar errors or unnatural phrasing.
  1: Incomprehensible or riddled with errors.

Terminology — Accuracy and consistency of domain-specific terms.
  5: All domain-specific terms translated correctly.
  4: Mostly correct with one minor term using an acceptable alternative.
  3: Some terms correct, but others are generic.
  2: Multiple key terms wrong; would confuse a domain expert.
  1: Terminology completely wrong.

Style — Appropriateness of tone, register, and style relative to the source.
  5: Perfect match to source register and tone.
  4: Mostly appropriate with minor variations.
  3: Noticeable style mismatch but still understandable.
  2: Significant register/tone issues.
  1: Completely inappropriate style.

Consistency — Uniformity of terminology, style, and conventions throughout.
  5: Perfectly consistent throughout.
  4: Minor inconsistencies that don't affect understanding.
  3: Noticeable inconsistencies.
  2: Frequent inconsistencies.
  1: Chaotic, no consistency.

Source language: ${source_lang || 'unknown'}
Target language: ${target_lang}

Source:
${source_text}

Candidates:
${candidateLines}

Return ONLY a JSON array, one object per candidate:
[{"index": 1, "meaning": 5, "fluency": 4, "terminology": 5, "style": 4, "consistency": 5}, ...]`;

        const message = await userAnthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 400,
            messages: [{ role: 'user', content: prompt }]
        });

        const text = message.content[0].text.trim();
        const jsonMatch = text.match(/\[[\s\S]*\]/);
        if (!jsonMatch) throw new Error('Invalid GEMBA response from Claude');

        res.json({ scores: JSON.parse(jsonMatch[0]) });
    } catch (error) {
        console.error('GEMBA analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Claude Pairwise Analysis endpoint — one pair at a time, independent swap per call
app.post('/api/analyze-pair', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, text_a, text_b } = req.body;
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!text_a || !text_b) return res.status(400).json({ error: 'Both translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        // Independent 50/50 swap — eliminates position bias per pair (mirrors BasicTranslateTeamEvaluator)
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

        // Correct for swap — map positional result back to a/b identity
        let winner;
        if (response.includes('translation_a'))      winner = swap ? 'b' : 'a';
        else if (response.includes('translation_b')) winner = swap ? 'a' : 'b';
        else                                         winner = 'tie';

        res.json({ winner });
    } catch (error) {
        console.error('Pair analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

// Claude Ranking endpoint — scores all translations 1–10 using the full ranking prompt
app.post('/api/analyze-rank', async (req, res) => {
    try {
        const { source_text, target_lang, source_lang, translations } = req.body;
        // translations: array of strings in already-shuffled order
        const anthropicKey = req.headers['x-anthropic-api-key'];

        if (!anthropicKey) return res.status(400).json({ error: 'Anthropic API key required' });
        if (!translations || translations.length < 2) return res.status(400).json({ error: 'At least 2 translations required' });

        const userAnthropic = new Anthropic({ apiKey: anthropicKey });

        const srcNat = source_lang || 'the source language';
        const trgNat = target_lang;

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

Source language: ${srcNat}
Target language: ${trgNat}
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
        let scores;
        if (Array.isArray(parsed)) {
            scores = parsed.map(item => ({ index: item.index, score: item.score }));
        } else {
            scores = Object.entries(parsed).map(([k, v]) => ({ index: parseInt(k), score: v }));
        }

        res.json({ scores });
    } catch (error) {
        console.error('Rank analysis error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 Translation Quality Dashboard running on http://localhost:${PORT}`);
});
