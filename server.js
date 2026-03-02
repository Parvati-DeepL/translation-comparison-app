require('dotenv').config();
const express = require('express');
const cors = require('cors');
const fetch = require('node-fetch');
const Anthropic = require('@anthropic-ai/sdk');
const { getSampleText, generateLargeText } = require('./utils/sample-text-generator');

const app = express();
const PORT = process.env.PORT || 8080;

app.use(cors());
app.use(express.json());
app.get('/', (req, res) => res.redirect('/home.html'));
app.use(express.static('public'));

const DEEPL_API_KEY = process.env.DEEPL_API_KEY;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY;

const anthropic = new Anthropic({
    apiKey: ANTHROPIC_API_KEY
});

// Sample text endpoint
app.get('/api/sample-text/:type', async (req, res) => {
    try {
        const { type } = req.params;
        const { large, tagHandling } = req.query;

        let text;
        if (large === 'true') {
            text = await generateLargeText(type, tagHandling || null);
        } else {
            text = getSampleText(type);
        }

        res.json({ text, type });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// DeepL Translation
app.post('/api/translate/deepl', async (req, res) => {
    try {
        const { text, target_lang, source_lang } = req.body;
        const startTime = Date.now();

        const response = await fetch('https://api-us.deepl.com/v2/translate', {
            method: 'POST',
            headers: {
                'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`,
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                text: [text],
                target_lang: target_lang,
                source_lang: source_lang || undefined
            })
        });

        const data = await response.json();
        const latency = Date.now() - startTime;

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
        const startTime = Date.now();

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

        // Using Google Translate free tier endpoint
        const url = `https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY || 'demo'}`;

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
        const latency = Date.now() - startTime;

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
        const startTime = Date.now();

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
        const latency = Date.now() - startTime;

        if (response.ok && data.choices) {
            res.json({
                translation: data.choices[0].message.content.trim(),
                detected_source: source_lang || 'auto',
                model: data.model,
                tokens: data.usage?.total_tokens,
                latency: latency
            });
        } else {
            res.status(response.status).json({ error: data.error?.message || 'ChatGPT translation failed' });
        }
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Combined translation endpoint - hits all 3 services
app.post('/api/translate/all', async (req, res) => {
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

        // Track start time for each service
        const deeplStart = Date.now();
        const googleStart = Date.now();
        const chatgptStart = Date.now();

        // Call all three services in parallel
        const [deepl, google, chatgpt] = await Promise.allSettled([
            // DeepL
            fetch('https://api-us.deepl.com/v2/translate', {
                method: 'POST',
                headers: {
                    'Authorization': `DeepL-Auth-Key ${DEEPL_API_KEY}`,
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    text: [text],
                    target_lang: target_lang,
                    source_lang: source_lang || undefined
                })
            }).then(async r => {
                const data = await r.json();
                return { ...data, latency: Date.now() - deeplStart };
            }),

            // Google
            fetch(`https://translation.googleapis.com/language/translate/v2?key=${process.env.GOOGLE_API_KEY}`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    q: text,
                    target: googleTargetLang,
                    source: googleSourceLang
                })
            }).then(async r => {
                const data = await r.json();
                return { ...data, latency: Date.now() - googleStart };
            }),

            // ChatGPT
            fetch('https://api.openai.com/v1/chat/completions', {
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
            }).then(async r => {
                const data = await r.json();
                return { ...data, latency: Date.now() - chatgptStart };
            })
        ]);

        // Parse DeepL response
        let deeplResult = { error: 'Translation failed' };
        if (deepl.status === 'fulfilled') {
            const data = deepl.value;
            if (data.translations && data.translations[0]) {
                deeplResult = {
                    translation: data.translations[0].text,
                    detected_source: data.translations[0].detected_source_language,
                    latency: data.latency
                };
            }
        }

        // Parse Google response
        let googleResult = { error: 'Translation failed' };
        if (google.status === 'fulfilled') {
            const data = google.value;
            if (data.data && data.data.translations && data.data.translations[0]) {
                googleResult = {
                    translation: data.data.translations[0].translatedText,
                    detected_source: data.data.translations[0].detectedSourceLanguage || source_lang,
                    latency: data.latency
                };
            }
        }

        // Parse ChatGPT response
        let chatgptResult = { error: 'Translation failed' };
        if (chatgpt.status === 'fulfilled') {
            const data = chatgpt.value;
            if (data.choices && data.choices[0]) {
                chatgptResult = {
                    translation: data.choices[0].message.content.trim(),
                    detected_source: source_lang || 'auto',
                    latency: data.latency
                };
            }
        }

        res.json({
            deepl: deeplResult,
            google: googleResult,
            chatgpt: chatgptResult
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

// Claude Analysis endpoint
app.post('/api/analyze', async (req, res) => {
    try {
        const { source_text, target_lang, translations, latencies } = req.body;

        const prompt = `You are a professional translation quality evaluator. Analyze these three translations in detail.

Original text: "${source_text}" → ${target_lang}

**DeepL:** "${translations.deepl}" (${latencies?.deepl}ms)
**Google:** "${translations.google}" (${latencies?.google}ms)
**ChatGPT:** "${translations.chatgpt}" (${latencies?.chatgpt}ms)

For each translation engine, provide:
1. Detailed scores (1-5) with specific examples from the text
2. Be critical - don't give 5/5 unless truly perfect
3. Point out specific errors, awkward phrasing, or improvements

Then compare all three engines on each dimension.

Format:
## DeepL Translation
**Accuracy:** [score]/5 - [Detailed explanation with specific examples from the translation]
**Fluency:** [score]/5 - [Detailed explanation with specific examples]
**Terminology:** [score]/5 - [Detailed explanation with specific examples]
**Style:** [score]/5 - [Detailed explanation with specific examples]
**Consistency:** [score]/5 - [Detailed explanation with specific examples]
**Understandability:** [score]/5 - [Detailed explanation with specific examples]
**Overall Score:** [average]/5

## Google Translate
[same detailed format]

## ChatGPT Translation
[same detailed format]

## Comparative Analysis
**Accuracy Comparison:** Compare all three - which handled meaning best and why? Give specific examples.
**Fluency Comparison:** Compare naturalness and readability across all three.
**Terminology Comparison:** Compare word choice and technical accuracy.
**Style Comparison:** Compare tone, register, and stylistic appropriateness.
**Consistency Comparison:** Compare internal consistency and coherence.
**Understandability Comparison:** Compare how clear and accessible each translation is.

## Summary
**Best Overall:** [Engine] - [detailed reasoning]
**Fastest:** [Engine] (${latencies?.deepl}ms vs ${latencies?.google}ms vs ${latencies?.chatgpt}ms)
**Recommendation:** [Engine] - [specific use case recommendations for each engine]`;

        const message = await anthropic.messages.create({
            model: 'claude-sonnet-4-5-20250929',
            max_tokens: 3000,
            system: `You are a neutral translation quality evaluator. Your only job is to follow the exact evaluation instructions provided by the user. Do not apply any prior knowledge, preferences, or bias toward any translation engine (DeepL, Google Translate, ChatGPT, or any other). Do not favor any engine based on its reputation or your training data. Evaluate strictly and only based on the translated text content provided to you. Follow the user's scoring criteria and output format exactly — do not add, remove, or modify any part of the requested analysis structure.`,
            messages: [{
                role: 'user',
                content: prompt
            }]
        });

        res.json({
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

app.listen(PORT, () => {
    console.log(`🚀 Translation Quality Dashboard running on http://localhost:${PORT}`);
});
