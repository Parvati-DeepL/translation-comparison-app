# Translation Quality Dashboard

A comprehensive web application for comparing and evaluating translations from DeepL, Google Translate, and ChatGPT with AI-powered quality analysis.

## Features

### 🏠 Home Dashboard
Landing page with navigation to all testing modes and evaluation criteria.

### ⚡ Quick Translation Test
- **Real-time translation comparison** from DeepL, Google Translate, and ChatGPT
- **Side-by-side output display** with latency metrics
- **Sample text generation** across 9 domains (business, legal, medical, technical, news, e-commerce, academic, travel, finance)
- **Detailed results analysis** with comprehensive quality evaluation

### 🎭 Blind Quality Evaluation
- **Unbiased assessment tool** with randomized, anonymous translations
- **5-dimensional quality scoring**: Accuracy, Fluency, Terminology, Style, Consistency
- **Eliminates brand bias** by hiding provider identities
- **Statistical comparison** across all providers

### 📊 Batch Translation and Evaluation
- **Large-scale testing** with automatic text segmentation (sentence/line/paragraph)
- **Concurrent processing** with configurable rate limiting (max 20 concurrent requests)
- **Real-time progress tracking** via Server-Sent Events (SSE)
- **Statistical analysis**:
  - P50/P95/P99 latency percentiles
  - Mean, min, max latencies
  - Success rates
  - Throughput (chars/sec, requests/sec)
- **Quality gates** with automated pass/fail evaluation
- **CSV export** for external analysis
- **Sample text generation** for batch testing (50+ sentences)

### 🤖 AI-Powered Analysis
- **Claude-based quality evaluation** with 6-dimensional scoring:
  - Accuracy
  - Fluency
  - Terminology
  - Style
  - Consistency
  - Understandability
- **Prompt caching** for optimized performance
- **Real-time progress indicators** with animated progress bars
- **On-demand analysis** (optional, user-triggered)

### 📚 Evaluation Criteria
- **GEMBA-Stars framework** documentation
- **Professional assessment methodology** guide
- **5-point scoring system** explanation

## Tech Stack

### Backend
- **Node.js** with Express
- **DeepL API** for professional translations
- **Google Cloud Translation API** for Google Translate
- **OpenAI API** (GPT-4o) for ChatGPT translations
- **Anthropic Claude API** (Sonnet 4.5) for quality analysis

### Frontend
- **Vanilla JavaScript** (no framework dependencies)
- **Server-Sent Events (SSE)** for real-time updates
- **DeepL theme** with consistent UI/UX across all pages

### Infrastructure
- **Docker** containerization
- **Kubernetes** deployment
- **GitLab CI/CD** pipeline for automated builds and deployments

## Installation

### Prerequisites
- Node.js 16+ and npm
- API keys for DeepL, Google Translate, OpenAI, and Anthropic Claude

### Local Setup

1. Clone the repository:
```bash
git clone https://git.deepl.dev/btkt/comparison-app.git
cd comparison-app
```

2. Install dependencies:
```bash
npm install
```

3. Create a `.env` file with your API keys:
```bash
DEEPL_API_KEY=your_deepl_key
GOOGLE_TRANSLATE_API_KEY=your_google_key
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
PORT=8080
```

4. Start the server:
```bash
node server.js
```

5. Open your browser to `http://localhost:8080`

## Deployment

### Docker Build
```bash
docker build -t translation-comparison-app .
docker run -p 8080:8080 --env-file .env translation-comparison-app
```

### Kubernetes Deployment
```bash
# Deploy to Kubernetes
kubectl apply -f k8s/deployment.yaml

# Check deployment status
kubectl get pods -n translation-app

# View logs
kubectl logs -f deployment/translation-comparison-app -n translation-app
```

The CI/CD pipeline automatically builds and pushes images on commits to the main branch.

## API Endpoints

### Translation
- `POST /api/translate/deepl` - DeepL translation
- `POST /api/translate/google` - Google Translate
- `POST /api/translate/chatgpt` - ChatGPT translation
- `POST /api/translate/combined` - All three providers (concurrent)

### Analysis
- `POST /api/analyze` - Claude-powered quality analysis

### Sample Text
- `GET /api/sample-text/types` - List available text domains
- `GET /api/sample-text/:type` - Get sample text (small or large)

### Batch Processing
- `POST /api/batch/start` - Start batch translation job
- `GET /api/batch/stream/:jobId` - SSE stream for real-time progress
- `GET /api/batch/export/:jobId` - Export results as CSV

## Architecture

### Batch Processing Flow
1. **Text Segmentation**: Input text is split into sentences/lines/paragraphs
2. **Concurrent Translation**: Segments are translated with configurable concurrency (using p-limit)
3. **Real-time Updates**: Progress broadcasted via SSE to frontend
4. **Statistical Analysis**: Compute latency percentiles, success rates, throughput
5. **Quality Gates**: Evaluate against configurable thresholds (P95 latency, success rate)
6. **Export**: Results available as CSV for external analysis

### Key Utilities
- `utils/segmentation.js` - Text segmentation (sentence/line/paragraph)
- `utils/statistics.js` - Statistical analysis (percentiles, success rates, gates)
- `utils/batch-processor.js` - Concurrent batch processing with rate limiting
- `utils/sample-text-generator.js` - Sample text generation (9 domains)

## Performance Optimizations

### Claude Analysis
- **Prompt caching**: System messages cached for repeated use
- **Reduced token limits**: 1800 max tokens (down from 3000)
- **Concise format**: Streamlined analysis output
- **Result**: ~10-13 second analysis time (down from 2+ minutes)

### Batch Processing
- **Concurrent requests**: Configurable (1-20 concurrent)
- **Rate limiting**: p-limit semaphore pattern
- **Streaming updates**: Real-time SSE progress
- **In-memory job storage**: Map-based job tracking

### Translation APIs
- **DeepL source language normalization**: Handles EN-US → EN, PT-BR → PT, etc.
- **Parallel execution**: All providers called concurrently
- **Timeout handling**: 10-second timeout for ChatGPT

## Language Support

### Source Languages
38 languages supported including: Arabic, Bulgarian, Chinese (Simplified/Traditional), Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hebrew, Hungarian, Indonesian, Italian, Japanese, Korean, Latvian, Lithuanian, Norwegian, Polish, Portuguese (Brazilian/European), Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Thai, Turkish, Ukrainian, Vietnamese

### Target Languages
All source languages plus English (US/GB) and Spanish (Latin American) variants

## Contributing

This is an internal DeepL project. For questions or contributions, contact the project maintainer.

## License

Internal use only - DeepL SE

## Project Status

Active development. Latest features:
- ✅ Batch translation and evaluation
- ✅ Statistical analysis (P50/P95/P99 latency)
- ✅ Quality gates for automated testing
- ✅ Sample text generation (9 domains)
- ✅ Claude analysis optimization with prompt caching
- ✅ Consistent UI/UX with navigation across all pages
- ✅ CSV export for batch results
