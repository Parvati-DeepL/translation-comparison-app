/**
 * Sample Text Generator for Translation Testing
 *
 * Provides coherent, domain-specific sample texts for testing translations.
 * Much better than Lorem Ipsum for AI translation quality assessment.
 */

const { faker } = require('@faker-js/faker');
const fetch = require('node-fetch');

// Pre-written high-quality sample texts for each domain
const SAMPLE_TEXTS = {
  business: [
    "Our quarterly revenue exceeded expectations by 15%, driven by strong performance in the European market. The board of directors approved a strategic expansion plan focusing on sustainable growth initiatives. We anticipate reaching profitability in the Asia-Pacific region by Q3 2026.",
    "The merger agreement includes provisions for employee retention, intellectual property transfer, and regulatory compliance. Both companies will maintain their brand identities during the 18-month integration period. Shareholders will vote on the proposal at the annual meeting in June.",
    "Customer satisfaction scores improved significantly following the implementation of our new support platform. Average response time decreased from 24 hours to 4 hours, and first-contact resolution rates increased to 78%. The customer success team expanded by 30% to accommodate growing demand."
  ],

  legal: [
    "The parties hereby agree to enter into this binding contract subject to the terms and conditions set forth below. Each party represents and warrants that it has full authority to execute this agreement. Any disputes arising under this contract shall be resolved through binding arbitration in accordance with the rules of the American Arbitration Association.",
    "The defendant failed to fulfill their contractual obligations as outlined in Section 4.2 of the purchase agreement. The plaintiff sustained damages totaling $250,000 as a direct result of this breach. We respectfully request that the court grant summary judgment in favor of the plaintiff.",
    "This privacy policy explains how we collect, use, and protect your personal information. You have the right to access, correct, or delete your data at any time. We do not sell your information to third parties without explicit consent. Our data retention policies comply with GDPR and CCPA regulations."
  ],

  medical: [
    "The patient presented with symptoms of acute respiratory infection including fever, persistent cough, and shortness of breath. Laboratory results indicated elevated white blood cell count and chest X-ray revealed mild infiltration in the lower right lobe. Treatment protocol includes antibiotics, rest, and follow-up examination in one week.",
    "Clinical trials demonstrated that the new medication significantly reduced blood pressure in 82% of participants with minimal side effects. The recommended dosage is 10mg once daily, taken with food. Patients should consult their physician before combining this medication with other treatments.",
    "Post-operative care instructions: Keep the surgical site clean and dry. Change dressings twice daily using sterile technique. Monitor for signs of infection including redness, swelling, or discharge. Take prescribed pain medication as needed and avoid strenuous activity for two weeks."
  ],

  technical: [
    "The microservice architecture enables independent deployment and scaling of individual components. Each service communicates through RESTful APIs with JWT-based authentication. The system utilizes Redis for caching, PostgreSQL for persistent storage, and Kubernetes for orchestration. Average API response time is under 100ms at 10,000 requests per second.",
    "To optimize database performance, we implemented connection pooling, query result caching, and index optimization on frequently accessed columns. The migration to SSD storage reduced query latency by 60%. We also introduced read replicas to distribute the load across multiple database instances.",
    "The machine learning model achieved 94% accuracy on the validation dataset using a convolutional neural network architecture. Training was performed on a GPU cluster over 72 hours with a batch size of 128. Key hyperparameters include a learning rate of 0.001 and dropout rate of 0.3 to prevent overfitting."
  ],

  news: [
    "The city council voted unanimously to approve the new public transportation initiative. The $500 million project will add 20 miles of light rail lines and 50 electric buses over the next three years. Officials estimate the expansion will reduce traffic congestion by 25% and cut carbon emissions by 40,000 tons annually.",
    "Scientists at the research institute announced a breakthrough in renewable energy storage technology. The new battery design uses abundant materials and can store three times more energy than current lithium-ion batteries. Commercial production is expected to begin in 2027, potentially revolutionizing the electric vehicle industry.",
    "The international summit concluded with leaders from 40 nations signing a comprehensive climate agreement. The accord commits participating countries to reducing greenhouse gas emissions by 50% by 2035. Developing nations will receive $100 billion in annual funding to support their transition to clean energy."
  ],

  ecommerce: [
    "This premium wireless headphone features active noise cancellation, 30-hour battery life, and superior sound quality with deep bass and crystal-clear highs. The ergonomic design ensures comfort during extended listening sessions. Includes a durable carrying case and fast-charging USB-C cable. Available in black, silver, and navy blue.",
    "Free shipping on orders over $50. 30-day money-back guarantee if you're not completely satisfied. Easy returns with prepaid shipping labels. Customer service available 24/7 via chat, email, or phone. All products come with a one-year manufacturer's warranty.",
    "Limited time offer: Save 40% on all winter collection items. Use promo code WINTER40 at checkout. Sale ends Sunday at midnight. Shop now and enjoy free express shipping on purchases over $75. New arrivals added daily - don't miss out on these incredible deals!"
  ],

  academic: [
    "This longitudinal study examined the correlation between early childhood education and long-term academic achievement. Data was collected from 5,000 participants over a 15-year period using standardized assessments and qualitative interviews. Results indicate that children who attended high-quality preschool programs demonstrated significantly higher reading proficiency and graduation rates.",
    "The research methodology employed a mixed-methods approach combining quantitative surveys with qualitative focus groups. Statistical analysis utilized multiple regression models to control for confounding variables including socioeconomic status, parental education, and geographic location. The findings contribute to existing literature on educational policy and developmental psychology.",
    "References: Johnson, M. & Smith, T. (2024). The impact of digital learning environments on student engagement. Journal of Educational Technology, 45(3), 287-304. Wilson, R. et al. (2023). Comparative analysis of traditional versus online pedagogy. Educational Research Review, 18(2), 156-178."
  ],

  travel: [
    "Discover the hidden gems of coastal Italy on this 10-day guided tour. Visit charming fishing villages, sample authentic regional cuisine, and explore ancient Roman ruins. Accommodations include boutique hotels with stunning ocean views. Tour includes daily breakfast, three dinners, and all entrance fees. Departure dates available from April through October.",
    "Our all-inclusive resort offers unlimited dining at six restaurants, premium beverages, water sports, and nightly entertainment. Spacious suites feature private balconies overlooking the turquoise Caribbean Sea. Complimentary Wi-Fi throughout the property. Special packages available for weddings, honeymoons, and family reunions.",
    "Important travel advisory: Passport must be valid for at least six months beyond your return date. Visa requirements vary by nationality - please check with your embassy. Recommended vaccinations include hepatitis A and typhoid. Travel insurance is strongly advised to cover unexpected cancellations or medical emergencies."
  ],

  finance: [
    "Our diversified investment portfolio delivered strong returns with a 12% annual growth rate despite market volatility. Asset allocation includes 60% equities, 30% fixed income, and 10% alternative investments. The portfolio is rebalanced quarterly to maintain target allocations and minimize risk exposure.",
    "The Federal Reserve raised interest rates by 25 basis points in response to persistent inflation. This marks the sixth rate increase this year, bringing the federal funds rate to 5.5%. Analysts predict this will cool consumer spending and gradually bring inflation down to the target rate of 2%.",
    "Understanding compound interest is crucial for long-term wealth building. An investment of $10,000 earning 7% annually will grow to $76,122 over 30 years. Starting early and contributing consistently can significantly impact retirement savings. Consider maximizing contributions to tax-advantaged accounts like 401(k) and IRA."
  ]
};

/**
 * Get a random sample text for a specific domain
 * @param {string} type - The text domain type
 * @param {boolean} useFaker - Whether to enhance with faker (optional)
 * @returns {string} Sample text
 */
function getSampleText(type = 'business', useFaker = false) {
  const validTypes = Object.keys(SAMPLE_TEXTS);

  if (!validTypes.includes(type)) {
    type = 'business'; // fallback to business
  }

  const samples = SAMPLE_TEXTS[type];
  const randomSample = samples[Math.floor(Math.random() * samples.length)];

  // Optionally enhance with faker for certain domains
  if (useFaker && ['ecommerce', 'technical', 'business'].includes(type)) {
    return enhanceWithFaker(randomSample, type);
  }

  return randomSample;
}

/**
 * Enhance sample text with faker-generated additions
 * @param {string} baseText - Base sample text
 * @param {string} type - Text domain type
 * @returns {string} Enhanced text
 */
function enhanceWithFaker(baseText, type) {
  let enhancement = '';

  switch (type) {
    case 'ecommerce':
      enhancement = ` Additional features: ${faker.commerce.productDescription()}. Price: ${faker.commerce.price({ min: 20, max: 500 })} USD.`;
      break;
    case 'technical':
      enhancement = ` System status: ${faker.hacker.phrase()}. Response time: ${faker.number.int({ min: 50, max: 500 })}ms.`;
      break;
    case 'business':
      enhancement = ` Company motto: "${faker.company.catchPhrase()}". Headquarters located in ${faker.location.city()}.`;
      break;
    default:
      enhancement = '';
  }

  return baseText + enhancement;
}

/**
 * Get all available text types
 * @returns {Array<Object>} Array of {value, label} objects
 */
function getAvailableTypes() {
  return [
    { value: 'business', label: 'Business & Corporate' },
    { value: 'legal', label: 'Legal & Contracts' },
    { value: 'medical', label: 'Medical & Healthcare' },
    { value: 'technical', label: 'Technical & Engineering' },
    { value: 'news', label: 'News & Journalism' },
    { value: 'ecommerce', label: 'E-commerce & Product' },
    { value: 'academic', label: 'Academic & Research' },
    { value: 'travel', label: 'Travel & Tourism' },
    { value: 'finance', label: 'Finance & Investment' }
  ];
}

/**
 * Generate multiple paragraphs for batch testing
 * @param {string} type - Text domain type
 * @param {number} count - Number of paragraphs (default: 3)
 * @returns {string} Multiple paragraphs joined together
 */
function generateBatchText(type = 'business', count = 3) {
  const paragraphs = [];
  const samples = SAMPLE_TEXTS[type] || SAMPLE_TEXTS.business;

  for (let i = 0; i < count; i++) {
    const randomIndex = Math.floor(Math.random() * samples.length);
    paragraphs.push(samples[randomIndex]);
  }

  return paragraphs.join('\n\n');
}

/**
 * Generate large coherent text using LLM for batch testing
 * This creates 50+ sentences for meaningful statistical analysis
 * @param {string} type - Text domain type
 * @param {string} tagHandling - 'html' or 'xml' to generate tagged content (optional)
 * @returns {Promise<string>} Generated text with 50+ sentences
 */
async function generateLargeText(type = 'business', tagHandling = null) {
  const domainDescriptions = {
    business: 'corporate communications, quarterly reports, strategic planning documents, and executive memos',
    legal: 'contracts, terms of service, privacy policies, and legal correspondence',
    medical: 'patient care instructions, medical research, clinical procedures, and healthcare documentation',
    technical: 'software documentation, API guides, system architecture descriptions, and technical specifications',
    news: 'news articles, press releases, investigative journalism, and current events coverage',
    ecommerce: 'product descriptions, customer service policies, promotional content, and shopping guides',
    academic: 'research papers, literature reviews, academic arguments, and scholarly writing',
    travel: 'destination guides, travel advisories, itinerary descriptions, and tourism information',
    finance: 'investment analysis, financial planning advice, market reports, and economic commentary'
  };

  const typeLabel = getAvailableTypes().find(t => t.value === type)?.label || 'Business';
  const description = domainDescriptions[type] || domainDescriptions.business;

  let formatInstructions = '';

  if (tagHandling === 'html') {
    formatInstructions = `
CRITICAL FORMATTING REQUIREMENTS:
- Use proper HTML tags throughout: <p>, <strong>, <em>, <a>, <span>, <div>, <h2>, <h3>, <ul>, <li>, <code>, <pre>
- Include inline formatting: <strong>bold text</strong>, <em>emphasized text</em>
- Add placeholders: {company_name}, {user_name}, {amount}, %s, %(variable)s, \${value}
- Use semantic tags for structure
- Include at least 15-20 HTML tags total distributed throughout the text
- Example opening: "<p>The <strong>{company_name}</strong> quarterly report shows <em>significant growth</em> of %s in revenue.</p>"
- Each paragraph should start with <p> and end with </p>
- Include lists with <ul><li>items</li></ul> where appropriate`;
  } else if (tagHandling === 'xml') {
    formatInstructions = `
CRITICAL FORMATTING REQUIREMENTS:
- Use XML-style tags throughout: <segment>, <text>, <item>, <value>, <note>
- Include placeholders: <x id="1"/>, <x id="2"/>, {variable}, \${value}
- Use proper XML structure with opening and closing tags
- Include at least 15-20 XML tags total
- Example: "<segment>The <x id="1"/> shows growth of <x id="2"/> in Q3.</segment>"
- Each section should be wrapped in appropriate XML elements`;
  }

  const prompt = `Generate a comprehensive ${typeLabel.toLowerCase()} document with multiple coherent paragraphs. The text should be:
- Professional and well-written
- At least 50-60 sentences total (about 1000-1200 words)
- Organized into 8-10 paragraphs
- Suitable for translation testing
- Focused on: ${description}
- Each paragraph should be 5-8 sentences
- Use proper transitions between paragraphs
- Maintain consistent tone and style throughout
${formatInstructions}

Write the complete document now:`;

  const response = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${process.env.OPENAI_API_KEY}`
    },
    body: JSON.stringify({
      model: 'gpt-4o-mini',
      messages: [{
        role: 'user',
        content: prompt
      }],
      max_completion_tokens: 2000,
      temperature: 0.7
    })
  });

  const data = await response.json();

  if (response.ok && data.choices && data.choices[0]) {
    return data.choices[0].message.content.trim();
  }

  // Fallback: return repeated samples if API fails
  console.warn('LLM generation failed, falling back to repeated samples');
  return generateBatchText(type, 10);
}

module.exports = {
  getSampleText,
  getAvailableTypes,
  generateBatchText,
  generateLargeText
};
