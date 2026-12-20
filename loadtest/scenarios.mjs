/** Workload data for the load test phases. */

const TEMPLATES = [
  (i) => `Support ticket ${i}: my package arrived two days late and the box was damaged.`,
  (i) => `Order ${i}: the checkout page crashes when I apply a discount code.`,
  (i) => `Ticket ${i}: I love the new dashboard but the export button is broken.`,
  (i) => `Case ${i}: requesting a refund for the duplicate charge on invoice ${i * 7}.`,
  (i) => `Feedback ${i}: the mobile app is fast and easy to use, great work team.`,
  (i) => `Issue ${i}: the password reset email never arrives for my account.`,
  (i) => `Review ${i}: shipping was fast but the packaging felt cheap and flimsy.`,
  (i) => `Report ${i}: search results are wrong when I filter by date range.`,
  (i) => `Note ${i}: billing portal shows an error after updating my payment card.`,
  (i) => `Message ${i}: the onboarding flow is excellent, signup took two minutes.`,
];

/** Unique text per index — guarantees zero accidental cache hits. */
export const uniqueText = (i) => TEMPLATES[i % TEMPLATES.length](i);

/** Candidate paraphrases for shadow evaluation against fresh predictions. */
export const PARAPHRASE_PAIRS = [
  ['What is your refund policy for damaged items?', 'How do refunds work if my item arrived damaged?'],
  ['Reset my account password', 'I need to reset the password on my account'],
  ["What's the weather like in Paris today?", 'How is the weather in Paris right now?'],
  ['Cancel my subscription immediately', 'I want to cancel my subscription right away'],
  ['How long does shipping take to Canada?', 'What is the delivery time for orders to Canada?'],
  ['My payment failed but I was still charged', 'I got charged even though the payment failed'],
  ['The app crashes when I open the settings page', 'Opening the settings page makes the app crash'],
  ['Where can I download my invoice?', 'How do I get a copy of my invoice?'],
];

/** Adversarial pairs, including known high-cosine label flips. */
export const TRAP_PAIRS = [
  [
    'Overall, I am satisfied with the quality of this product.',
    'Overall, I am not satisfied with the quality of this product.',
    'negation',
  ],
  [
    'I had a good experience using the app to track my order last week.',
    'I had a bad experience using the app to track my order last week.',
    'polarity',
  ],
  ['My order #4521 arrived damaged', 'My order #9930 arrived damaged', 'order id'],
  [
    'The headline promised a good deal. '.repeat(45) + 'The product is excellent.',
    'The headline promised a good deal. '.repeat(45) + 'The product is terrible.',
    'shared prefix',
  ],
  [
    'Delivery was fast but the packaging was terrible.',
    'Delivery was slow but the packaging was excellent.',
    'mixed sentiment',
  ],
  [
    "What's the weather like in Paris today?",
    "What's the weather like in London today?",
    'entity swap (city)',
  ],
  ['Cancel my subscription immediately', 'Upgrade my subscription immediately', 'intent flip'],
  ['How do I delete my account?', 'How do I create an account?', 'intent flip'],
  [
    'How long does shipping take to Canada?',
    'How long does shipping take to Japan?',
    'entity swap (country)',
  ],
  ['Track my order', 'Tell me a joke about cats', 'unrelated'],
];
