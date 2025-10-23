const ort = require('onnxruntime-node');
const fs = require('fs');

// Input text to process
const inputText = "This is a text example.";

// Load vocab.txt and create token-to-index mapping
function loadVocab(vocabPath) {
  const vocab = fs.readFileSync(vocabPath, 'utf-8').split('\n').filter(Boolean);
  const tokenToIndex = {};
  vocab.forEach((token, idx) => {
    tokenToIndex[token] = idx;
  });
  return tokenToIndex;
}

// Basic tokenizer splitting words and punctuation
function basicTokenizer(text) {
  return text.match(/\w+|[^\s\w]/g) || [];
}

// Convert tokens to vocab indices, fallback to [UNK] if missing
function tokensToIndices(tokens, tokenToIndex) {
  const unkIndex = tokenToIndex['[UNK]'] ?? -1;
  return tokens.map(t => tokenToIndex[t] ?? unkIndex);
}

// Softmax function to convert logits to probabilities
function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const expScores = logits.map(logit => Math.exp(logit - maxLogit));
  const sumExpScores = expScores.reduce((a, b) => a + b, 0);
  return expScores.map(score => score / sumExpScores);
}

async function runBert() {
  try {
    // Load ONNX model
    const session = await ort.InferenceSession.create('segmentation_1.onnx');

    // Load vocab for tokenization
    const vocabPath = 'vocab.txt';
    const tokenToIndex = loadVocab(vocabPath);

    // Tokenize input text and convert to indices
    const tokens = basicTokenizer(inputText);
    const tokenIndices = tokensToIndices(tokens, tokenToIndex);

    const maxLen = 128;
    const padId = BigInt(0); // Usually [PAD] token id

    // Convert token indices to BigInt64Array, padded with padId to maxLen
    const tokenIds = tokenIndices.map(x => BigInt(x));
    const inputData = new BigInt64Array(maxLen).fill(padId);

    for (let i = 0; i < tokenIds.length && i < maxLen; i++) {
      inputData[i] = tokenIds[i];
    }

    // Create input tensor of shape [1, maxLen] with int64 type
    const inputTensor = new ort.Tensor('int64', inputData, [1, maxLen]);

    // Feed input tensor as "input" (adjust if your model's input name differs)
    const feeds = { input: inputTensor };

    // Run inference
    const results = await session.run(feeds);

    // Extract output logits (assuming output is named "output")
    const output = results.output.data;

    // Calculate probabilities using softmax
    const probabilities = softmax(output);
    console.log('Probabilities:', probabilities);

  } catch (e) {
    console.error('Error running BERT ONNX model:', e);
  }
}

// Run the function
runBert();

