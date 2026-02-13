package model

import (
	"math/rand"

	"microgpt/internal/autograd"
	"microgpt/internal/tokenizer"
)

// Generate produces a new text sample using the trained model
// tok: tokenizer for encoding/decoding
// maxLen: maximum sequence length
// temperature: controls randomness (0 < temperature <= 1, lower = more deterministic)
// Returns: generated text string
func (m *Model) Generate(tok *tokenizer.Tokenizer, maxLen int, temperature float64) string {
	cache := NewKVCache(m.config.NLayer)
	tokenID := tok.BOSToken()
	sample := make([]int, 0, maxLen)

	for posID := 0; posID < maxLen; posID++ {
		// Forward pass to get logits
		logits := m.Forward(tokenID, posID, cache)

		// Apply temperature scaling
		scaledLogits := make([]*autograd.Value, len(logits))
		for i, l := range logits {
			scaledLogits[i] = scalarDiv(l, temperature)
		}

		// Convert to probabilities
		probs := Softmax(scaledLogits)

		// Sample from the probability distribution
		tokenID = sampleFromProbs(probs)

		// Stop if we hit BOS token
		if tokenID == tok.BOSToken() {
			break
		}

		sample = append(sample, tokenID)
	}

	return tok.Decode(sample)
}

// sampleFromProbs samples a token ID from a probability distribution
func sampleFromProbs(probs []*autograd.Value) int {
	// Extract probability values
	weights := make([]float64, len(probs))
	for i, p := range probs {
		weights[i] = p.Data
	}

	// Sample using weighted random choice
	r := rand.Float64()
	cumsum := 0.0
	for i, w := range weights {
		cumsum += w
		if r < cumsum {
			return i
		}
	}

	// Fallback to last token (shouldn't happen with proper probabilities)
	return len(weights) - 1
}
