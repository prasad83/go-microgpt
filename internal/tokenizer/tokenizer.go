package tokenizer

import (
	"sort"
	"strings"
)

// Tokenizer converts strings to token IDs and back
type Tokenizer struct {
	chars     []rune       // sorted unique characters
	charToID  map[rune]int // mapping from character to token ID
	bosToken  int          // Beginning of Sequence token ID
	vocabSize int          // total vocabulary size including BOS
}

// New creates a new Tokenizer from a dataset of documents
func New(docs []string) *Tokenizer {
	// Extract unique characters from all documents
	charSet := make(map[rune]bool)
	for _, doc := range docs {
		for _, ch := range doc {
			charSet[ch] = true
		}
	}

	// Convert to sorted slice
	chars := make([]rune, 0, len(charSet))
	for ch := range charSet {
		chars = append(chars, ch)
	}
	sort.Slice(chars, func(i, j int) bool {
		return chars[i] < chars[j]
	})

	// Create character to ID mapping
	charToID := make(map[rune]int)
	for i, ch := range chars {
		charToID[ch] = i
	}

	// BOS token is after all characters
	bosToken := len(chars)
	vocabSize := len(chars) + 1 // +1 for BOS token

	return &Tokenizer{
		chars:     chars,
		charToID:  charToID,
		bosToken:  bosToken,
		vocabSize: vocabSize,
	}
}

// Encode converts a string to a sequence of token IDs, surrounded by BOS tokens
func (t *Tokenizer) Encode(text string) []int {
	tokens := []int{t.bosToken}
	for _, ch := range text {
		if id, ok := t.charToID[ch]; ok {
			tokens = append(tokens, id)
		}
	}
	tokens = append(tokens, t.bosToken)
	return tokens
}

// Decode converts a sequence of token IDs back to a string
func (t *Tokenizer) Decode(tokens []int) string {
	var builder strings.Builder
	for _, token := range tokens {
		if token >= 0 && token < len(t.chars) {
			builder.WriteRune(t.chars[token])
		}
		// Skip BOS tokens in decoding
	}
	return builder.String()
}

// VocabSize returns the total vocabulary size including special tokens
func (t *Tokenizer) VocabSize() int {
	return t.vocabSize
}

// BOSToken returns the Beginning of Sequence token ID
func (t *Tokenizer) BOSToken() int {
	return t.bosToken
}
