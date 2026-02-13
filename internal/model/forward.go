package model

import (
	"fmt"
	"math"

	"microgpt/internal/autograd"
)

// KVCache stores keys and values for each layer during autoregressive generation
type KVCache struct {
	keys   [][][]*autograd.Value // [n_layer][seq_len][n_embd]
	values [][][]*autograd.Value // [n_layer][seq_len][n_embd]
}

// NewKVCache creates a new KV cache for the given number of layers
func NewKVCache(nLayer int) *KVCache {
	return &KVCache{
		keys:   make([][][]*autograd.Value, nLayer),
		values: make([][][]*autograd.Value, nLayer),
	}
}

// Forward performs a forward pass through the GPT model
// tokenID: the input token ID
// posID: the position in the sequence
// cache: key-value cache for attention (modified in place)
// Returns: logits over the vocabulary for the next token
func (m *Model) Forward(tokenID, posID int, cache *KVCache) []*autograd.Value {
	// Get token and position embeddings
	tokEmb := m.stateDict["wte"][tokenID]
	posEmb := m.stateDict["wpe"][posID]

	// Combine token and position embeddings
	x := addVectors(tokEmb, posEmb)
	x = rmsnorm(x)

	// Process through each transformer layer
	for li := 0; li < m.config.NLayer; li++ {
		x = m.transformerLayer(li, x, cache)
	}

	// Project to vocabulary logits
	logits := linear(x, m.stateDict["lm_head"])
	return logits
}

// transformerLayer processes input through a single transformer layer
func (m *Model) transformerLayer(layerIdx int, x []*autograd.Value, cache *KVCache) []*autograd.Value {
	prefix := fmt.Sprintf("layer%d.", layerIdx)

	// 1) Multi-head attention block with residual connection
	xResidual := x
	x = rmsnorm(x)

	// Compute queries, keys, values
	q := linear(x, m.stateDict[prefix+"attn_wq"])
	k := linear(x, m.stateDict[prefix+"attn_wk"])
	v := linear(x, m.stateDict[prefix+"attn_wv"])

	// Add to cache
	cache.keys[layerIdx] = append(cache.keys[layerIdx], k)
	cache.values[layerIdx] = append(cache.values[layerIdx], v)

	// Multi-head attention
	xAttn := m.multiHeadAttention(q, cache.keys[layerIdx], cache.values[layerIdx])

	// Output projection and residual
	x = linear(xAttn, m.stateDict[prefix+"attn_wo"])
	x = addVectors(x, xResidual)

	// 2) MLP block with residual connection
	xResidual = x
	x = rmsnorm(x)

	// Two-layer MLP with ReLU activation
	x = linear(x, m.stateDict[prefix+"mlp_fc1"])
	for i := range x {
		x[i] = x[i].ReLU()
	}
	x = linear(x, m.stateDict[prefix+"mlp_fc2"])

	// Residual connection
	x = addVectors(x, xResidual)

	return x
}

// multiHeadAttention performs multi-head scaled dot-product attention
func (m *Model) multiHeadAttention(q []*autograd.Value, keys, values [][]*autograd.Value) []*autograd.Value {
	xAttn := make([]*autograd.Value, 0, m.config.NEmbedding)

	// Process each attention head
	for h := 0; h < m.config.NHead; h++ {
		headStart := h * m.headDim
		headEnd := headStart + m.headDim

		// Extract this head's query, keys, and values
		qHead := q[headStart:headEnd]
		kHead := extractHeadDim(keys, headStart, headEnd)
		vHead := extractHeadDim(values, headStart, headEnd)

		// Compute attention scores: Q @ K^T / sqrt(head_dim)
		attnLogits := make([]*autograd.Value, len(kHead))
		scale := 1.0 / math.Sqrt(float64(m.headDim))
		for t := range kHead {
			// Dot product between query and key[t]
			score := autograd.NewValue(0, nil, nil)
			for j := 0; j < m.headDim; j++ {
				score = score.Add(qHead[j].Mul(kHead[t][j]))
			}
			attnLogits[t] = score.MulScalar(scale)
		}

		// Apply softmax to get attention weights
		attnWeights := Softmax(attnLogits)

		// Compute weighted sum of values
		headOut := make([]*autograd.Value, m.headDim)
		for j := 0; j < m.headDim; j++ {
			sum := autograd.NewValue(0, nil, nil)
			for t := range vHead {
				sum = sum.Add(attnWeights[t].Mul(vHead[t][j]))
			}
			headOut[j] = sum
		}

		// Concatenate head output to final attention output
		xAttn = append(xAttn, headOut...)
	}

	return xAttn
}

// extractHeadDim extracts a specific dimension range from each vector in a sequence
func extractHeadDim(vectors [][]*autograd.Value, start, end int) [][]*autograd.Value {
	result := make([][]*autograd.Value, len(vectors))
	for i, vec := range vectors {
		result[i] = vec[start:end]
	}
	return result
}
