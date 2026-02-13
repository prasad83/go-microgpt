package model

import (
	"fmt"
	"math/rand"

	"microgpt/internal/autograd"
)

// Config holds the hyperparameters for the GPT model
type Config struct {
	VocabSize  int // vocabulary size
	NEmbedding int // embedding dimension
	NHead      int // number of attention heads
	NLayer     int // number of transformer layers
	BlockSize  int // maximum sequence length
}

// Model represents a GPT model with all its parameters
type Model struct {
	config    Config
	stateDict map[string][][]*autograd.Value // model parameters organized by layer
	params    []*autograd.Value              // flattened list of all parameters
	headDim   int                            // dimension per attention head
}

func (model *Model) Config() Config {
	return model.config
}

// New creates a new GPT model with randomly initialized parameters
func New(config Config) *Model {
	m := &Model{
		config:    config,
		stateDict: make(map[string][][]*autograd.Value),
		headDim:   config.NEmbedding / config.NHead,
	}

	// Initialize parameters with Gaussian random values
	std := 0.08

	// Token embedding: vocab_size x n_embd
	m.stateDict["wte"] = randomMatrix(config.VocabSize, config.NEmbedding, std)

	// Position embedding: block_size x n_embd
	m.stateDict["wpe"] = randomMatrix(config.BlockSize, config.NEmbedding, std)

	// Language model head: vocab_size x n_embd
	m.stateDict["lm_head"] = randomMatrix(config.VocabSize, config.NEmbedding, std)

	// Initialize parameters for each transformer layer
	for i := 0; i < config.NLayer; i++ {
		prefix := layerPrefix(i)

		// Attention projection matrices
		m.stateDict[prefix+"attn_wq"] = randomMatrix(config.NEmbedding, config.NEmbedding, std) // Query
		m.stateDict[prefix+"attn_wk"] = randomMatrix(config.NEmbedding, config.NEmbedding, std) // Key
		m.stateDict[prefix+"attn_wv"] = randomMatrix(config.NEmbedding, config.NEmbedding, std) // Value
		m.stateDict[prefix+"attn_wo"] = randomMatrix(config.NEmbedding, config.NEmbedding, std) // Output

		// MLP matrices
		m.stateDict[prefix+"mlp_fc1"] = randomMatrix(4*config.NEmbedding, config.NEmbedding, std) // Expand
		m.stateDict[prefix+"mlp_fc2"] = randomMatrix(config.NEmbedding, 4*config.NEmbedding, std) // Contract
	}

	// Flatten all parameters into a single list for optimization
	m.params = make([]*autograd.Value, 0)
	for _, mat := range m.stateDict {
		for _, row := range mat {
			m.params = append(m.params, row...)
		}
	}

	return m
}

// randomMatrix creates a matrix of Value nodes initialized with Gaussian random values
func randomMatrix(nOut, nIn int, std float64) [][]*autograd.Value {
	mat := make([][]*autograd.Value, nOut)
	for i := range mat {
		mat[i] = make([]*autograd.Value, nIn)
		for j := range mat[i] {
			mat[i][j] = autograd.NewValue(rand.NormFloat64()*std, nil, nil)
		}
	}
	return mat
}

// layerPrefix returns the string prefix for a given layer index
func layerPrefix(layerIdx int) string {
	return fmt.Sprintf("layer%d.", layerIdx)
}

// NumParams returns the total number of parameters in the model
func (m *Model) NumParams() int {
	return len(m.params)
}

// Params returns all model parameters as a flat slice
func (m *Model) Params() []*autograd.Value {
	return m.params
}
