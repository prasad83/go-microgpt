package trainer

import (
	"fmt"
	"math"

	"microgpt/internal/autograd"
	"microgpt/internal/model"
	"microgpt/internal/tokenizer"
)

// Config holds training hyperparameters
type Config struct {
	NumSteps     int     // number of training steps
	LearningRate float64 // initial learning rate
	Beta1        float64 // Adam beta1 (first moment decay)
	Beta2        float64 // Adam beta2 (second moment decay)
	EpsAdam      float64 // Adam epsilon for numerical stability
}

// Trainer manages the training loop and optimizer state
type Trainer struct {
	model  *model.Model
	tok    *tokenizer.Tokenizer
	docs   []string
	config Config

	// Adam optimizer buffers
	m []float64 // first moment estimates
	v []float64 // second moment estimates
}

// New creates a new Trainer
func New(m *model.Model, tok *tokenizer.Tokenizer, docs []string, config Config) *Trainer {
	numParams := m.NumParams()
	return &Trainer{
		model:  m,
		tok:    tok,
		docs:   docs,
		config: config,
		m:      make([]float64, numParams),
		v:      make([]float64, numParams),
	}
}

// Train executes the training loop
func (t *Trainer) Train() {
	params := t.model.Params()

	for step := 0; step < t.config.NumSteps; step++ {
		// Select a document for this training step
		doc := t.docs[step%len(t.docs)]

		// Tokenize the document
		tokens := t.tok.Encode(doc)

		// Limit sequence length to block size
		seqLen := min(t.model.Config().BlockSize, len(tokens)-1)

		// Forward pass: compute loss over the sequence
		loss := t.forwardPass(tokens, seqLen)

		// Backward pass: compute gradients
		loss.Backward()

		// Update parameters using Adam optimizer
		t.updateParams(params, step)

		// Print progress
		fmt.Printf("step %4d / %4d | loss %.4f\n", step+1, t.config.NumSteps, loss.Data)
	}
}

// forwardPass performs a forward pass through the model and computes the loss
func (t *Trainer) forwardPass(tokens []int, seqLen int) *autograd.Value {
	cache := model.NewKVCache(t.model.Config().NLayer)
	losses := make([]*autograd.Value, 0, seqLen)

	for posID := 0; posID < seqLen; posID++ {
		tokenID := tokens[posID]
		targetID := tokens[posID+1]

		// Forward pass to get logits
		logits := t.model.Forward(tokenID, posID, cache)

		// Compute probabilities
		probs := model.Softmax(logits)

		// Negative log likelihood loss for this position
		lossT := probs[targetID].Log().Neg()
		losses = append(losses, lossT)
	}

	// Average loss over the sequence
	totalLoss := autograd.NewValue(0, nil, nil)
	for _, l := range losses {
		totalLoss = totalLoss.Add(l)
	}
	avgLoss := totalLoss.MulScalar(1.0 / float64(seqLen))

	return avgLoss
}

// updateParams updates model parameters using the Adam optimizer
func (t *Trainer) updateParams(params []*autograd.Value, step int) {
	// Linear learning rate decay
	lrT := t.config.LearningRate * (1.0 - float64(step)/float64(t.config.NumSteps))

	for i, p := range params {
		// Update biased first moment estimate
		t.m[i] = t.config.Beta1*t.m[i] + (1-t.config.Beta1)*p.Grad

		// Update biased second moment estimate
		t.v[i] = t.config.Beta2*t.v[i] + (1-t.config.Beta2)*p.Grad*p.Grad

		// Compute bias-corrected first moment estimate
		mHat := t.m[i] / (1 - math.Pow(t.config.Beta1, float64(step+1)))

		// Compute bias-corrected second moment estimate
		vHat := t.v[i] / (1 - math.Pow(t.config.Beta2, float64(step+1)))

		// Update parameter
		p.Data -= lrT * mHat / (math.Sqrt(vHat) + t.config.EpsAdam)

		// Zero the gradient for next iteration
		p.Grad = 0
	}
}

// min returns the minimum of two integers
func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
