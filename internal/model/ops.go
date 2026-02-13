package model

import (
	"math"

	"microgpt/internal/autograd"
)

// linear performs a linear transformation: output = input @ weight^T
// x: input vector [n_in]
// w: weight matrix [n_out, n_in]
// returns: output vector [n_out]
func linear(x []*autograd.Value, w [][]*autograd.Value) []*autograd.Value {
	nOut := len(w)
	output := make([]*autograd.Value, nOut)

	for i := 0; i < nOut; i++ {
		// Compute dot product of input with i-th row of weight matrix
		sum := autograd.NewValue(0, nil, nil)
		for j := range x {
			sum = sum.Add(w[i][j].Mul(x[j]))
		}
		output[i] = sum
	}

	return output
}

// Softmax applies the softmax function to convert logits to probabilities
// Implements numerical stability by subtracting the max value
func Softmax(logits []*autograd.Value) []*autograd.Value {
	// Find max value for numerical stability
	maxVal := logits[0].Data
	for _, l := range logits[1:] {
		if l.Data > maxVal {
			maxVal = l.Data
		}
	}

	// Compute exp(logit - max) for each logit
	exps := make([]*autograd.Value, len(logits))
	total := autograd.NewValue(0, nil, nil)
	for i, l := range logits {
		exps[i] = l.AddScalar(-maxVal).Exp()
		total = total.Add(exps[i])
	}

	// Normalize to get probabilities
	probs := make([]*autograd.Value, len(exps))
	for i, e := range exps {
		probs[i] = e.Div(total)
	}

	return probs
}

// rmsnorm applies Root Mean Square Layer Normalization
// RMSNorm normalizes the input by the root mean square with a small epsilon for stability
func rmsnorm(x []*autograd.Value) []*autograd.Value {
	// Compute mean of squares
	ms := autograd.NewValue(0, nil, nil)
	for _, xi := range x {
		ms = ms.Add(xi.Mul(xi))
	}
	ms = ms.MulScalar(1.0 / float64(len(x)))

	// Compute scale factor: (ms + eps)^(-0.5)
	scale := ms.AddScalar(1e-5).Pow(-0.5)

	// Apply normalization
	output := make([]*autograd.Value, len(x))
	for i, xi := range x {
		output[i] = xi.Mul(scale)
	}

	return output
}

// addVectors performs element-wise addition of two vectors
func addVectors(a, b []*autograd.Value) []*autograd.Value {
	result := make([]*autograd.Value, len(a))
	for i := range a {
		result[i] = a[i].Add(b[i])
	}
	return result
}

// scalarDiv divides a Value by a scalar float64
func scalarDiv(v *autograd.Value, scalar float64) *autograd.Value {
	return v.MulScalar(1.0 / scalar)
}

// sqrtFloat64 is a helper to get square root of a float64
func sqrtFloat64(x float64) float64 {
	return math.Sqrt(x)
}
