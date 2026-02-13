package autograd

import (
	"math"
)

// Value represents a scalar value in the computation graph with automatic differentiation support.
// It tracks the data, gradient, children nodes, and local gradients for backpropagation.
type Value struct {
	Data       float64   // scalar value of this node calculated during forward pass
	Grad       float64   // derivative of the loss w.r.t. this node, calculated in backward pass
	children   []*Value  // children of this node in the computation graph
	localGrads []float64 // local derivative of this node w.r.t. its children
}

// NewValue creates a new Value node with the given data and optional children/local gradients
func NewValue(data float64, children []*Value, localGrads []float64) *Value {
	return &Value{
		Data:       data,
		Grad:       0,
		children:   children,
		localGrads: localGrads,
	}
}

// Add performs addition: self + other
func (v *Value) Add(other *Value) *Value {
	return NewValue(
		v.Data+other.Data,
		[]*Value{v, other},
		[]float64{1, 1},
	)
}

// AddScalar adds a scalar value
func (v *Value) AddScalar(scalar float64) *Value {
	other := NewValue(scalar, nil, nil)
	return v.Add(other)
}

// Mul performs multiplication: self * other
func (v *Value) Mul(other *Value) *Value {
	return NewValue(
		v.Data*other.Data,
		[]*Value{v, other},
		[]float64{other.Data, v.Data},
	)
}

// MulScalar multiplies by a scalar value
func (v *Value) MulScalar(scalar float64) *Value {
	other := NewValue(scalar, nil, nil)
	return v.Mul(other)
}

// Pow raises the value to a power
func (v *Value) Pow(exponent float64) *Value {
	return NewValue(
		math.Pow(v.Data, exponent),
		[]*Value{v},
		[]float64{exponent * math.Pow(v.Data, exponent-1)},
	)
}

// Log computes natural logarithm
func (v *Value) Log() *Value {
	return NewValue(
		math.Log(v.Data),
		[]*Value{v},
		[]float64{1 / v.Data},
	)
}

// Exp computes exponential (e^x)
func (v *Value) Exp() *Value {
	expData := math.Exp(v.Data)
	return NewValue(
		expData,
		[]*Value{v},
		[]float64{expData},
	)
}

// ReLU applies ReLU activation function
func (v *Value) ReLU() *Value {
	data := math.Max(0, v.Data)
	var grad float64
	if v.Data > 0 {
		grad = 1
	}
	return NewValue(data, []*Value{v}, []float64{grad})
}

// Neg negates the value
func (v *Value) Neg() *Value {
	return v.MulScalar(-1)
}

// Sub performs subtraction: self - other
func (v *Value) Sub(other *Value) *Value {
	return v.Add(other.Neg())
}

// Div performs division: self / other
func (v *Value) Div(other *Value) *Value {
	return v.Mul(other.Pow(-1))
}

// Backward performs backpropagation to compute gradients
// It builds a topological ordering of the computation graph and applies the chain rule
func (v *Value) Backward() {
	// Build topological order using DFS
	topo := make([]*Value, 0)
	visited := make(map[*Value]bool)

	var buildTopo func(*Value)
	buildTopo = func(node *Value) {
		if visited[node] {
			return
		}
		visited[node] = true
		for _, child := range node.children {
			buildTopo(child)
		}
		topo = append(topo, node)
	}

	buildTopo(v)

	// Set gradient of output to 1
	v.Grad = 1

	// Backpropagate gradients in reverse topological order
	for i := len(topo) - 1; i >= 0; i-- {
		node := topo[i]
		for j, child := range node.children {
			child.Grad += node.localGrads[j] * node.Grad
		}
	}
}

// ZeroGrad resets the gradient to zero
func (v *Value) ZeroGrad() {
	v.Grad = 0
}
