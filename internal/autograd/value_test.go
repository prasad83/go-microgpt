package autograd

import (
	"math"
	"testing"
)

func TestValueAdd(t *testing.T) {
	a := NewValue(2.0, nil, nil)
	b := NewValue(3.0, nil, nil)
	c := a.Add(b)

	if c.Data != 5.0 {
		t.Errorf("Expected 5.0, got %f", c.Data)
	}
}

func TestValueMul(t *testing.T) {
	a := NewValue(2.0, nil, nil)
	b := NewValue(3.0, nil, nil)
	c := a.Mul(b)

	if c.Data != 6.0 {
		t.Errorf("Expected 6.0, got %f", c.Data)
	}
}

func TestValuePow(t *testing.T) {
	a := NewValue(2.0, nil, nil)
	c := a.Pow(3.0)

	if c.Data != 8.0 {
		t.Errorf("Expected 8.0, got %f", c.Data)
	}
}

func TestValueExp(t *testing.T) {
	a := NewValue(1.0, nil, nil)
	c := a.Exp()

	expected := math.Exp(1.0)
	if math.Abs(c.Data-expected) > 1e-10 {
		t.Errorf("Expected %f, got %f", expected, c.Data)
	}
}

func TestValueLog(t *testing.T) {
	a := NewValue(math.E, nil, nil)
	c := a.Log()

	if math.Abs(c.Data-1.0) > 1e-10 {
		t.Errorf("Expected 1.0, got %f", c.Data)
	}
}

func TestValueReLU(t *testing.T) {
	a := NewValue(2.0, nil, nil)
	b := NewValue(-3.0, nil, nil)

	c := a.ReLU()
	d := b.ReLU()

	if c.Data != 2.0 {
		t.Errorf("Expected 2.0, got %f", c.Data)
	}
	if d.Data != 0.0 {
		t.Errorf("Expected 0.0, got %f", d.Data)
	}
}

func TestBackwardSimple(t *testing.T) {
	// Test: z = x + y, where x=2, y=3
	x := NewValue(2.0, nil, nil)
	y := NewValue(3.0, nil, nil)
	z := x.Add(y)

	z.Backward()

	// dz/dx = 1, dz/dy = 1
	if x.Grad != 1.0 {
		t.Errorf("Expected x.Grad=1.0, got %f", x.Grad)
	}
	if y.Grad != 1.0 {
		t.Errorf("Expected y.Grad=1.0, got %f", y.Grad)
	}
}

func TestBackwardChain(t *testing.T) {
	// Test: z = (x + y) * x, where x=2, y=3
	// z = 5 * 2 = 10
	// dz/dx = (x+y) + x = 5 + 2 = 7
	// dz/dy = x = 2
	x := NewValue(2.0, nil, nil)
	y := NewValue(3.0, nil, nil)
	sum := x.Add(y)
	z := sum.Mul(x)

	z.Backward()

	if math.Abs(x.Grad-7.0) > 1e-10 {
		t.Errorf("Expected x.Grad=7.0, got %f", x.Grad)
	}
	if math.Abs(y.Grad-2.0) > 1e-10 {
		t.Errorf("Expected y.Grad=2.0, got %f", y.Grad)
	}
}
