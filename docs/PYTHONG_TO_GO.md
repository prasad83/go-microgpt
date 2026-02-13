# Python to Go Port - Implementation Notes

## Overview

This document highlights key differences between Karpathy's `microgpt.py` and this Go implementation.

## Language Differences

### Memory Management

**Python:**
```python
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')
```

**Go:**
```go
type Value struct {
    Data       float64
    Grad       float64
    children   []*Value
    localGrads []float64
}
```

- Go uses explicit pointers (`*Value`) for references
- Go's garbage collector handles memory automatically
- Python's `__slots__` optimization not needed in Go

### Operator Overloading

**Python:**
```python
def __add__(self, other):
    return Value(self.data + other.data, ...)

def __mul__(self, other):
    return Value(self.data * other.data, ...)
```

**Go:**
```go
func (v *Value) Add(other *Value) *Value {
    return NewValue(v.Data + other.Data, ...)
}

func (v *Value) Mul(other *Value) *Value {
    return NewValue(v.Data * other.Data, ...)
}
```

- Go doesn't support operator overloading
- Method names (`Add`, `Mul`) replace operators (`+`, `*`)

### List Comprehensions

**Python:**
```python
mat = [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
```

**Go:**
```go
mat := make([][]*Value, nOut)
for i := range mat {
    mat[i] = make([]*Value, nIn)
    for j := range mat[i] {
        mat[i][j] = NewValue(rand.NormFloat64()*std, nil, nil)
    }
}
```

- Go requires explicit loops
- More verbose but clearer memory allocation

## Structural Differences

### Package Organization

**Python:** Single file (`microgpt.py`)

**Go:** Organized into packages
```
internal/
  autograd/    - Automatic differentiation
  data/        - Dataset loading
  model/       - Model architecture
  tokenizer/   - Tokenization
  trainer/     - Training loop
```

Benefits:
- Better separation of concerns
- Easier testing and maintenance
- Explicit dependencies

### Global State

**Python:**
```python
random.seed(42)
state_dict = {...}
params = [...]
m = [0.0] * len(params)
```

**Go:**
```go
type Model struct {
    stateDict map[string][][]*Value
    params    []*Value
}

type Trainer struct {
    m []float64
    v []float64
}
```

- Go encapsulates state in structs
- No global variables (except in main)
- Better for concurrent execution

## Implementation Details

### String Formatting

**Python:**
```python
state_dict[f'layer{i}.attn_wq'] = matrix(...)
```

**Go:**
```go
func layerPrefix(i int) string {
    return fmt.Sprintf("layer%d.", i)
}
stateDict[prefix+"attn_wq"] = randomMatrix(...)
```

### Random Number Generation

**Python:**
```python
random.seed(42)
random.gauss(0, std)
random.choices(range(vocab_size), weights=[...])
```

**Go:**
```go
rand.Seed(42)
rand.NormFloat64() * std

// Weighted sampling
r := rand.Float64()
cumsum := 0.0
for i, w := range weights {
    cumsum += w
    if r < cumsum {
        return i
    }
}
```

### Error Handling

**Python:**
```python
# Implicit exceptions
docs = [l.strip() for l in open('input.txt').read()...]
```

**Go:**
```go
// Explicit error handling
file, err := os.Open("input.txt")
if err != nil {
    return nil, fmt.Errorf("failed to open file: %w", err)
}
defer file.Close()
```

- Go requires explicit error checking
- More robust error handling
- Errors are values, not exceptions

## Performance Considerations

### Python Advantages
- Simpler, more concise syntax
- Native list/dict comprehensions
- Operator overloading makes math code cleaner

### Go Advantages
- Compiled (faster execution)
- Static typing catches bugs at compile time
- Better memory control
- Easier concurrency (though not used here)
- No Python interpreter overhead

### Typical Performance
For this small model:
- **Python**: ~2-3 minutes for 1000 steps
- **Go**: ~1-2 minutes for 1000 steps (estimated)

## Testing

**Python:**
```python
# Typically external framework (pytest, unittest)
# No built-in testing in microgpt.py
```

**Go:**
```go
// Built-in testing framework
func TestValueAdd(t *testing.T) {
    a := NewValue(2.0, nil, nil)
    b := NewValue(3.0, nil, nil)
    c := a.Add(b)
    if c.Data != 5.0 {
        t.Errorf("Expected 5.0, got %f", c.Data)
    }
}
```

- Go has built-in testing (`go test`)
- Tests live alongside code (`*_test.go`)

## Type Safety

**Python:** Dynamic typing
```python
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]
```

**Go:** Static typing
```go
func linear(x []*autograd.Value, w [][]*autograd.Value) []*autograd.Value {
    // Type checked at compile time
}
```

Benefits of Go's approach:
- Catch type errors before runtime
- Better IDE support (autocomplete, refactoring)
- Self-documenting function signatures

## Equivalent Functionality

Despite structural differences, the implementations are mathematically equivalent:

1. **Same autograd algorithm**: Reverse-mode automatic differentiation
2. **Same model architecture**: GPT-2 style transformer
3. **Same optimizer**: Adam with bias correction
4. **Same training procedure**: Token-by-token next-token prediction
5. **Same generation**: Temperature-controlled autoregressive sampling

## Key Learnings

### When to Choose Python
- Rapid prototyping
- Research/exploration
- When ecosystem libraries are critical
- Notebook-style experimentation

### When to Choose Go
- Production systems
- Performance-critical applications
- Large codebases requiring maintainability
- When strong typing prevents bugs
- Concurrent/parallel workloads

## Code Metrics

### Python (microgpt.py)
- Lines: ~150
- Files: 1
- Dependencies: 0 (beyond stdlib)

### Go (this implementation)
- Lines: ~1200
- Files: 13
- Dependencies: 0 (beyond stdlib)

The Go version is more verbose but offers:
- Better organization
- Type safety
- Built-in testing
- Easier maintenance as project grows

## Migration Tips

If porting other Python ML code to Go:

1. **Start with data structures**: Define structs for model components
2. **Replace operators**: Map Python operators to method calls
3. **Handle errors explicitly**: Don't rely on exceptions
4. **Test incrementally**: Port and test small pieces
5. **Use benchmarks**: Go has great profiling tools
6. **Consider interfaces**: For pluggable components

## Conclusion

Both implementations serve their purpose:
- **Python**: Educational, concise, easy to modify
- **Go**: Production-ready, type-safe, maintainable

The port demonstrates that you can implement ML algorithms in Go without sacrificing clarity, while gaining the benefits of static typing and compiled performance.