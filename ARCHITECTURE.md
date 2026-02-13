# MicroGPT Project Structure

## Directory Layout

```
microgpt/
├── cmd/
│   └── microgpt/
│       └── main.go                 # Application entry point
├── internal/
│   ├── autograd/
│   │   ├── value.go                # Automatic differentiation engine
│   │   └── value_test.go           # Unit tests for autograd
│   ├── data/
│   │   └── loader.go               # Dataset loading and preprocessing
│   ├── model/
│   │   ├── model.go                # Model config and parameter initialization
│   │   ├── ops.go                  # Neural network operations (linear, softmax, rmsnorm)
│   │   ├── forward.go              # Forward pass and transformer layer
│   │   └── generate.go             # Text generation (inference)
│   ├── tokenizer/
│   │   └── tokenizer.go            # Character-level tokenization
│   └── trainer/
│       └── trainer.go              # Training loop with Adam optimizer
├── go.mod                           # Go module definition
├── Makefile                         # Build automation
├── .gitignore                       # Git ignore patterns
└── README.md                        # Project documentation
```

## Package Responsibilities

### cmd/microgpt
Main application entry point. Orchestrates the entire workflow:
- Loads dataset
- Creates tokenizer
- Initializes model
- Trains model
- Generates samples

### internal/autograd
**Core automatic differentiation engine**

- `Value`: Represents a scalar in the computation graph
- Supports operations: Add, Mul, Pow, Exp, Log, ReLU, Div, Sub, Neg
- `Backward()`: Computes gradients via reverse-mode autodiff
- Builds topological ordering for backpropagation

**Key Concepts:**
- Each operation creates a new node with references to children
- Local gradients store ∂output/∂input for each operation
- Chain rule applied in reverse topological order

### internal/data
**Dataset loading utilities**

- Downloads default names dataset if not present
- Parses text files (one document per line)
- Shuffles documents for training
- Supports custom datasets

### internal/model
**GPT model architecture**

**model.go:**
- `Config`: Model hyperparameters
- `Model`: Contains state_dict and parameters
- Initialization with random weights (Gaussian, std=0.08)
- Parameter organization by layer

**ops.go:**
- `linear()`: Matrix-vector multiplication (x @ W^T)
- `Softmax()`: Numerically stable softmax
- `rmsnorm()`: Root mean square normalization
- Helper functions for vector operations

**forward.go:**
- `Forward()`: Main forward pass through the model
- `transformerLayer()`: Single transformer block
  - Multi-head self-attention
  - MLP with ReLU activation
  - Residual connections
  - RMSNorm
- `multiHeadAttention()`: Scaled dot-product attention
- `KVCache`: Stores keys/values for autoregressive generation

**generate.go:**
- `Generate()`: Autoregressive text generation
- Temperature-controlled sampling
- Stops at BOS token or max length

### internal/tokenizer
**Character-level tokenization**

- Builds vocabulary from unique characters
- Special BOS (Beginning of Sequence) token
- `Encode()`: text → token IDs (with BOS)
- `Decode()`: token IDs → text

### internal/trainer
**Training orchestration and optimization**

- `Trainer`: Manages training state
- Adam optimizer with:
  - First moment estimates (m)
  - Second moment estimates (v)
  - Bias correction
  - Linear learning rate decay
- Training loop:
  1. Sample document
  2. Tokenize
  3. Forward pass (compute loss)
  4. Backward pass (compute gradients)
  5. Update parameters

## Data Flow

### Training
```
Dataset → Tokenizer → Tokens
                        ↓
Model.Forward() → Logits → Loss
                        ↓
        Loss.Backward() → Gradients
                        ↓
    Trainer.UpdateParams() → New Weights
```

### Inference
```
BOS Token → Model.Forward() → Logits
                ↓
        Temperature Scaling
                ↓
            Softmax
                ↓
        Sample Token ID
                ↓
        Append & Repeat → Text
```

## Key Algorithms

### Automatic Differentiation
1. **Forward Pass**: Build computation graph
2. **Topological Sort**: DFS to order nodes
3. **Backward Pass**: Apply chain rule in reverse order

### Multi-Head Attention
```
Q, K, V = x @ Wq, x @ Wk, x @ Wv
Attention(Q,K,V) = softmax(QK^T / √d_k) V
MultiHead = Concat(head₁, ..., headₕ) @ W_o
```

### Adam Optimizer
```
m_t = β₁ m_{t-1} + (1-β₁) g_t
v_t = β₂ v_{t-1} + (1-β₂) g_t²
m̂_t = m_t / (1 - β₁^t)
v̂_t = v_t / (1 - β₂^t)
θ_t = θ_{t-1} - α m̂_t / (√v̂_t + ε)
```

## Import Graph

```
main (cmd/microgpt)
  ├── data
  ├── tokenizer
  ├── model
  │   └── autograd
  └── trainer
      ├── model
      └── autograd
```

## Build and Run

```bash
# Build
go build -o microgpt ./cmd/microgpt

# Or use Makefile
make build

# Run
./microgpt

# Run tests
go test ./...
```

## Extension Points

To extend this implementation:

1. **Larger Models**: Increase n_embd, n_head, n_layer in Config
2. **Better Tokenization**: Replace character-level with BPE
3. **Optimization**: Add gradient clipping, weight decay
4. **Features**: Add dropout, different activation functions
5. **Architecture**: Implement GPT-3 style or other variants
6. **Efficiency**: Batch processing, caching optimizations