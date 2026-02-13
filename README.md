# MicroGPT

A pure Go implementation of a minimal GPT (Generative Pre-trained Transformer) model, ported from [Andrej Karpathy's microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95).

## Overview

This is the most atomic way to train and inference a GPT in pure, dependency-free Go. It implements the complete algorithm with everything else being just efficiency.

The implementation includes:
- **Automatic Differentiation**: Custom autograd engine for computing gradients
- **GPT-2 Architecture**: Simplified transformer with multi-head attention, MLP blocks, and RMSNorm
- **Adam Optimizer**: First and second moment estimation for efficient training
- **Character-level Tokenization**: Simple tokenizer based on unique characters
- **Autoregressive Generation**: Temperature-controlled text generation

## Project Structure

```
microgpt/
├── cmd/
│   └── microgpt/
│       └── main.go           # Main entry point
├── internal/
│   ├── autograd/
│   │   └── value.go          # Automatic differentiation engine
│   ├── data/
│   │   └── loader.go         # Dataset loading utilities
│   ├── model/
│   │   ├── model.go          # Model configuration and initialization
│   │   ├── ops.go            # Neural network operations
│   │   ├── forward.go        # Forward pass implementation
│   │   └── generate.go       # Text generation
│   ├── tokenizer/
│   │   └── tokenizer.go      # Character-level tokenizer
│   └── trainer/
│       └── trainer.go        # Training loop and Adam optimizer
├── go.mod                     # Go module definition
└── README.md                  # This file
```

## Features

- **Pure Go**: No external dependencies, just the standard library
- **Educational**: Clean, readable code with extensive comments
- **Complete**: Includes training and inference
- **Configurable**: Easy to adjust hyperparameters

## Architecture Details

### Model Configuration
- Embedding dimension: 16
- Attention heads: 4
- Layers: 1
- Block size (context): 16
- Vocabulary: Character-level (unique chars + BOS token)

### Training
- Optimizer: Adam (β₁=0.85, β₂=0.99)
- Learning rate: 0.01 with linear decay
- Training steps: 1000
- Loss: Cross-entropy (negative log-likelihood)

### Key Differences from GPT-2
- LayerNorm → RMSNorm (simpler, no learnable params)
- No bias terms
- GeLU → ReLU activation
- Much smaller scale (educational purposes)

## Usage

### Build and Run

```bash
# Build the project
cd microgpt
go build -o microgpt ./cmd/microgpt

# Run training and generation
./microgpt
```

### Expected Output

The program will:
1. Download the names dataset (if not present)
2. Create a character-level tokenizer
3. Initialize a GPT model with ~10K parameters
4. Train for 1000 steps
5. Generate 20 new samples

Example:
```
MicroGPT - The most atomic way to train and inference a GPT in pure Go
Port of Andrej Karpathy's microgpt.py

Loading dataset...
num docs: 32033
vocab size: 28
num params: 10276

Training...
step    1 / 1000 | loss 3.3012
step    2 / 1000 | loss 3.2156
...
step 1000 / 1000 | loss 1.8234

Training completed in 2m15s

--- inference (new, hallucinated names) ---
sample  1: jaxon
sample  2: mira
...
```

## Code Walkthrough

### Automatic Differentiation (autograd)

The `Value` type represents a node in the computation graph:

```go
type Value struct {
    Data       float64   // Forward pass value
    Grad       float64   // Gradient (∂L/∂Data)
    children   []*Value  // Child nodes
    localGrads []float64 // ∂this/∂child
}
```

Operations like `Add`, `Mul`, `Exp`, etc. build the graph. The `Backward()` method performs reverse-mode automatic differentiation using topological sorting.

### Model Architecture

The GPT model follows the transformer architecture:

1. **Token + Position Embedding**: Look up embeddings and add them
2. **Transformer Layers**: Each layer contains:
   - Multi-head self-attention
   - Residual connections
   - RMSNorm
   - Two-layer MLP with ReLU
3. **Language Model Head**: Project to vocabulary logits

### Training Loop

For each training step:
1. Sample a document from the dataset
2. Tokenize it (add BOS tokens)
3. Forward pass: compute predictions and loss
4. Backward pass: compute gradients
5. Adam update: adjust parameters

### Generation

Autoregressive sampling:
1. Start with BOS token
2. Forward pass to get logits
3. Apply temperature scaling
4. Sample from softmax probabilities
5. Repeat until BOS or max length

## Customization

### Adjust Hyperparameters

Edit `cmd/microgpt/main.go`:

```go
config := model.Config{
    VocabSize:  tok.VocabSize(),
    NEmbedding: 32,  // Larger model
    NHead:      8,   // More heads
    NLayer:     2,   // Deeper network
    BlockSize:  32,  // Longer context
}

trainerConfig := trainer.Config{
    NumSteps:     5000,  // More training
    LearningRate: 0.001, // Lower LR
    // ...
}
```

### Use Custom Dataset

Replace `input.txt` with your own text file (one document per line).

## Performance Notes

This implementation prioritizes clarity over performance. For production use, consider:
- Batch processing
- GPU acceleration (not available in pure Go)
- Efficient matrix operations (BLAS libraries)
- Caching and optimization
- Larger models and datasets

## Credits

Based on Andrej Karpathy's [microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) - a minimal, educational GPT implementation in Python.

## License

MIT License - Feel free to use for learning and experimentation.