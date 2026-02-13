package main

import (
	"fmt"
	"log"
	"math/rand"
	"time"

	"microgpt/internal/data"
	"microgpt/internal/model"
	"microgpt/internal/tokenizer"
	"microgpt/internal/trainer"
)

func main() {
	// Set random seed for reproducibility
	rand.Seed(42)

	fmt.Println("MicroGPT - The most atomic way to train and inference a GPT in pure Go")
	fmt.Println("Port of Andrej Karpathy's microgpt.py")
	fmt.Println()

	// Load and prepare the dataset
	fmt.Println("Loading dataset...")
	docs, err := data.LoadDataset("input.txt")
	if err != nil {
		log.Fatalf("Failed to load dataset: %v", err)
	}
	fmt.Printf("num docs: %d\n", len(docs))

	// Create tokenizer from the dataset
	tok := tokenizer.New(docs)
	fmt.Printf("vocab size: %d\n", tok.VocabSize())

	// Initialize model with hyperparameters
	// These match the Python version for comparable results
	config := model.Config{
		VocabSize:  tok.VocabSize(),
		NEmbedding: 16, // embedding dimension
		NHead:      4,  // number of attention heads
		NLayer:     1,  // number of layers
		BlockSize:  16, // maximum sequence length
	}
	m := model.New(config)
	fmt.Printf("num params: %d\n", m.NumParams())
	fmt.Println()

	// Train the model
	fmt.Println("Training...")
	trainerConfig := trainer.Config{
		NumSteps:     1000,
		LearningRate: 0.01,
		Beta1:        0.85,
		Beta2:        0.99,
		EpsAdam:      1e-8,
	}

	startTime := time.Now()
	t := trainer.New(m, tok, docs, trainerConfig)
	t.Train()
	elapsed := time.Since(startTime)

	fmt.Printf("\nTraining completed in %s\n", elapsed)

	// Generate samples
	fmt.Println("\n--- inference (new, hallucinated names) ---")
	temperature := 0.5
	for i := 0; i < 20; i++ {
		sample := m.Generate(tok, config.BlockSize, temperature)
		fmt.Printf("sample %2d: %s\n", i+1, sample)
	}
}
