package data

import (
	"bufio"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"os"
	"strings"
)

const (
	// Default URL for the names dataset
	defaultDatasetURL = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"
)

// LoadDataset loads a dataset from a file. If the file doesn't exist,
// it downloads the default names dataset.
func LoadDataset(filename string) ([]string, error) {
	// Download dataset if it doesn't exist
	if _, err := os.Stat(filename); os.IsNotExist(err) {
		if err := downloadDataset(filename, defaultDatasetURL); err != nil {
			return nil, fmt.Errorf("failed to download dataset: %w", err)
		}
	}

	// Read the file
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}
	defer file.Close()

	// Parse documents (non-empty lines)
	docs := make([]string, 0)
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line != "" {
			docs = append(docs, line)
		}
	}

	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("error reading file: %w", err)
	}

	// Shuffle documents for randomness
	rand.Shuffle(len(docs), func(i, j int) {
		docs[i], docs[j] = docs[j], docs[i]
	})

	return docs, nil
}

// downloadDataset downloads a dataset from the given URL to the specified filename
func downloadDataset(filename, url string) error {
	fmt.Printf("Downloading dataset from %s...\n", url)

	// Make HTTP request
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("bad status: %s", resp.Status)
	}

	// Create output file
	out, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer out.Close()

	// Write response body to file
	_, err = io.Copy(out, resp.Body)
	return err
}
