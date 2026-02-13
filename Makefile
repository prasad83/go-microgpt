.PHONY: build run clean test fmt vet

# Build the binary
build:
	go build -o bin/microgpt ./cmd/microgpt

# Run the program
run: build
	./bin/microgpt

# Clean build artifacts
clean:
	rm -rf bin/
	rm -f input.txt

# Run tests
test:
	go test ./...

# Format code
fmt:
	go fmt ./...

# Run go vet
vet:
	go vet ./...

# Run all checks
check: fmt vet test

# Install dependencies (none for this project, but useful for future)
deps:
	go mod download
	go mod tidy

# Show project structure
tree:
	tree -I 'bin|.git'