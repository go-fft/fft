//go:build !amd64

package fft

// goldenClass: only amd64 has more than one class of digests (see
// exact_golden_class_amd64_test.go).
func goldenClass() string { return "" }
