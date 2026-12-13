//go:build !amd64

package fft

// ifftFolded reports false: only amd64 has a scaled final-pass kernel, so IFFT
// keeps its separate 1/n pass (ifftfold_amd64.go).
func (p *Plan) ifftFolded(dst, src []complex128) bool { return false }
