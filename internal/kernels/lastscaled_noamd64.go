//go:build !amd64

package kernels

// StockhamLastScaled reports false: the fft package keeps its separate 1/n pass.
func StockhamLastScaled(r, l1 int, cc, ch []complex128, inverse bool, s float64) bool {
	return false
}

// StockhamLastScaledOK reports false.
func StockhamLastScaledOK(r int) bool { return false }
