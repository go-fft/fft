package fft

import "testing"

// TestDegeneratePlanKeepsDstTail: a Plan of length 0 or 1 given slices longer
// than its length writes dst[:n] only, like every other length; it used to copy
// the whole of src over dst (go-fft/fft#217). Plan32 is checked alongside.
func TestDegeneratePlanKeepsDstTail(t *testing.T) {
	const extra = 4
	for _, n := range []int{0, 1} {
		src := make([]complex128, n+extra)
		for i := range src {
			src[i] = complex(float64(i+1), -float64(i+1))
		}
		for _, op := range []string{"FFT", "IFFT"} {
			p := NewPlan(n)
			dst := make([]complex128, n+extra)
			for i := range dst {
				dst[i] = complex(100, 100)
			}
			if op == "FFT" {
				p.FFT(dst, src)
			} else {
				p.IFFT(dst, src)
			}
			for i := 0; i < n; i++ {
				if dst[i] != src[i] {
					t.Errorf("n=%d %s: dst[%d] = %v, want %v", n, op, i, dst[i], src[i])
				}
			}
			for i := n; i < len(dst); i++ {
				if dst[i] != complex(100, 100) {
					t.Errorf("n=%d %s: dst[%d] = %v, want untouched (100+100i)", n, op, i, dst[i])
				}
			}
		}

		src32 := make([]complex64, n+extra)
		for i := range src32 {
			src32[i] = complex(float32(i+1), -float32(i+1))
		}
		for _, op := range []string{"FFT", "IFFT"} {
			p := NewPlan32(n)
			dst := make([]complex64, n+extra)
			for i := range dst {
				dst[i] = complex(100, 100)
			}
			if op == "FFT" {
				p.FFT(dst, src32)
			} else {
				p.IFFT(dst, src32)
			}
			for i := 0; i < n; i++ {
				if dst[i] != src32[i] {
					t.Errorf("Plan32 n=%d %s: dst[%d] = %v, want %v", n, op, i, dst[i], src32[i])
				}
			}
			for i := n; i < len(dst); i++ {
				if dst[i] != complex(100, 100) {
					t.Errorf("Plan32 n=%d %s: dst[%d] = %v, want untouched (100+100i)", n, op, i, dst[i])
				}
			}
		}
	}
}
