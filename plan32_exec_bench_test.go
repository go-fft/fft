package fft

import (
	"strconv"
	"testing"
)

// BenchmarkPlan32Execute times a reused Plan32's FFT on slices of exactly n
// points, the call whose cost a bound on dst and src would add to
// (go-fft/fft#217): a fused length where the CPU has the kernel, smooth
// lengths, a prime.
func BenchmarkPlan32Execute(b *testing.B) {
	for _, n := range []int{16, 256, 1000, 1024, 1031} {
		src := make([]complex64, n)
		for i := range src {
			src[i] = complex(float32(i%13)-6, float32(i%7)-3)
		}
		dst := make([]complex64, n)
		p := NewPlan32(n)
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			for b.Loop() {
				p.FFT(dst, src)
			}
		})
	}
}
