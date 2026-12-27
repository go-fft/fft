package fft

import (
	"fmt"
	"os"
	"strings"
	"testing"
)

// cpuLine returns the first /proc/cpuinfo line that starts with key.
func cpuLine(key string) string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return "unreadable"
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, key) {
			return l
		}
	}
	return "absent"
}

// BenchmarkIFFTFold separates the inverse's own passes from its 1/n scaling
// pass: FFT, IFFT (execute + scale) and the unscaled inverse (execute alone).
func BenchmarkIFFTFold(b *testing.B) {
	b.Logf("cpu: %s", cpuLine("model name"))
	fl := cpuLine("flags")
	b.Logf("avx512f=%v", strings.Contains(fl, " avx512f"))
	for _, n := range []int{1296, 1080, 1440, 1920, 512, 1024, 2048, 4096} {
		p := NewPlan(n)
		src := make([]complex128, n)
		for i := range src {
			src[i] = complex(float64(i%7)-3, float64(i%5)-2)
		}
		dst := make([]complex128, n)
		b.Run(fmt.Sprintf("FFT/%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				p.FFT(dst, src)
			}
		})
		b.Run(fmt.Sprintf("IFFT/%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				p.IFFT(dst, src)
			}
		})
		b.Run(fmt.Sprintf("IFFTunscaled/%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				p.execute(dst, src, true)
			}
		})
	}
}
