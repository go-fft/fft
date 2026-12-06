package fft

import (
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

// TestZnFMABindRuns: the binder of an FMA plan is called with one flag per
// stage and gives a frame plan exactly where the frame kernels exist (AVX2).
// It is a test of its own because a class without AVX2 never builds an FMA
// frame plan from a transform, so only a direct call reaches its body there.
func TestZnFMABindRuns(t *testing.T) {
	tw := make([]complex128, 64)
	for i := range tw {
		tw[i] = complex(float64(i)+0.5, 0.25)
	}
	bind := znFMABind([]skStage{{fma: true}, {}})
	p := bind([]int{4, 4}, []uint8{0, 0}, tw, tw, nil, nil, false)
	if (p != nil) != kernels.UseStockhamAVX2 {
		t.Fatalf("frame plan built = %v, but UseStockhamAVX2 = %v", p != nil, kernels.UseStockhamAVX2)
	}
}
