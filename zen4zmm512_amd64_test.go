package fft

import (
	"slices"
	"testing"
)

// TestZen4Zmm512Table: every entry multiplies back to its length and uses
// radices the passes have kernels for; csCompFactorize takes it when
// zen4Zmm512On is set, on any machine, and not otherwise.
func TestZen4Zmm512Table(t *testing.T) {
	isolatePlans(t)
	defer func(z bool) { zen4Zmm512On = z }(zen4Zmm512On)
	for n, f := range zen4Zmm512Table {
		if product(f) != n || !slices.ContainsFunc(f, func(r int) bool { return r == 10 || r == 12 }) {
			t.Fatalf("%d: %v", n, f)
		}
		for _, r := range f {
			if !fmaRadix(r) {
				t.Errorf("%d: radix %d has no FMA kernel", n, r)
			}
		}
		zen4Zmm512On = true
		if got := csCompFactorize(n); !slices.Equal(got, f) {
			t.Errorf("csCompFactorize(%d) = %v with the route on, want %v", n, got, f)
		}
		got := csCompFactorize(n)
		got[0] = -1 // the table's slice must not be handed out
		if zen4Zmm512Table[n][0] == -1 {
			t.Errorf("%d: csCompFactorize returned the table's own slice", n)
		}
		zen4Zmm512On = false
		if got := csCompFactorize(n); slices.Equal(got, f) {
			t.Errorf("csCompFactorize(%d) = %v with the route off", n, got)
		}
	}
}
