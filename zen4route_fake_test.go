package fft

import "testing"

// These two cover the Zen 4 split-512 hooks on every GOARCH: zen4Split512 and
// zen4Modes are nil off a Zen 4 (and off amd64), so the lines that read them were
// covered only where the runner happened to be one. The tests set them.

// TestHswSplitKeptZen4Length: a length of zen4Split512 is kept whatever the floor.
func TestHswSplitKeptZen4Length(t *testing.T) {
	isolatePlans(t)
	defer func(f, m int, z map[int]bool) { hswSplitFloor, zen3RouteMax, zen4Split512 = f, m, z }(hswSplitFloor, zen3RouteMax, zen4Split512)
	hswSplitFloor, zen3RouteMax = 1<<20, 0
	zen4Split512 = nil
	if hswSplitKept(64) {
		t.Fatal("a length below the floor was kept without a zen4Split512 entry")
	}
	zen4Split512 = map[int]bool{64: true}
	if !hswSplitKept(64) {
		t.Error("a zen4Split512 length was not kept")
	}
}

// TestZen4ModesGivePassModes: a plan of a zen4Split512 length takes the modes
// zen4Modes gives its passes.
func TestZen4ModesGivePassModes(t *testing.T) {
	isolatePlans(t)
	defer func(z map[int]bool, m func(r, ido, l1 []int) []uint8) { zen4Split512, zen4Modes = z, m }(zen4Split512, zen4Modes)
	zen4Split512 = map[int]bool{64: true}
	zen4Modes = func(r, ido, l1 []int) []uint8 {
		m := make([]uint8, len(r))
		for i := range m {
			if ido[i]%4 == 0 { // the split twiddles come in groups of 4
				m[i] = 3
			}
		}
		return m
	}
	p := newSKPlanFactors(64, []int{8, 8})
	for k, st := range p.stages {
		want := uint8(0)
		if st.ido%4 == 0 {
			want = 3
		}
		if st.split != want {
			t.Errorf("stage %d (ido %d): split mode %d, want zen4Modes' %d", k, st.ido, st.split, want)
		}
	}
}
