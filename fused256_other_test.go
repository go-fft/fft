//go:build !amd64

package fft

import "testing"

// Off amd64 the fused 256-point kernel does not exist: the route is off, and
// the stub reports that it did nothing.
func TestFused256NotHere(t *testing.T) {
	if p := NewPlan(256); fused256Route(256) || (p.sk != nil && p.sk.f256) {
		t.Error("the fused 256-point route is on off amd64")
	}
	if fused256Run(nil, nil, false) {
		t.Error("fused256Run reports a transform off amd64")
	}
	if p := NewPlan(512); fused512Route(512) || p.f512 || (p.sk != nil && p.sk.f512) || fused512Run(nil, nil, false) {
		t.Error("the fused 512-point route is on off amd64")
	}
	if p := NewPlan(1024); fused1024Route(1024) || (p.sk != nil && p.sk.f1024) || fused1024Run(nil, nil, false) {
		t.Error("the fused 1024-point route is on off amd64")
	}
	if p := NewPlan(64); fusedCRoute(64) != 0 || p.f64 || fused64Run(nil, nil, false) {
		t.Error("the fused 64-point route is on off amd64")
	}
	if p := NewPlan(128); fusedCRoute(128) != 0 || p.f128 || fused128Run(nil, nil, false) {
		t.Error("the fused 128-point route is on off amd64")
	}
	if p := NewPlan(2048); fused2048Route(2048) || (p.sk != nil && p.sk.f2048) || fused2048Run(nil, nil, false) {
		t.Error("the fused 2048-point route is on off amd64")
	}
}
