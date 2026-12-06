//go:build !amd64

package kernels

import "testing"

// Off amd64 there is no fused kernel: the route is off and the stubs do nothing.
func TestFused256Stubs(t *testing.T) {
	if Fused256On {
		t.Error("Fused256On is true off amd64")
	}
	if Fused256(new([256]complex128), new([256]complex128), false) {
		t.Error("Fused256 reports a transform off amd64")
	}
	if Fused256Table(false) != nil || Fused256Table(true) != nil {
		t.Error("Fused256Table is not nil off amd64")
	}
	Fused64Prepare()
	Fused128Prepare()
	if Fused64On || Fused128On {
		t.Error("Fused64On or Fused128On is true off amd64")
	}
	if Fused64(new([64]complex128), new([64]complex128), false) || Fused128(new([128]complex128), new([128]complex128), false) {
		t.Error("Fused64 or Fused128 reports a transform off amd64")
	}
	if Fused64Table(false) != nil || Fused128Table(true) != nil {
		t.Error("Fused64Table or Fused128Table is not nil off amd64")
	}
	Fused512Prepare()
	if Fused512On || Fused512(new([512]complex128), new([512]complex128), false) {
		t.Error("Fused512On is true, or Fused512 reports a transform, off amd64")
	}
	if Fused512Table(false) != nil || Fused512Table(true) != nil {
		t.Error("Fused512Table is not nil off amd64")
	}
	if Fused1024On {
		t.Error("Fused1024On is true off amd64")
	}
	if Fused1024(new([1024]complex128), new([1024]complex128), false) {
		t.Error("Fused1024 reports a transform off amd64")
	}
	if Fused1024Table(false) != nil || Fused1024Table(true) != nil {
		t.Error("Fused1024Table is not nil off amd64")
	}
	if Fused2048On {
		t.Error("Fused2048On is true off amd64")
	}
	if Fused2048(new([2048]complex128), new([2048]complex128), false) {
		t.Error("Fused2048 reports a transform off amd64")
	}
	if Fused2048Table(false) != nil || Fused2048Table(true) != nil {
		t.Error("Fused2048Table is not nil off amd64")
	}
}
