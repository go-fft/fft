//go:build !amd64

package fft

import "runtime"

// goldenArch names the architecture whose digests the host's Exact output is
// held to. 386 and arm take the amd64 generic set (goldenClass "_generic"):
// they ship no assembly and detect no CPU, so every pass is the Go reference,
// as on an x86-64 part without AVX2 that is not GenuineIntel, and gc fuses no
// multiply-add on either (arm's multiply-accumulate rounds the product), so
// each float32 and float64 operation rounds as it does on amd64. All 458
// digests were checked equal on linux/386 (GO386 sse2 and softfloat) and
// linux/arm (GOARM 5, 6 and 7).
func goldenArch() string {
	if sharesGenericGolden() {
		return "amd64"
	}
	return runtime.GOARCH
}

// goldenClass: only amd64 has more than one class of digests (see
// exact_golden_class_amd64_test.go); 386 and arm read its generic one.
func goldenClass() string {
	if sharesGenericGolden() {
		return "_generic"
	}
	return ""
}

func sharesGenericGolden() bool { return runtime.GOARCH == "386" || runtime.GOARCH == "arm" }

// noAVX2: off amd64 the question does not arise.
func noAVX2() bool { return false }
