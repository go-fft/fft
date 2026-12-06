package kernels

import (
	"math"
	"math/cmplx"
	"os"
	"regexp"
	"runtime"
	"strings"
	"testing"
)

// The 512-bit middle passes keep values in Z16..Z31, which VZEROUPPER does not
// clean, so each hands them back zeroed (go-asmgen#56, go-fft/fft#193: a dirty
// upper half cost a later AVX2 plan 1.3 to 1.9 % on a Zen 4). Two tests, as for
// the fused kernels (fused_highz_amd64_test.go in the root package): one runs
// each kernel and reads the registers back (Zen 4 or any AVX-512F+DQ host), one
// reads the generated assembly (every runner).

var zmmMidHighZKernels = []struct {
	name string
	r    int
}{{"skPass10AVX512FMA", 10}, {"skPass12AVX512FMA", 12}, {"skPass15AVX512FMA", 15}, {"skPass20AVX512FMA", 20}}

// TestZMMMidPassesZeroHighZ runs every 512-bit middle pass, both directions,
// and reads Z16..Z31 on the same locked thread right after it returns.
func TestZMMMidPassesZeroHighZ(t *testing.T) {
	if !hostCPU().avx512() { // not the raw probes: honour a simulated class
		t.Skip("no AVX-512F+DQ (on this CPU or its simulated class)")
	}
	for _, k := range zmmMidHighZKernels {
		r := k.r
		if skPassZMMMid[r] == nil {
			t.Fatalf("no 512-bit kernel for radix %d", r)
		}
		for _, shape := range [][2]int{{12, 3}, {8, 1}, {5, 2}} { // ido, l1
			ido, l1 := shape[0], shape[1]
			n := r * ido * l1
			root := make([]complex128, n)
			for i := range root {
				root[i] = cmplx.Exp(complex(0, -2*math.Pi*float64(i)/float64(n)))
			}
			fwd, conj := StockhamTwiddles(r, ido, l1, root)
			for _, inverse := range []bool{false, true} {
				tw, kc := fwd, &sk512Fwd[0][0]
				if inverse {
					tw, kc = conj, &sk512Inv[0][0]
				}
				cc, ch := stridedSignal(n), make([]complex128, n)
				var z [16][8]uint64
				func() {
					// Z16..Z31 are per-thread state: the kernel and the read
					// must share one thread.
					runtime.LockOSThread()
					defer runtime.UnlockOSThread()
					skPassZMMMid[r](&cc[0], &ch[0], &tw[0], kc, ido, l1)
					ReadHighZ(&z)
				}()
				dirty := 0
				for _, row := range z {
					for _, w := range row {
						if w != 0 {
							dirty++
						}
					}
				}
				if dirty != 0 {
					t.Errorf("%s ido=%d l1=%d inverse=%v: %d of the 128 words of Z16..Z31 are not zero after the kernel returned", k.name, ido, l1, inverse, dirty)
				}
			}
		}
	}
}

// TestPass6AVX512StaysInLowZ reads fma_amd64.s: the 512-bit radix-6 pass fits
// in Z0..Z15, which VZEROUPPER cleans, so it has nothing to zero and must not
// start using a high register without joining zmmMidHighZKernels. It needs no
// AVX-512 and runs everywhere.
func TestPass6AVX512StaysInLowZ(t *testing.T) {
	b, err := os.ReadFile("fma_amd64.s")
	if err != nil {
		t.Fatal(err)
	}
	in, lines, exits := false, 0, 0
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "TEXT ") {
			in = strings.HasPrefix(l, "TEXT ·skPass6AVX512FMA(SB)")
		}
		if !in {
			continue
		}
		lines++
		if useHighReg.MatchString(l) {
			t.Errorf("skPass6AVX512FMA uses a register above 15: %s", strings.TrimSpace(l))
		}
		if strings.TrimSpace(l) == "VZEROUPPER" {
			exits++
		}
	}
	if lines == 0 || exits == 0 {
		t.Fatalf("skPass6AVX512FMA: %d lines, %d VZEROUPPER in fma_amd64.s", lines, exits)
	}
}

var zeroHighZLine = regexp.MustCompile(`^\s*VPXORQ (Z(?:1[6-9]|2[0-9]|3[01])), (Z\d+), (Z\d+)\s*$`)
var useHighReg = regexp.MustCompile(`\b[XYZ](1[6-9]|2[0-9]|3[01])\b`)

// TestZMMMidAssemblyZeroesHighZ reads fma_amd64.s: each 512-bit middle pass
// uses Z16..Z31 and holds sixteen zeroing lines before every VZEROUPPER. It
// needs no AVX-512 and runs everywhere.
func TestZMMMidAssemblyZeroesHighZ(t *testing.T) {
	b, err := os.ReadFile("fma_amd64.s")
	if err != nil {
		t.Fatal(err)
	}
	blocks := map[string][]string{}
	var cur string
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "TEXT ") {
			cur = ""
			for _, k := range zmmMidHighZKernels {
				if strings.HasPrefix(l, "TEXT ·"+k.name+"(SB)") {
					cur = k.name
				}
			}
		}
		if cur != "" {
			blocks[cur] = append(blocks[cur], l)
		}
	}
	for _, k := range zmmMidHighZKernels {
		lines := blocks[k.name]
		if len(lines) == 0 {
			t.Errorf("%s: no TEXT block in fma_amd64.s", k.name)
			continue
		}
		uses, zeros, exits := 0, 0, 0
		for _, l := range lines {
			switch {
			case zeroHighZLine.MatchString(l):
				zeros++
			case useHighReg.MatchString(l):
				uses++
			}
			if strings.TrimSpace(l) == "VZEROUPPER" {
				exits++
			}
		}
		if exits == 0 {
			t.Errorf("%s has no VZEROUPPER", k.name)
		}
		if uses == 0 {
			t.Errorf("%s never uses Z16..Z31: the zeroing is untested for it", k.name)
		}
		if zeros != 16*exits {
			t.Errorf("%s: %d zeroing lines for %d VZEROUPPER, want %d", k.name, zeros, exits, 16*exits)
		}
	}
}
