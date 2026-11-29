//go:build linux && amd64

package fft

// Measurement-only (branch exp/fftw-plans). A slice whose pages are ALL the
// same physical page: L1 is physically tagged, so a kernel that streams n
// points through it touches only 4 KB of cache while running the very same
// instructions, strides and loop counts. This is the "small L1-resident
// dummy" of the twiddle-traffic test without changing the pass.

import (
	"fmt"
	"os"
	"runtime"
	"sort"
	"syscall"
	"testing"
	"time"
	"unsafe"
)

type aliasMap struct{ mem []byte }

// fwAlias returns a []complex128 of n points backed by ONE physical page,
// the first page holding a copy of the first 4 KB of init (if any).
func fwAlias(t *testing.T, n int, init []complex128) []complex128 {
	t.Helper()
	size := n * 16
	pages := (size + 4095) / 4096
	f, err := os.CreateTemp("/dev/shm", "fwalias")
	if err != nil {
		t.Fatal(err)
	}
	os.Remove(f.Name())
	if err := f.Truncate(4096); err != nil {
		t.Fatal(err)
	}
	region, err := syscall.Mmap(-1, 0, pages*4096, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		t.Fatal(err)
	}
	base := uintptr(unsafe.Pointer(&region[0]))
	for p := 0; p < pages; p++ {
		a, _, e := syscall.Syscall6(syscall.SYS_MMAP, base+uintptr(p)*4096, 4096,
			syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED|syscall.MAP_FIXED, f.Fd(), 0)
		if e != 0 || a != base+uintptr(p)*4096 {
			t.Fatalf("mmap fixed: %v", e)
		}
	}
	s := unsafe.Slice((*complex128)(unsafe.Pointer(&region[0])), n)
	for i := 0; i < 256 && i < len(init) && i < n; i++ {
		s[i] = init[i]
	}
	return s
}

// alignedAt returns n points whose first byte is at offset off (mod 4096).
func alignedAt(n int, off uintptr) []complex128 {
	raw := make([]complex128, n+512)
	a := uintptr(unsafe.Pointer(&raw[0]))
	shift := int((4096-a%4096+off)%4096) / 16
	return raw[shift : shift+n]
}

// TestFWPlace times pass 0 with dst at every 256-byte offset (mod 4 KB) from
// the source, the source 4 KB aligned: how much the placement of dst moves it.
func TestFWPlace(t *testing.T) {
	if os.Getenv("FW_PLACE") == "" {
		t.Skip("FW_PLACE not set")
	}
	runtime.LockOSThread()
	for _, n := range []int{1080, 1440, 1920, 2160} {
		base := NewPlan(n).sk.stages[0]
		in := alignedAt(n, 0)
		for i := range in {
			in[i] = complex(float64(i%13)*0.1-0.6, float64(i%11)*0.1-0.5)
		}
		offs := []uintptr{}
		for o := uintptr(0); o < 4096; o += 256 {
			offs = append(offs, o)
		}
		outs := make([][]complex128, len(offs))
		for i, o := range offs {
			outs[i] = alignedAt(n, o)
		}
		res := make([][]float64, len(offs))
		for rd := 0; rd < 9; rd++ {
			for k := range offs {
				i := (k + rd*5) % len(offs)
				it := 20000
				for j := 0; j < it/10; j++ {
					base.pass(outs[i], in, false)
				}
				t0 := time.Now()
				for j := 0; j < it; j++ {
					base.pass(outs[i], in, false)
				}
				res[i] = append(res[i], float64(time.Since(t0).Nanoseconds())/float64(it)/float64(n))
			}
		}
		lo, hi := 1e9, 0.0
		for i := range offs {
			s := append([]float64{}, res[i]...)
			sort.Float64s(s)
			m := s[len(s)/2]
			if m < lo {
				lo = m
			}
			if m > hi {
				hi = m
			}
			fmt.Printf("FWPLACE n=%d r=%d dstoff=%4d median %.4f ns/pt\n", n, base.r, offs[i], m)
		}
		fmt.Printf("FWPLACE n=%d r=%d SPREAD min %.4f max %.4f ratio %.3f\n", n, base.r, lo, hi, hi/lo)
	}
}

func TestFWAlias(t *testing.T) {
	if os.Getenv("FW_ALIAS") == "" {
		t.Skip("FW_ALIAS not set")
	}
	runtime.LockOSThread()
	for _, n := range []int{1080, 1440, 1920, 2160} {
		base := NewPlan(n).sk.stages[0]
		tab := base.twX
		in := make([]complex128, n)
		for i := range in {
			in[i] = complex(float64(i%13)*0.1-0.6, float64(i%11)*0.1-0.5)
		}
		out := make([]complex128, n)
		ain := fwAlias(t, n, in)
		aout := fwAlias(t, n, nil)
		atab := fwAlias(t, len(tab), tab)
		type v struct {
			name        string
			in, out, tw []complex128
		}
		vs := []v{
			{"real", in, out, tab},
			{"tw1page", in, out, atab},
			{"data1page", ain, aout, tab},
			{"all1page", ain, aout, atab},
		}
		res := make([][]float64, len(vs))
		for rd := 0; rd < 15; rd++ {
			for k := range vs {
				i := (k + rd) % len(vs)
				st := base
				st.twX = vs[i].tw
				it := 40000
				for j := 0; j < it/10; j++ {
					st.pass(vs[i].out, vs[i].in, false)
				}
				t0 := time.Now()
				for j := 0; j < it; j++ {
					st.pass(vs[i].out, vs[i].in, false)
				}
				res[i] = append(res[i], float64(time.Since(t0).Nanoseconds())/float64(it)/float64(n))
			}
		}
		var ref float64
		for i, x := range vs {
			s := append([]float64{}, res[i]...)
			sort.Float64s(s)
			m := s[len(s)/2]
			if i == 0 {
				ref = m
			}
			fmt.Printf("FWALIAS n=%d r=%d ido=%d split=%d twBytes=%d %-10s median %.4f ns/pt (min %.4f) ratio %.3f\n", n, base.r, base.ido, base.split, len(tab)*16, x.name, m, s[0], m/ref)
		}
	}
}
