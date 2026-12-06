//go:build gofft_cpusim

package kernels

import (
	"strings"
	"testing"
)

// TestSimulatedClassIsInForce asserts that the tables this process was built
// from are the requested class's: a run of the gate that silently simulated
// nothing would cover nothing it claims to.
func TestSimulatedClassIsInForce(t *testing.T) {
	if SimulatedClass == "" {
		t.Skip("GOFFT_CPUSIM unset: a plain run of the tagged binary")
	}
	want, ok := cpuClasses[SimulatedClass]
	if !ok {
		t.Fatalf("GOFFT_CPUSIM=%q is not a class", SimulatedClass)
	}
	if detectedCPU != want {
		t.Fatalf("detectedCPU = %+v, want class %s = %+v", detectedCPU, SimulatedClass, want)
	}
	if useAVX2 != want.AVX2 || IntelCPU != want.Intel || UseStockhamAVX512 != want.avx512() {
		t.Fatalf("class %s: useAVX2=%v IntelCPU=%v UseStockhamAVX512=%v do not follow detectedCPU", SimulatedClass, useAVX2, IntelCPU, UseStockhamAVX512)
	}
	if got, want := detectedDispatch, dispatchFor(want); got != want {
		t.Fatalf("detectedDispatch = %+v, want %+v", got, want)
	}
	switch SimulatedClass {
	case ClassZen4:
		if !AMDZen4 {
			t.Fatal("zen4 class: AMDZen4 false")
		}
	case ClassCascadeLake:
		if !IntelCascadeLake {
			t.Fatal("cascadelake class: IntelCascadeLake false")
		}
	}
}

func TestClassForMasksDownAndRefusesToInvent(t *testing.T) {
	full := cpuClasses[ClassZen4]
	for name := range cpuClasses {
		if _, err := classFor(name, full); err != nil {
			t.Errorf("class %s on a full AVX-512 host: %v", name, err)
		}
	}
	for _, c := range []struct {
		name string
		host cpuFeatures
		want string
	}{
		{ClassZen4, cpuFeatures{AVX2: true}, "AVX512F"},
		{ClassZen4, cpuFeatures{AVX2: true, AVX512F: true}, "AVX512DQ"},
		{ClassHaswell, cpuFeatures{}, "AVX2"},
		{"pentium", full, "unknown class"},
	} {
		_, err := classFor(c.name, c.host)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("classFor(%s, %+v) = %v, want an error naming %q", c.name, c.host, err, c.want)
		}
	}
}

func TestSimulateClassPassThroughAndPanic(t *testing.T) {
	host := cpuFeatures{AVX2: true, Signature: 7}
	if got := simulateClass("", host); got != host {
		t.Fatalf("empty class changed the host: %+v", got)
	}
	defer func() {
		if r := recover(); r == nil || !strings.Contains(r.(string), "GOFFT_CPUSIM") {
			t.Fatalf("recover() = %v, want a GOFFT_CPUSIM panic", r)
		}
	}()
	simulateClass(ClassZen4, host)
	t.Fatal("asking for AVX-512 of an AVX2 host did not panic")
}
