//go:build gofft_cpusim

package kernels

import (
	"errors"
	"fmt"
	"os"
)

// CPU-class simulation for the coverage gate. Every per-CPU table (fmaTable,
// the split tables, clFMATable, cascadeMin, ...) is built at init from
// hostCPU(), so a statement that only runs when the host is class X is covered
// only on a class X runner. Under this build tag the environment variable
// GOFFT_CPUSIM=<class> replaces the probed identity by that class's before any
// table is built, so one host runs the suite as each class it can emulate.
//
// What may be simulated. The capability flags (AVX2, AVX512F, AVX512DQ) are
// only ever MASKED DOWN: a class that needs a capability the host lacks is
// refused with a panic, because the asm would raise SIGILL. The identity fields
// (vendor, displayed family, CPUID signature) only tune the routing (see the
// field comments of cpuFeatures); the kernels they select run on any CPU with
// the capabilities, so they are set to the class's values.
//
// Unset or empty, the host is used as probed (a plain run of the tagged
// binary). An unknown class panics.

// Class names accepted by GOFFT_CPUSIM, in the order the CI matrix runs them.
const (
	ClassZen4        = "zen4"
	ClassCascadeLake = "cascadelake"
	ClassZen3        = "zen3"
	ClassHaswell     = "haswell"
	ClassGeneric     = "generic"
	// ClassGenericIntel is generic with the vendor: a GenuineIntel part without
	// AVX2, whose radix rule and cascade threshold still read IntelCPU. It needs
	// no host capability, so any x86-64 runner judges it.
	ClassGenericIntel = "generic-intel"
)

// cpuClasses are the simulated CPUs. The signatures are CPUID.1:EAX of a real
// part of the class: Ryzen 9 7950X (Zen 4, family 19h model 61h), Xeon Cascade
// Lake-SP stepping 7 (06_55_7, the only model/stepping cascadeLakeDefault
// accepts with 5 and 6), Ryzen 5950X (Zen 3, 19h model 21h), Core i7-4770
// (Haswell, 06_3C_3).
var cpuClasses = map[string]cpuFeatures{
	ClassZen4:        {AVX2: true, AVX512F: true, AVX512DQ: true, AMD: true, AMDFamily19: true, Signature: 0x00A60F12},
	ClassCascadeLake: {AVX2: true, AVX512F: true, AVX512DQ: true, Intel: true, Signature: 0x00050657},
	ClassZen3:        {AVX2: true, AMD: true, AMDFamily19: true, Signature: 0x00A20F10},
	ClassHaswell:     {AVX2: true, Intel: true, Signature: 0x000306C3},
	ClassGeneric:     {},

	ClassGenericIntel: {Intel: true},
}

// SimulatedClass is the GOFFT_CPUSIM class in force ("" when none).
var SimulatedClass = os.Getenv("GOFFT_CPUSIM")

// simulate returns the class's CPU after checking that the host can be masked
// down to it.
func simulate(host cpuFeatures) cpuFeatures { return simulateClass(SimulatedClass, host) }

// simulateClass is simulate with the class passed in, so a test can drive the
// "none" and the refusal paths whatever the process's own class is.
func simulateClass(name string, host cpuFeatures) cpuFeatures {
	if name == "" {
		return host
	}
	want, err := classFor(name, host)
	if err != nil {
		panic("kernels: GOFFT_CPUSIM: " + err.Error())
	}
	return want
}

// ErrHostLacks is wrapped by the error of a class the host cannot be masked
// down to, as opposed to a class name that does not exist.
var ErrHostLacks = errors.New("host lacks a capability the class needs")

// CanSimulate reports whether this host can run as the class: nil, an error
// wrapping ErrHostLacks, or an unknown-class error. The CI uses it (through
// internal/cpusimcheck) to skip a class loudly instead of panicking in init.
func CanSimulate(name string) error {
	_, err := classFor(name, probedCPU())
	return err
}

// classFor is simulate's pure core, tested on any host: the class's features,
// or an error when the host lacks a capability the class needs or the name is
// unknown.
func classFor(name string, host cpuFeatures) (cpuFeatures, error) {
	want, ok := cpuClasses[name]
	if !ok {
		return cpuFeatures{}, fmt.Errorf("unknown class %q (zen4, cascadelake, zen3, haswell, generic, generic-intel)", name)
	}
	for _, c := range [...]struct {
		name       string
		need, have bool
	}{
		{"AVX2", want.AVX2, host.AVX2},
		{"AVX512F", want.AVX512F, host.AVX512F},
		{"AVX512DQ", want.AVX512DQ, host.AVX512DQ},
	} {
		if c.need && !c.have {
			return cpuFeatures{}, fmt.Errorf("class %q needs %s, which this host lacks; masking only removes features, it never invents them: %w", name, c.name, ErrHostLacks)
		}
	}
	return want, nil
}
