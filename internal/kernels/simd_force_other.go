//go:build !amd64

package kernels

// ForceHostSIMD: off amd64 no class turns the kernels off, so there is nothing
// to force (see simd_force_amd64.go).
func ForceHostSIMD() (restore func(), ok bool) { return func() {}, true }
