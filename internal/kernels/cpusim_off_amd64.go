//go:build !gofft_cpusim

package kernels

// simulate is the identity in a shipped build: the CPU-class simulation of
// cpusim_amd64.go exists only under the gofft_cpusim build tag.
func simulate(c cpuFeatures) cpuFeatures { return c }
