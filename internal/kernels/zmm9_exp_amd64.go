package kernels

// Experiment hook (branch exp/r6r9-zmm, never for main): switches the 512-bit
// radix-9 middle pass off and on, so one process can time the same plan with
// and without it.

var zmm9Saved = skPassZMMMid[9]

// SetZMM9 enables (true) or disables (false) the radix-9 512-bit pass.
func SetZMM9(on bool) {
	if on {
		skPassZMMMid[9] = zmm9Saved
		return
	}
	skPassZMMMid[9] = nil
}
