package kernels

// Experiment hook (branch exp/r15r20-zmm, never for main): switches the 512-bit
// radix-15 and radix-20 middle passes off and on, so that one process can time
// the same plan with and without them (v0.50.0's table has radix 10 and 12 only).

var zmm515Saved = [2]skPassFn{skPassZMMMid[15], skPassZMMMid[20]}

// SetZMM515 enables (true) or disables (false) the radix-15 and -20 512-bit passes.
func SetZMM515(on bool) {
	if on {
		skPassZMMMid[15], skPassZMMMid[20] = zmm515Saved[0], zmm515Saved[1]
		return
	}
	skPassZMMMid[15], skPassZMMMid[20] = nil, nil
}
