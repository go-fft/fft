package fft

import "github.com/go-fft/fft/internal/kernels"

// fmaSplitDefault: every amd64 split kernel has an FMA twin (fmasplit*.s).
func fmaSplitDefault() bool { return true }

// znFMABind is the frame plans' binder for an FMA plan: the FMA twins of the
// kernels of the stages that fuse (skStage.fma), the default kernels of the
// others (kernels.ZnPlanForWideFMA's per-pass flags).
func znFMABind(st []skStage) znBinder {
	f := make([]bool, len(st))
	for i := range st {
		f[i] = st[i].fma
	}
	return func(r []int, mode []uint8, tw0, tw0c, tw1, tw1c []complex128, wide bool) *kernels.ZnPlan {
		return kernels.ZnPlanForWideFMA(r, mode, tw0, tw0c, tw1, tw1c, wide, f)
	}
}

// fmaTableDefault is fmaTableAMD64 for this machine.
func fmaTableDefault() map[int]fmaChoice {
	t := zen4FMATable(fmaTableAMD64(kernels.UseStockhamSplit512, kernels.UseStockhamSplit && !kernels.IntelCPU), kernels.AMDZen4)
	return zen4Zmm512FMATable(t, kernels.AMDZen4 && kernels.UseStockhamAVX512)
}

// zen4Zmm512FMATable adds to t, on a Zen 4 with AVX-512 (the gate of
// kernels' zmmMidKernel), complex 1440 as 12·10·12 with every pass fused: a
// radix-12 and a radix-10 pass (radix 15 and 20 for 1080 and 1920, below) where the 512-bit middle kernels serve them
// (twiddled, ido >= 4), the last pass staying 256 bits wide. comp2Factors,
// tuned before that route existed, ends 1440 with 3·3·8·20, none of whose
// passes is eligible. Measured on a Ryzen 9 7950X, one pinned core, fifteen
// interleaved rotated rounds, FMA plans: 1.163x forward, 1.167x inverse, every
// round ahead. Only the FMA plan changes: the Exact and NoFMA plans (and the
// complex half of an RFFT of 2880 points under them) keep skFactorize's
// factorization and so their bits. Every ordered factorization of 1080, 1920
// and 2160 gained at most 4.0 % with the radix-10/12 kernels alone; with the
// radix-15 and radix-20 512-bit passes (skPass15AVX512FMA, skPass20AVX512FMA)
// 1080 takes 15·3·3·8 (1.060x forward, 1.062x inverse) and 1920 takes
// 12·20·8 (1.060x, 1.054x), same method; 2160 keeps 15·12·12, which the
// radix-15 pass speeds up by itself (1.103x). With the 512-bit radix-6 pass
// (skPass6AVX512FMA) 1080 takes 15·6·12: its two 256-bit radix-3 passes, 217
// and 222 ns of the plan's 1124, become one 512-bit pass of 254 ns, and the
// last pass a radix-12 one (317 ns against radix 8's 235): 1.112x forward and
// 1.108x inverse over 15·3·3·8, same method, 0.92x FFTW 3.3.10's AVX-512 build
// in the same session (6·15·12 gave 1.080x). A nil t becomes a table of these
// entries alone.
func zen4Zmm512FMATable(t map[int]fmaChoice, on bool) map[int]fmaChoice {
	if !on {
		return t
	}
	if t == nil {
		t = map[int]fmaChoice{}
	}
	t[1440] = fmaChoice{factors: []int{12, 10, 12}, fuse: fmaAll}
	t[1080] = fmaChoice{factors: []int{15, 6, 12}, fuse: fmaAll}
	t[1920] = fmaChoice{factors: []int{12, 20, 8}, fuse: fmaAll}
	// 1296 = 6·6·3·12: comp2Factors' 3·3·3·4·12 has no pass a 512-bit kernel
	// serves. Two 512-bit radix-6 passes replace the first three 256-bit
	// radix-3 passes; the radix-3 pass that is left and the last radix-12
	// pass stay 256 bits wide. The measurements are in docs/perf-history.md.
	t[1296] = fmaChoice{factors: []int{6, 6, 3, 12}, fuse: fmaAll}
	return t
}

// zen4FMATable is znFMATable's table on a Zen 4: complex 1024 takes the
// two-pass radix-32 plan (32·32, r32fma_amd64.s). Measured on a Ryzen 9 7950X,
// one pinned core, fifteen rotated rounds (#121): 903 ns against 913 for the
// FMA plan of the default factorization (8·8·16) and 959 unfused; 512 stays 8·8·8
// (353 ns against 418 for 32·16, 437 for 16·32, 366 for 4·8·16) in this table, and where the fused 16x32 kernel
// is on the plan runs that instead (fused512.go: 307 ns). 2048 takes
// 32·8·8 on the 512-bit split route (zen4Split512FMALengths): 2518 ns against
// 2494 for 8·8·8·4 before, 2215 with the route. Off that route a radix-32 first pass
// has no interleaved kernel, runs in Go and is 4.8 times slower, which is why
// it was first rejected. Zen 3 measured radix 32 slower (0.96 times) and keeps
// znFMATable.
func zen4FMATable(t map[int]fmaChoice, zen4 bool) map[int]fmaChoice {
	if !zen4 || t == nil {
		return t
	}
	t[1024] = fmaChoice{factors: []int{32, 32}, fuse: fmaAll}
	t[2048] = fmaChoice{factors: []int{32, 8, 8}, fuse: fmaAll}
	return t
}

// fmaTableAMD64 is fmaTable: Cascade Lake's (cl, the 512-bit split layout)
// or Zen 3's (zn, the 256-bit split layout on AMD), measured in Round 42;
// nil elsewhere (Haswell was not measured: its FMA plans fuse every pass
// of skFactorize's factorization, Round 41's plans).
func fmaTableAMD64(cl, zn bool) map[int]fmaChoice {
	switch {
	case cl:
		return clFMATable()
	case zn:
		return znFMATable()
	}
	return nil
}

// clFMATable is Cascade Lake's (Round 42, one pinned core, nine rotated
// rounds at four heap placements; default time ÷ FMA time):
//   - 1024 takes 32·32, two passes where the default plan takes four
//     (8·4·4·8): 1.24 (1.22–1.26), against 1.01–1.02 for Round 41's plan;
//   - 2048 takes 32·8·8 with the last pass unfused: 1.07, against 0.98;
//   - 4096 to 16384 fuse nothing: every pass of their 512-bit split plans
//     ran slower fused (whole transforms 0.97–0.99, every mask of fused
//     passes below 1.00 at 4096 and 8192);
//   - 65536 leaves its final pass unfused (1.052 against 1.045).
//
// Every other length fuses every pass of its default factorization.
func clFMATable() map[int]fmaChoice {
	return map[int]fmaChoice{
		1024:    {factors: []int{32, 32}, fuse: fmaAll},
		2048:    {factors: []int{32, 8, 8}, fuse: 0b011},
		4096:    {fuse: 0},
		8192:    {fuse: 0},
		16384:   {fuse: 0},
		1 << 16: {fuse: 0b011111},
	}
}

// znFMATable is Zen 3's (Round 42, one pinned core, fifteen rotated rounds
// at eight heap placements): RFFT 256, whose half transform is 128 = 8·16
// on the frame kernels, ran 0.956× as fast with both passes fused and 0.997×
// with the final radix-16 pass unfused (complex 128: 1.030 and 1.016), so
// 128 leaves its final pass unfused. Radix 32 did not pay on this CPU
// (complex 1024 as 32·32 0.96× Round 41's FMA plan, 32·4·8 0.98×; 2048 as
// 32·8·8 0.87–0.90×; 256 as 32·8 0.72×), so no length takes it. Every
// other length fuses every pass, which ran at least as fast as the default
// plan on every row timed.
func znFMATable() map[int]fmaChoice {
	return map[int]fmaChoice{
		128: {fuse: 0b01},
	}
}
