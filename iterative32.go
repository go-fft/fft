package fft

import "sync"

// The in-place power-of-two complex64 transform for the targets with no
// float32 pass kernel (it32Default: 386 and 32-bit ARM), from 2 to 65,536
// points (it32MaxN).
//
// The Stockham passes keep two buffers and the twiddles of r-1 streams live,
// and their inner loops walk up to 23 slices (radix 8: r inputs, r outputs,
// r-1 twiddles). On a register-poor target with no float32 kernel (386 has
// eight XMM and seven general registers and no register ABI) the passes
// spill, and from a few thousand points the ping-pong between dst and the
// scratch buffer no longer fits the first-level cache: a plain in-place
// radix-2 transform beat them there. This transform is that shape, made
// cheaper:
//
//   - The bit-reversal permutation is folded into the first pass. Output block
//     i of the first pass reads its lead points (4, or 8 for an odd exponent)
//     straight from src at rev(i) + r·n/lead and writes their DFT to
//     dst[lead·i:], so the permutation costs no pass of its own. When dst
//     aliases src, src is first copied to a scratch buffer.
//   - Every later pass is a radix-4 decimation-in-time pass in place over dst:
//     four slices and one twiddle stream (the three twiddles of a point stored
//     together), the products spelled out in float32 (f32Mul).
//
// Every twiddle is taken from the float64 root table and rounded once, as the
// Stockham plans' are. The inverse runs the forward butterflies with conjugate
// twiddles and, in the first pass, its inputs r and lead-r exchanged.

// it32Tw is the three twiddles of one point of a radix-4 pass, in the order its
// blocks 1, 2 and 3 use them: w^2k, w^k, w^3k (w = exp(∓2πi/4q)).
type it32Tw [3]complex64

// it32Pass is one radix-4 pass: blocks of 4q points, q points per quarter.
type it32Pass struct {
	q        int
	fwd, inv []it32Tw // q entries each
}

// it32Opts are the per-architecture choices (it32DefaultOpts, in the route
// files).
type it32Opts struct {
	phased bool // the phased radix-4 pass (it32Radix4FwdPh) instead of the plain one
}

// itPlan32 is the in-place power-of-two plan of n >= 2 points.
type itPlan32 struct {
	n, lead int
	rev     []int32 // rev[i] = the bit reversal of i over log2(n/lead) bits
	passes  []it32Pass
	phased  bool
	scratch sync.Pool
}

// it32MaxN is the largest length that takes this transform; larger powers of
// two keep the passes. From 131,072 to 1,048,576 points it took 3 to 11 % more
// time than the passes on 32-bit ARM, and on 386 it was level with them up to
// 524,288 and took 32 to 42 % more at 1,048,576.
const it32MaxN = 1 << 16

// it32Enabled is whether public complex64 plans of a power of two up to
// it32MaxN take this transform (it32Default, per architecture); a variable so
// the tests can run the route where it is off.
var it32Enabled = it32Default()

// it32Route reports whether a public Plan32 of n points takes this transform.
func it32Route(n int) bool {
	return it32Enabled && n >= 2 && n <= it32MaxN && n&(n-1) == 0
}

// newITPlan32 builds the plan for n, a power of two >= 2, with the
// architecture's choices (the route stops at it32MaxN; the plan itself has no
// bound).
func newITPlan32(n int) *itPlan32 { return newITPlan32Opts(n, it32DefaultOpts) }

func newITPlan32Opts(n int, o it32Opts) *itPlan32 {
	e := 0
	for 1<<e < n {
		e++
	}
	lead := 4
	if e%2 == 1 {
		lead = min(8, n)
	}
	p := &itPlan32{n: n, lead: lead, phased: o.phased}
	m, bits := n/lead, e
	for l := lead; l > 1; l >>= 1 {
		bits--
	}
	p.rev = make([]int32, m)
	for i := range p.rev {
		r := 0
		for b := 0; b < bits; b++ {
			r |= (i >> b & 1) << (bits - 1 - b)
		}
		p.rev[i] = int32(r)
	}
	root := twiddleTable(n)
	for q := lead; q < n; q *= 4 {
		st := it32Pass{q: q, fwd: make([]it32Tw, q), inv: make([]it32Tw, q)}
		step := n / (4 * q)
		for k := 0; k < q; k++ {
			for j, mult := range [3]int{2, 1, 3} {
				w := root[mult*k*step]
				st.fwd[k][j] = complex64(w)
				st.inv[k][j] = complex64(complexConj(w))
			}
		}
		p.passes = append(p.passes, st)
	}
	p.scratch.New = func() any { b := make([]complex64, n); return &b }
	return p
}

// transform writes the unnormalized DFT of src into dst (conjugate roots when
// inverse). dst may alias src.
func (p *itPlan32) transform(dst, src []complex64, inverse bool) {
	n := p.n
	dst, src = dst[:n], src[:n]
	if &dst[0] == &src[0] {
		bp := p.scratch.Get().(*[]complex64)
		defer p.scratch.Put(bp)
		src = (*bp)[:n]
		copy(src, dst)
	}
	p.first(dst, src, p.rev, inverse)
	for _, st := range p.passes {
		switch {
		case inverse && p.phased:
			it32Radix4InvPh(dst, st.q, st.inv)
		case inverse:
			it32Radix4Inv(dst, st.q, st.inv)
		case p.phased:
			it32Radix4FwdPh(dst, st.q, st.fwd)
		default:
			it32Radix4Fwd(dst, st.q, st.fwd)
		}
	}
}

// first runs the lead-point first pass into out, reading the points of
// src that rev names.
func (p *itPlan32) first(out, src []complex64, rev []int32, inverse bool) {
	switch p.lead {
	case 2:
		it32First2(out, src, rev, p.n/2)
	case 4:
		it32First4(out, src, rev, p.n/4, inverse)
	default:
		it32First8(out, src, rev, p.n/8, inverse)
	}
}

// it32First2: out[2i], out[2i+1] = the 2-point DFT of src[b], src[b+m], b =
// rev[i]; the same either way.
func it32First2(out, src []complex64, rev []int32, m int) {
	out = out[:2*len(rev)]
	for i, r := range rev {
		b := int(r)
		x0, x1 := src[b], src[b+m]
		out[2*i] = x0 + x1
		out[2*i+1] = x0 - x1
	}
}

// it32First4: out[4i:4i+4] = the 4-point DFT of src[b+r·m], r = 0..3, b =
// rev[i]. The inverse exchanges inputs 1 and 3.
func it32First4(out, src []complex64, rev []int32, m int, inverse bool) {
	o1, o3 := m, 3*m
	if inverse {
		o1, o3 = o3, o1
	}
	o2 := 2 * m
	out = out[:4*len(rev)]
	for i, r := range rev {
		b := int(r)
		x0, x1, x2, x3 := src[b], src[b+o1], src[b+o2], src[b+o3]
		t0, t1 := x0+x2, x0-x2
		t2, t3 := x1+x3, x1-x3
		y := out[4*i : 4*i+4]
		y[0] = t0 + t2
		y[2] = t0 - t2
		y[1] = complex(real(t1)+imag(t3), imag(t1)-real(t3)) // t1 - i·t3
		y[3] = complex(real(t1)-imag(t3), imag(t1)+real(t3))
	}
}

// it32First8: out[8i:8i+8] = the 8-point DFT of src[b+r·m], r = 0..7, b =
// rev[i] (f32Bfly8 with s = -1). The inverse exchanges inputs r and 8-r.
func it32First8(out, src []complex64, rev []int32, m int, inverse bool) {
	o1, o2, o3, o5, o6, o7 := m, 2*m, 3*m, 5*m, 6*m, 7*m
	if inverse {
		o1, o2, o3, o5, o6, o7 = o7, o6, o5, o3, o2, o1
	}
	o4 := 4 * m
	out = out[:8*len(rev)]
	for i, r := range rev {
		b := int(r)
		x1, x5 := src[b+o1], src[b+o5]
		x3, x7 := src[b+o3], src[b+o7]
		a1, a5 := x1+x5, x1-x5
		a3, a7 := x3+x7, x3-x7
		a1, a3 = a1+a3, a1-a3
		a3 = complex(imag(a3), -real(a3))
		a7 = complex(imag(a7), -real(a7))
		a5, a7 = a5+a7, a5-a7
		a5 = complex(hsqt2*(real(a5)+imag(a5)), hsqt2*(imag(a5)-real(a5)))
		a7 = complex(hsqt2*(imag(a7)-real(a7)), hsqt2*(-real(a7)-imag(a7)))
		x0, x4 := src[b], src[b+o4]
		x2, x6 := src[b+o2], src[b+o6]
		a0, a4 := x0+x4, x0-x4
		a2, a6 := x2+x6, x2-x6
		a0, a2 = a0+a2, a0-a2
		a6 = complex(imag(a6), -real(a6))
		a4, a6 = a4+a6, a4-a6
		y := out[8*i : 8*i+8]
		y[0], y[4] = a0+a1, a0-a1
		y[2], y[6] = a2+a3, a2-a3
		y[1], y[5] = a4+a5, a4-a5
		y[3], y[7] = a6+a7, a6-a7
	}
}

// it32Radix4Fwd runs a forward radix-4 decimation-in-time pass in place over x:
// in each block of 4q points the four quarters hold the q-point DFTs of the
// points ≡ 0, 2, 1, 3 mod 4 (bit-reversed order), and become the four quarters
// of the block's DFT.
func it32Radix4Fwd(x []complex64, q int, tw []it32Tw) {
	tw = tw[:q]
	for j := 0; j+4*q <= len(x); j += 4 * q {
		x0 := x[j : j+q]
		x1 := x[j+q : j+2*q]
		x2 := x[j+2*q : j+3*q]
		x3 := x[j+3*q : j+4*q]
		x1, x2, x3 = x1[:len(x0)], x2[:len(x0)], x3[:len(x0)]
		t := tw[:len(x0)]
		for k := range x0 {
			w := &t[k]
			a := x0[k]
			b := f32Mul(x1[k], w[0])
			c := f32Mul(x2[k], w[1])
			d := f32Mul(x3[k], w[2])
			t0, t1 := a+b, a-b
			t2, t3 := c+d, c-d
			x0[k] = t0 + t2
			x2[k] = t0 - t2
			x1[k] = complex(real(t1)+imag(t3), imag(t1)-real(t3)) // t1 - i·t3
			x3[k] = complex(real(t1)-imag(t3), imag(t1)+real(t3))
		}
	}
}

// it32Radix4Inv is it32Radix4Fwd for the inverse: conjugate twiddles, ±i
// exchanged.
func it32Radix4Inv(x []complex64, q int, tw []it32Tw) {
	tw = tw[:q]
	for j := 0; j+4*q <= len(x); j += 4 * q {
		x0 := x[j : j+q]
		x1 := x[j+q : j+2*q]
		x2 := x[j+2*q : j+3*q]
		x3 := x[j+3*q : j+4*q]
		x1, x2, x3 = x1[:len(x0)], x2[:len(x0)], x3[:len(x0)]
		t := tw[:len(x0)]
		for k := range x0 {
			w := &t[k]
			a := x0[k]
			b := f32Mul(x1[k], w[0])
			c := f32Mul(x2[k], w[1])
			d := f32Mul(x3[k], w[2])
			t0, t1 := a+b, a-b
			t2, t3 := c+d, c-d
			x0[k] = t0 + t2
			x2[k] = t0 - t2
			x1[k] = complex(real(t1)-imag(t3), imag(t1)+real(t3)) // t1 + i·t3
			x3[k] = complex(real(t1)+imag(t3), imag(t1)-real(t3))
		}
	}
}

// it32Radix4FwdPh is it32Radix4Fwd phased: c', d' first, their sum and
// difference parked in x2 and x3, then a, b' and the outputs. The stores order
// the loads, so gc keeps fewer floats live at once: on 386 the inner loop's
// spills and reloads drop from 36 to 17 per iteration (four points). The
// results are the same bits (TestIT32PhasedIsPlain).
func it32Radix4FwdPh(x []complex64, q int, tw []it32Tw) {
	tw = tw[:q]
	for j := 0; j+4*q <= len(x); j += 4 * q {
		x0 := x[j : j+q]
		x1 := x[j+q : j+2*q]
		x2 := x[j+2*q : j+3*q]
		x3 := x[j+3*q : j+4*q]
		x1, x2, x3 = x1[:len(x0)], x2[:len(x0)], x3[:len(x0)]
		t := tw[:len(x0)]
		for k := range x0 {
			w := &t[k]
			c := f32Mul(x2[k], w[1])
			d := f32Mul(x3[k], w[2])
			x2[k] = c + d
			x3[k] = c - d
			a := x0[k]
			b := f32Mul(x1[k], w[0])
			t0, t1 := a+b, a-b
			t2 := x2[k]
			x0[k] = t0 + t2
			x2[k] = t0 - t2
			t3 := x3[k]
			x1[k] = complex(real(t1)+imag(t3), imag(t1)-real(t3))
			x3[k] = complex(real(t1)-imag(t3), imag(t1)+real(t3))
		}
	}
}

// it32Radix4InvPh is it32Radix4FwdPh for the inverse.
func it32Radix4InvPh(x []complex64, q int, tw []it32Tw) {
	tw = tw[:q]
	for j := 0; j+4*q <= len(x); j += 4 * q {
		x0 := x[j : j+q]
		x1 := x[j+q : j+2*q]
		x2 := x[j+2*q : j+3*q]
		x3 := x[j+3*q : j+4*q]
		x1, x2, x3 = x1[:len(x0)], x2[:len(x0)], x3[:len(x0)]
		t := tw[:len(x0)]
		for k := range x0 {
			w := &t[k]
			c := f32Mul(x2[k], w[1])
			d := f32Mul(x3[k], w[2])
			x2[k] = c + d
			x3[k] = c - d
			a := x0[k]
			b := f32Mul(x1[k], w[0])
			t0, t1 := a+b, a-b
			t2 := x2[k]
			x0[k] = t0 + t2
			x2[k] = t0 - t2
			t3 := x3[k]
			x1[k] = complex(real(t1)-imag(t3), imag(t1)+real(t3))
			x3[k] = complex(real(t1)+imag(t3), imag(t1)-real(t3))
		}
	}
}
