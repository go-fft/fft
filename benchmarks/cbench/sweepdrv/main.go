// Command sweepdrv runs the go-fft vs FFTW sweep: every case in a fresh
// process, pinned with taskset, interleaved over rounds with the order of the
// three implementations rotated each round.
//
//	sweepdrv -go gosweep -fftw2 fftw_sweep_avx2 -fftw5 fftw_sweep_avx512 \
//	         -core 5 -rounds 10 -ms 300 [-only c2c:1080,spec:16384] [-order go,a2,a5]
//
// Output: TSV "key impl round ns" on stdout, load notes on stderr, then a
// per-key median summary on stdout prefixed with "#".
package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
)

type impl struct{ name, bin string }

func load1() string {
	b, _ := os.ReadFile("/proc/loadavg")
	return strings.Fields(string(b))[0]
}

// caseKeys returns the -only list, or the whole sweep when it is empty.
func caseKeys(only string) []string {
	if only != "" {
		return strings.Split(only, ",")
	}
	var keys []string
	for _, n := range []int{64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
		1000, 1080, 1296, 1440, 1920, 2160, 3000, 6000, 10000, 47, 1009, 10007} {
		keys = append(keys, fmt.Sprintf("c2c:%d", n))
	}
	return append(keys, "r2c:1125", "r2c:2160", "r2c:4096", "r2cone:1125", "2d:256", "spec:16384",
		"c2c32:1000", "c2c32:1080", "c2c32:6000")
}

// runPinned runs bin under taskset and parses its ns/op; -1 when it fails.
func runPinned(core string, bin string, args ...string) float64 {
	cmd := exec.Command("taskset", append([]string{"-c", core, bin}, args...)...)
	out, err := cmd.Output()
	if err != nil {
		fmt.Fprintf(os.Stderr, "FAIL %s %v: %v\n", bin, args, err)
		return -1
	}
	v, _ := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	return v
}

func main() {
	goBin := flag.String("go", "", "gosweep binary")
	f2 := flag.String("fftw2", "", "fftw_sweep avx2 binary")
	f5 := flag.String("fftw5", "", "fftw_sweep avx512 binary")
	f2f := flag.String("fftw2f", "", "fftw_sweep float avx2 binary (kind c2c32)")
	f5f := flag.String("fftw5f", "", "fftw_sweep float avx512 binary (kind c2c32)")
	core := flag.String("core", "5", "cpu list for taskset")
	rounds := flag.Int("rounds", 10, "rounds")
	ms := flag.String("ms", "300", "ms per sample")
	only := flag.String("only", "", "comma list kind:n (default: all)")
	wisdir := flag.String("wis", "", "wisdom directory")
	flag.Parse()

	keys := caseKeys(*only)
	res := map[string]map[string][]float64{}
	run := runPinned
	for r := 0; r < *rounds; r++ {
		fmt.Fprintf(os.Stderr, "round %d start load %s\n", r, load1())
		for _, k := range keys {
			kind, n, _ := strings.Cut(k, ":")
			impls := []impl{{"go", *goBin}, {"a2", *f2}, {"a5", *f5}}
			fk := kind
			if kind == "c2c32" {
				impls[1].bin, impls[2].bin = *f2f, *f5f
				fk = "c2c"
			}
			if kind == "r2cone" {
				fk = "r2c"
			}
			if r > 0 {
				// rotate order each round
				rot := r % 3
				impls = append(impls[rot:], impls[:rot]...)
			}
			for _, im := range impls {
				var v float64
				if im.name == "go" {
					v = run(*core, im.bin, kind, n, *ms)
				} else {
					if *wisdir != "" {
						os.Setenv("WIS", fmt.Sprintf("%s/%s-%s-%s", *wisdir, im.name, kind, n))
					}
					v = run(*core, im.bin, fk, n, *ms)
				}
				if res[k] == nil {
					res[k] = map[string][]float64{}
				}
				res[k][im.name] = append(res[k][im.name], v)
				fmt.Printf("%s\t%s\t%d\t%.1f\n", k, im.name, r, v)
			}
		}
	}
	for _, k := range keys {
		fmt.Printf("# %s", k)
		for _, name := range []string{"go", "a2", "a5"} {
			s := slices.Clone(res[k][name])
			slices.Sort(s)
			fmt.Printf("\t%s=%.1f", name, s[len(s)/2])
		}
		fmt.Println()
	}
}
