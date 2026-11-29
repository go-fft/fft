// Command sweeptab turns sweepdrv TSV ("key impl round ns") into a markdown
// table: medians, ratios, rounds. Usage: sweeptab run.tsv
package main

import (
	"bufio"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
)

func med(v []float64) float64 { s := slices.Clone(v); slices.Sort(s); return s[len(s)/2] }

func main() {
	f, err := os.Open(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	res := map[string]map[string][]float64{}
	var keys []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		if len(p) != 4 || strings.HasPrefix(p[0], "#") {
			continue
		}
		v, _ := strconv.ParseFloat(p[3], 64)
		if res[p[0]] == nil {
			res[p[0]] = map[string][]float64{}
			keys = append(keys, p[0])
		}
		res[p[0]][p[1]] = append(res[p[0]][p[1]], v)
	}
	fmt.Println("| n | kind | go ns | FFTW-avx2 ns | FFTW-avx512 ns | go/avx2 | go/avx512 | rounds |")
	fmt.Println("|---|---|---|---|---|---|---|---|")
	for _, k := range keys {
		kind, n, _ := strings.Cut(k, ":")
		g, a2, a5 := med(res[k]["go"]), med(res[k]["a2"]), med(res[k]["a5"])
		fmt.Printf("| %s | %s | %.1f | %.1f | %.1f | %.3f | %.3f | %d |\n", n, kind, g, a2, a5, g/a2, g/a5, len(res[k]["go"]))
	}
}
