// Command ratio reads `go test -bench` output and prints, for every benchmark
// whose name ends in /impl=<A> or /impl=<B>, the median ns/op of each and the
// ratio B/A. Usage: ratio <file> <A> <B>.
package main

import (
	"bufio"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
)

var line = regexp.MustCompile(`^(\S+?)/impl=(\S+?)(?:-\d+)?\s+\d+\s+([0-9.]+) ns/op`)

func median(v []float64) float64 {
	sort.Float64s(v)
	return v[len(v)/2]
}

func main() {
	if len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: ratio <file> <A> <B>")
		os.Exit(2)
	}
	f, err := os.Open(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer f.Close()
	a, b := os.Args[2], os.Args[3]
	data := map[string]map[string][]float64{}
	var order []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		m := line.FindStringSubmatch(sc.Text())
		if m == nil {
			continue
		}
		v, _ := strconv.ParseFloat(m[3], 64)
		if data[m[1]] == nil {
			data[m[1]] = map[string][]float64{}
			order = append(order, m[1])
		}
		data[m[1]][m[2]] = append(data[m[1]][m[2]], v)
	}
	if len(order) == 0 {
		fmt.Fprintln(os.Stderr, "no benchmark lines matched")
		os.Exit(1)
	}
	for _, name := range order {
		x, y := data[name][a], data[name][b]
		if len(x) == 0 || len(y) == 0 {
			fmt.Printf("%-40s missing %s or %s\n", name, a, b)
			continue
		}
		ma, mb := median(x), median(y)
		fmt.Printf("%-40s %s %9.1f ns  %s %9.1f ns  ratio %.3f  (n=%d,%d)\n", name, a, ma, b, mb, mb/ma, len(x), len(y))
	}
}
