//go:build gofft_cpusim && amd64

// Command cpusimcheck tells the CI whether this host can run the suite as a
// simulated CPU class (GOFFT_CPUSIM, internal/kernels/cpusim_amd64.go).
//
//	cpusimcheck <class>
//
// Exit 0: the host can be masked down to the class. Exit 3: it cannot (it lacks
// AVX2 or AVX-512 the class needs); a "::notice::" line names the class and
// the missing capability, so a skipped lane is never silent. Exit 2: usage or
// an unknown class, which fails the job.
package main

import (
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/go-fft/fft/internal/kernels"
)

var osExit = os.Exit

func main() { osExit(run(os.Args[1:], kernels.CanSimulate, os.Stdout, os.Stderr)) }

// run takes the host probe as a parameter so the test drives every outcome
// whatever CPU it runs on: the gate must not need a host to lack AVX-512 to
// cover the skip branch.
func run(args []string, can func(string) error, stdout, stderr io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(stderr, "usage: cpusimcheck <class>")
		return 2
	}
	err := can(args[0])
	switch {
	case err == nil:
		fmt.Fprintf(stdout, "class %s: this host can simulate it\n", args[0])
		return 0
	case errors.Is(err, kernels.ErrHostLacks):
		fmt.Fprintf(stdout, "::notice::CPU class %s SKIPPED on this runner: %v\n", args[0], err)
		return 3
	default:
		fmt.Fprintln(stderr, err)
		return 2
	}
}
