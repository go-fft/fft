// Command cpusimjudge is the verdict of the CPU-class coverage gate (the
// cpusim-judged job of .github/workflows/ci.yml).
//
//	cpusimjudge <lanes-result> <dir> <class>...
//
// Every cpusim lane uploads one artifact named cpusim-<class>-<attempt>-<result>
// where result is "judged" (the suite ran as the class and covblocks --max 0
// passed) or "skipped" (the runner could not be masked down to the class). A
// skipped lane exits green, so GitHub's conclusion, which is all prwait and
// ghmerge read, says nothing about it: this command is the verdict. dir holds
// the downloaded artifacts, one directory each.
//
// Exit 0: every class was judged at least once. Exit 1: a lane failed (a
// coverage or test failure, reported as such), or a class was never judged
// ("not judged", a different message: re-run for another runner draw, except
// for the classes that need no host feature, which can only be a broken lane). Exit 2:
// usage or an unreadable dir.
package main

import (
	"fmt"
	"io"
	"os"
	"strings"
)

var osExit = os.Exit

func main() {
	osExit(run(os.Args[1:], os.ReadDir, os.Stdout, os.Stderr))
}

// avx512 lists the classes only an AVX-512 runner can judge: the message says
// what to do about those, a re-run for another draw.
var avx512 = map[string]bool{"zen4": true, "cascadelake": true}

// anyHost lists the classes that need no host capability (any x86-64 runner
// judges them): an unjudged one is a broken lane, never a bad draw.
var anyHost = map[string]bool{"generic": true, "generic-intel": true}

func run(args []string, readDir func(string) ([]os.DirEntry, error), stdout, stderr io.Writer) int {
	if len(args) < 3 {
		fmt.Fprintln(stderr, "usage: cpusimjudge <lanes-result> <dir> <class>...")
		return 2
	}
	// Padded, so the usage guard above is a check and not the only thing
	// standing between a short command line and an index panic.
	padded := append(args[:len(args):len(args)], "", "")
	lanes, dir, classes := padded[0], padded[1], args[min(2, len(args)):]
	if lanes != "success" {
		fmt.Fprintf(stderr, "::error::cpusim coverage FAILURE: the lanes concluded %q; a lane's suite or covblocks --max 0 failed, see its log (this is not a draw problem)\n", lanes)
		return 1
	}
	entries, err := readDir(dir)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	judged := map[string]int{}
	skipped := map[string]int{}
	for _, e := range entries {
		// cpusim-<class>-<attempt>-<result>
		n := strings.TrimPrefix(e.Name(), "cpusim-")
		i := strings.LastIndex(n, "-")
		if i < 0 {
			continue
		}
		rest, result := n[:i], n[i+1:]
		j := strings.LastIndex(rest, "-")
		if j < 0 {
			continue
		}
		switch class := rest[:j]; result {
		case "judged":
			judged[class]++
		case "skipped":
			skipped[class]++
		}
	}
	bad := 0
	for _, c := range classes {
		fmt.Fprintf(stdout, "%s: %d judged, %d skipped attempt(s)\n", c, judged[c], skipped[c])
		if judged[c] > 0 {
			continue
		}
		bad++
		switch {
		case avx512[c]:
			fmt.Fprintf(stderr, "::error::CPU class %s not judged: no AVX-512 runner drawn, re-run\n", c)
		case anyHost[c]:
			fmt.Fprintf(stderr, "::error::CPU class %s not judged: no lane reported a verdict (it needs no host feature, so this is not a draw problem: look at its lane)\n", c)
		default:
			fmt.Fprintf(stderr, "::error::CPU class %s not judged: no lane reported a verdict, re-run\n", c)
		}
	}
	if bad > 0 {
		return 1
	}
	return 0
}
