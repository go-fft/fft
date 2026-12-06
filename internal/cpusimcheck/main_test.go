//go:build gofft_cpusim && amd64

package main

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/go-fft/fft/internal/kernels"
)

func TestRun(t *testing.T) {
	for _, c := range []struct {
		name       string
		args       []string
		can        error
		rc         int
		out, errw  string
		wantNoOut  bool
		wantNoErrw bool
	}{
		{name: "no argument", rc: 2, errw: "usage", wantNoOut: true},
		{name: "two arguments", args: []string{"a", "b"}, rc: 2, errw: "usage", wantNoOut: true},
		{name: "host can", args: []string{"zen4"}, rc: 0, out: "zen4: this host can simulate it", wantNoErrw: true},
		{name: "host lacks", args: []string{"zen4"}, can: fmt.Errorf("needs AVX512F: %w", kernels.ErrHostLacks),
			rc: 3, out: "::notice::CPU class zen4 SKIPPED", wantNoErrw: true},
		{name: "unknown", args: []string{"pentium"}, can: errors.New("unknown class"), rc: 2, errw: "unknown class", wantNoOut: true},
	} {
		var out, errb bytes.Buffer
		can := func(string) error { return c.can }
		rc := run(c.args, can, &out, &errb)
		if rc != c.rc || !strings.Contains(out.String(), c.out) || !strings.Contains(errb.String(), c.errw) ||
			(c.wantNoOut && out.Len() != 0) || (c.wantNoErrw && errb.Len() != 0) {
			t.Errorf("%s: rc=%d stdout=%q stderr=%q, want rc=%d stdout~%q stderr~%q", c.name, rc, out.String(), errb.String(), c.rc, c.out, c.errw)
		}
	}
}

// TestMainExits runs main against the real probe: the test binary's own flags
// are more than one argument, so the exit code is the usage one on any host.
func TestMainExits(t *testing.T) {
	old := osExit
	defer func() { osExit = old }()
	got := -1
	osExit = func(c int) { got = c }
	main()
	if got != 2 {
		t.Fatalf("main exit = %d, want 2 (test binary arguments are not a class)", got)
	}
}
