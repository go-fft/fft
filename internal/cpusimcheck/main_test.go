//go:build gofft_cpusim && amd64

package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestRun(t *testing.T) {
	var out, errb bytes.Buffer

	if rc := run(nil, &out, &errb); rc != 2 || !strings.Contains(errb.String(), "usage") {
		t.Fatalf("no argument: rc=%d stderr=%q, want 2 and a usage line", rc, errb.String())
	}
	out.Reset()
	errb.Reset()

	// "generic" needs nothing, so every host can simulate it.
	if rc := run([]string{"generic"}, &out, &errb); rc != 0 || !strings.Contains(out.String(), "can simulate") {
		t.Fatalf("generic: rc=%d stdout=%q stderr=%q, want 0", rc, out.String(), errb.String())
	}
	out.Reset()
	errb.Reset()

	if rc := run([]string{"pentium"}, &out, &errb); rc != 2 || !strings.Contains(errb.String(), "unknown class") || out.Len() != 0 {
		t.Fatalf("unknown class: rc=%d stdout=%q stderr=%q, want 2 on stderr only", rc, out.String(), errb.String())
	}
	out.Reset()
	errb.Reset()

	// zen4 needs AVX-512: either the host has it (0) or the skip is announced
	// by a ::notice:: line (3), never a silent pass.
	switch rc := run([]string{"zen4"}, &out, &errb); rc {
	case 0:
	case 3:
		if !strings.HasPrefix(out.String(), "::notice::CPU class zen4 SKIPPED") {
			t.Fatalf("skip without a notice: %q", out.String())
		}
	default:
		t.Fatalf("zen4: rc=%d stdout=%q stderr=%q", rc, out.String(), errb.String())
	}
}

func TestMainExits(t *testing.T) {
	old := osExit
	defer func() { osExit = old }()
	var got int
	osExit = func(c int) { got = c }
	main()
	// go test passes its own flags, so run sees more than one argument.
	if got != 2 {
		t.Fatalf("main exit = %d, want 2 (test binary arguments are not a class)", got)
	}
}
