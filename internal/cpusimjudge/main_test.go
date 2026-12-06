package main

import (
	"bytes"
	"errors"
	"os"
	"strings"
	"testing"
)

func mkdirs(t *testing.T, names ...string) string {
	t.Helper()
	d := t.TempDir()
	for _, n := range names {
		if err := os.Mkdir(d+"/"+n, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	return d
}

func TestRun(t *testing.T) {
	all := []string{"zen4", "cascadelake", "zen3", "haswell", "generic", "generic-intel"}
	full := []string{"cpusim-zen4-1-skipped", "cpusim-zen4-2-judged", "cpusim-cascadelake-1-judged",
		"cpusim-zen3-1-judged", "cpusim-haswell-1-judged", "cpusim-generic-1-judged",
		"cpusim-generic-intel-1-judged", "junk", "cpusim-x-judged", "cpusim-y-1-weird"}
	for _, c := range []struct {
		name   string
		args   func(dir string) []string
		dirs   []string
		rc     int
		out    string
		errw   string
		noErrw bool
	}{
		{name: "usage", args: func(string) []string { return []string{"success"} }, rc: 2, errw: "usage"},
		{name: "no class", args: func(d string) []string { return []string{"success", d} }, rc: 2, errw: "usage"},
		{name: "one class", args: func(d string) []string { return []string{"success", d, "zen3"} },
			dirs: []string{"cpusim-zen3-1-judged"}, rc: 0, out: "zen3: 1 judged", noErrw: true},
		{name: "lane failed", args: func(d string) []string { return append([]string{"failure", d}, all...) },
			rc: 1, errw: "coverage FAILURE"},
		{name: "all judged", args: func(d string) []string { return append([]string{"success", d}, all...) },
			dirs: full, rc: 0, out: "zen4: 1 judged, 1 skipped", noErrw: true},
		{name: "avx512 class never drawn", args: func(d string) []string { return append([]string{"success", d}, all...) },
			dirs: []string{"cpusim-zen4-1-skipped", "cpusim-cascadelake-1-judged", "cpusim-zen3-1-judged", "cpusim-haswell-1-judged",
				"cpusim-generic-1-judged", "cpusim-generic-intel-1-judged"},
			rc: 1, errw: "CPU class zen4 not judged: no AVX-512 runner drawn, re-run"},
		{name: "plain class silent", args: func(d string) []string { return append([]string{"success", d}, all...) },
			dirs: []string{"cpusim-zen4-1-judged", "cpusim-cascadelake-1-judged", "cpusim-zen3-1-judged",
				"cpusim-generic-1-judged", "cpusim-generic-intel-1-judged"},
			rc: 1, errw: "CPU class haswell not judged: no lane reported a verdict, re-run"},
		{name: "generic-intel never reported", args: func(d string) []string { return append([]string{"success", d}, all...) },
			dirs: []string{"cpusim-zen4-1-judged", "cpusim-cascadelake-1-judged", "cpusim-zen3-1-judged",
				"cpusim-haswell-1-judged", "cpusim-generic-1-judged"},
			rc: 1, errw: "CPU class generic-intel not judged: no lane reported a verdict (it needs no host feature"},
		{name: "hyphenated class parses", args: func(d string) []string { return []string{"success", d, "generic-intel"} },
			dirs: []string{"cpusim-generic-intel-1-judged"}, rc: 0, out: "generic-intel: 1 judged, 0 skipped", noErrw: true},
	} {
		dir := mkdirs(t, c.dirs...)
		var out, errb bytes.Buffer
		rc := run(c.args(dir), os.ReadDir, &out, &errb)
		if rc != c.rc || !strings.Contains(out.String(), c.out) || !strings.Contains(errb.String(), c.errw) ||
			(c.noErrw && errb.Len() != 0) {
			t.Errorf("%s: rc=%d stdout=%q stderr=%q", c.name, rc, out.String(), errb.String())
		}
	}
}

func TestRunUnreadableDir(t *testing.T) {
	var out, errb bytes.Buffer
	rd := func(string) ([]os.DirEntry, error) { return nil, errors.New("boom") }
	if rc := run([]string{"success", "d", "zen4"}, rd, &out, &errb); rc != 2 || !strings.Contains(errb.String(), "boom") {
		t.Fatalf("rc=%d stderr=%q", rc, errb.String())
	}
}

func TestMainExits(t *testing.T) {
	old := osExit
	defer func() { osExit = old }()
	got := -1
	osExit = func(c int) { got = c }
	main() // the test binary's own flags: fewer than three arguments or a lane word that is not success
	if got == 0 || got == -1 {
		t.Fatalf("main exit = %d, want non-zero", got)
	}
}
