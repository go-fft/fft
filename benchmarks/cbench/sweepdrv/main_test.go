package main

import "testing"

func TestRunPinnedFailure(t *testing.T) {
	if v := runPinned("0", "/nonexistent/binary", "x"); v != -1 {
		t.Fatalf("got %v, want -1", v)
	}
}

func TestCaseKeysOnly(t *testing.T) {
	got := caseKeys("c2c:64,2d:256")
	if len(got) != 2 || got[0] != "c2c:64" || got[1] != "2d:256" {
		t.Fatalf("got %v", got)
	}
}

func TestCaseKeysDefault(t *testing.T) {
	got := caseKeys("")
	if len(got) != 32 || got[0] != "c2c:64" || got[22] != "c2c:10007" || got[31] != "c2c32:6000" {
		t.Fatalf("got %d keys: %v", len(got), got)
	}
}
