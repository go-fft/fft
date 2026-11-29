package main

import "testing"

func TestInv(t *testing.T) {
	for _, c := range [][2]int{{135 % 16, 16}, {16 % 135, 135}, {80 % 27, 27}, {27 % 80, 80}, {1, 1}} {
		a, m := c[0], c[1]
		x := inv(a, m)
		if a*x%m != 1%m {
			t.Fatalf("inv(%d,%d)=%d is not an inverse", a, m, x)
		}
	}
	if x := inv(0, 7); x != 0 {
		t.Fatalf("inv(0,7)=%d, want 0 (no inverse)", x)
	}
}

func TestRunChildRefusesFailedChild(t *testing.T) {
	old := pinTool
	pinTool = "/nonexistent/pin-tool"
	defer func() { pinTool = old }()
	if m := runChild(0, "base", "-n", "16"); m != nil {
		t.Fatalf("a child that failed to start returned %v, want nil", m)
	}
}
