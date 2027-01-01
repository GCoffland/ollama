//go:build !windows

package llm

import (
	"os"
	"path/filepath"
	"slices"
)

func adjustPlatformLibraryPaths(paths, gpuLibs []string) []string {
	addIfDir := func(p string) {
		if p == "" || slices.Contains(paths, p) {
			return
		}
		if fi, err := os.Stat(p); err == nil && fi.IsDir() {
			paths = append(paths, p)
		}
	}
	for _, dir := range gpuLibs {
		addIfDir(filepath.Join(dir, "rocm_sysdeps", "lib"))
		addIfDir(filepath.Join(dir, "llvm", "lib"))
		addIfDir(filepath.Join(dir, "llvm", "lib", "x86_64-unknown-linux-gnu"))
	}
	return paths
}
