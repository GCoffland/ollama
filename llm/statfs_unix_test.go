//go:build unix

package llm

import "golang.org/x/sys/unix"

func filesystemHasCapacity(path string, minAvailBytes uint64) bool {
	var st unix.Statfs_t
	if err := unix.Statfs(path, &st); err != nil {
		return false
	}
	if st.Bsize <= 0 || int64(st.Bavail) <= 0 {
		return false
	}
	return uint64(st.Bavail)*uint64(st.Bsize) >= minAvailBytes
}
