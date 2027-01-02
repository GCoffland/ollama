//go:build !unix

package llm

func filesystemHasCapacity(_ string, _ uint64) bool {
	return false
}
