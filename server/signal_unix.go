//go:build !windows

package server

import (
	"context"
	"log/slog"
	"os"
	"os/signal"
	"syscall"
)

func registerReloadSignal(ctx context.Context, onReload func()) {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGHUP)
	go func() {
		defer signal.Stop(ch)
		for {
			select {
			case <-ctx.Done():
				return
			case <-ch:
				slog.Info("received SIGHUP, reloading runtime configuration")
				onReload()
			}
		}
	}()
}

// filesystemHasCapacity reports whether path resides on a mounted filesystem with at least
// minAvailBytes currently available (used to avoid small 64 MiB container /dev/shm mounts).
func filesystemHasCapacity(path string, minAvailBytes uint64) bool {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return false
	}
	if st.Bsize <= 0 {
		return false
	}
	avail := uint64(st.Bavail) * uint64(st.Bsize)
	return avail >= minAvailBytes
}
