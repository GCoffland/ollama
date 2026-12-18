//go:build windows

package server

import "context"

func registerReloadSignal(_ context.Context, _ func()) {}

func filesystemHasCapacity(_ string, _ uint64) bool { return false }
