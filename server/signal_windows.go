//go:build windows

package server

import "context"

func registerReloadSignal(_ context.Context, _ func()) {}
