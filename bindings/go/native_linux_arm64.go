//go:build linux && arm64

package simvec

/*
#cgo LDFLAGS: -L${SRCDIR}/native/linux-aarch64 -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -lsimvec -Wl,-rpath,${SRCDIR}/native/linux-aarch64 -Wl,-rpath,${SRCDIR}/../../target/debug -Wl,-rpath,${SRCDIR}/../../target/release -lm -ldl -lpthread
*/
import "C"
