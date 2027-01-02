//go:build windows && amd64

package simvec

/*
#cgo LDFLAGS: -L${SRCDIR}/native/windows-x86_64 -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -L${SRCDIR}/../../target/x86_64-pc-windows-gnu/release -lsimvec -lws2_32 -luserenv -lbcrypt -lntdll -ladvapi32
*/
import "C"
