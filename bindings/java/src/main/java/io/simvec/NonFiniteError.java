package io.simvec;

/** A vector contained a non-finite element. */
public class NonFiniteError extends SimvecError {
    public NonFiniteError(int code, String message) {
        super(code, message);
    }
}
