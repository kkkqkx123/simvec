package io.simvec;

/** An internal engine failure. */
public class InternalError extends SimvecError {
    public InternalError(int code, String message) {
        super(code, message);
    }
}
