package io.simvec;

/** A generic engine failure. */
public class GenericError extends SimvecError {
    public GenericError(int code, String message) {
        super(code, message);
    }
}
