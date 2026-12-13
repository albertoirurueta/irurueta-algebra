/*
 * Copyright (C) 2012 Alberto Irurueta Carro (alberto@irurueta.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.irurueta.algebra;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * Unit tests for {@link NonSymmetricPositiveDefiniteMatrixException}.
 */
class NonSymmetricPositiveDefiniteMatrixExceptionTest {

    /**
     * Message used to build exceptions.
     */
    private static final String MESSAGE = "message";

    /**
     * Verifies that the default constructor creates an exception without message or cause.
     */
    @Test
    void constructor_whenNoArguments_createsInstance() {
        final var ex = new NonSymmetricPositiveDefiniteMatrixException();

        assertNull(ex.getMessage());
        assertNull(ex.getCause());
    }

    /**
     * Verifies that the constructor with a message keeps the message and has no cause.
     */
    @Test
    void constructor_whenMessage_keepsMessage() {
        final var ex = new NonSymmetricPositiveDefiniteMatrixException(MESSAGE);

        assertEquals(MESSAGE, ex.getMessage());
        assertNull(ex.getCause());
    }

    /**
     * Verifies that the constructor with a cause keeps the cause.
     */
    @Test
    void constructor_whenCause_keepsCause() {
        final var cause = new Exception();
        final var ex = new NonSymmetricPositiveDefiniteMatrixException(cause);

        assertSame(cause, ex.getCause());
        assertEquals(cause.toString(), ex.getMessage());
    }

    /**
     * Verifies that the constructor with message and cause keeps both.
     */
    @Test
    void constructor_whenMessageAndCause_keepsBoth() {
        final var cause = new Exception();
        final var ex = new NonSymmetricPositiveDefiniteMatrixException(MESSAGE, cause);

        assertEquals(MESSAGE, ex.getMessage());
        assertSame(cause, ex.getCause());
    }
}
