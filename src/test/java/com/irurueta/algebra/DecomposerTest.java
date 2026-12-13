/*
 * Copyright (C) 2026 Alberto Irurueta Carro (alberto@irurueta.com)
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

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Answers.CALLS_REAL_METHODS;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.withSettings;

/**
 * Tests for the concrete members of {@link Decomposer}.
 */
class DecomposerTest {

    /**
     * Number of rows and columns of the matrices used in tests.
     */
    private static final int SIZE = 3;

    /**
     * Checks that a decomposer created without a matrix is not ready.
     */
    @Test
    void constructor_whenNoMatrix_isNotReady() {
        final var decomposer = createDecomposer();

        assertNull(decomposer.getInputMatrix());
        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
    }

    /**
     * Checks that a decomposer created with a matrix is ready and returns that matrix.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void constructor_whenMatrixProvided_isReadyAndReturnsMatrix() throws WrongSizeException {
        final var matrix = new Matrix(SIZE, SIZE);
        final var decomposer = createDecomposer(matrix);

        assertSame(matrix, decomposer.getInputMatrix());
        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
    }

    /**
     * Checks that the input matrix can be replaced while the decomposer is not locked.
     *
     * @throws WrongSizeException never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void setInputMatrix_whenNotLocked_updatesMatrix() throws WrongSizeException, LockedException {
        final var decomposer = createDecomposer();
        final var matrix = new Matrix(SIZE, SIZE);

        decomposer.setInputMatrix(matrix);

        assertSame(matrix, decomposer.getInputMatrix());
        assertTrue(decomposer.isReady());
    }

    /**
     * Checks that the input matrix cannot be replaced while the decomposer is locked.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void setInputMatrix_whenLocked_throwsLockedException() throws WrongSizeException {
        final var matrix = new Matrix(SIZE, SIZE);
        final var decomposer = createDecomposer(matrix);
        decomposer.locked = true;

        assertTrue(decomposer.isLocked());
        final var other = new Matrix(SIZE, SIZE);
        assertThrows(LockedException.class, () -> decomposer.setInputMatrix(other));
        assertSame(matrix, decomposer.getInputMatrix());
    }

    /**
     * Checks that a decomposer that is not decomposing is not locked.
     */
    @Test
    void isLocked_whenNotDecomposing_returnsFalse() {
        final var decomposer = createDecomposer();

        assertFalse(decomposer.isLocked());
    }

    /**
     * Creates a decomposer without input matrix, with real behaviour for its concrete members.
     *
     * @return created decomposer.
     */
    private static Decomposer createDecomposer() {
        return mock(Decomposer.class, withSettings().useConstructor().defaultAnswer(CALLS_REAL_METHODS));
    }

    /**
     * Creates a decomposer with provided input matrix, with real behaviour for its concrete members.
     *
     * @param matrix input matrix.
     * @return created decomposer.
     */
    private static Decomposer createDecomposer(final Matrix matrix) {
        return mock(Decomposer.class, withSettings().useConstructor(matrix).defaultAnswer(CALLS_REAL_METHODS));
    }
}
