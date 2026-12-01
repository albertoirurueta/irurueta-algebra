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

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests {@link QRSolver}.
 */
class QRSolverTest {

    /**
     * Verifies that valid arguments are accepted.
     */
    @Test
    void checkSolveArguments_whenValid_doesNotThrow() {
        assertDoesNotThrow(() -> QRSolver.checkSolveArguments(3, 2, 3, 0.0, 0.0));
    }

    /**
     * Verifies that a parameters matrix with a wrong number of rows is rejected.
     */
    @Test
    void checkSolveArguments_whenRowsBMismatch_throwsWrongSizeException() {
        assertThrows(WrongSizeException.class, () -> QRSolver.checkSolveArguments(3, 2, 2, 0.0, 0.0));
    }

    /**
     * Verifies that a negative rounding error is rejected.
     */
    @Test
    void checkSolveArguments_whenRoundingErrorTooLow_throwsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class, () -> QRSolver.checkSolveArguments(3, 2, 3, -1.0, 0.0));
    }

    /**
     * Verifies that an input matrix with fewer rows than columns is rejected.
     */
    @Test
    void checkSolveArguments_whenFewerRowsThanColumns_throwsWrongSizeException() {
        assertThrows(WrongSizeException.class, () -> QRSolver.checkSolveArguments(2, 3, 2, 0.0, 0.0));
    }

    /**
     * Verifies that the result matrix is resized only when needed.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void resizeResultIfNeeded_whenDifferentSize_resizesResult() throws WrongSizeException {
        final var result = new Matrix(1, 1);
        QRSolver.resizeResultIfNeeded(result, 2, 3);
        assertEquals(2, result.getRows());
        assertEquals(3, result.getColumns());

        QRSolver.resizeResultIfNeeded(result, 2, 3);
        assertEquals(2, result.getRows());
        assertEquals(3, result.getColumns());
    }
}
