/*
 * Copyright (C) 2021 Alberto Irurueta Carro (alberto@irurueta.com)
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
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Answers.CALLS_REAL_METHODS;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;

/**
 * Tests for {@link NormComputer}.
 */
class NormComputerTest {

    /**
     * Absolute error tolerated when comparing values.
     */
    private static final double ABSOLUTE_ERROR = 1e-12;

    /**
     * Norm returned by the mocked computer.
     */
    private static final double NORM = 4.0;

    /**
     * Array used to compute norms.
     */
    private static final double[] ARRAY = {1.0, 2.0, 3.0};

    /**
     * Number of rows of a jacobian with wrong size.
     */
    private static final int WRONG_ROWS = 2;

    /**
     * Checks that a Frobenius norm computer is created for the Frobenius norm type.
     */
    @Test
    void create_whenFrobeniusNorm_returnsFrobeniusNormComputer() {
        final var normComputer = NormComputer.create(NormType.FROBENIUS_NORM);

        assertEquals(NormType.FROBENIUS_NORM, normComputer.getNormType());
        assertInstanceOf(FrobeniusNormComputer.class, normComputer);
    }

    /**
     * Checks that a one norm computer is created for the one norm type.
     */
    @Test
    void create_whenOneNorm_returnsOneNormComputer() {
        final var normComputer = NormComputer.create(NormType.ONE_NORM);

        assertEquals(NormType.ONE_NORM, normComputer.getNormType());
        assertInstanceOf(OneNormComputer.class, normComputer);
    }

    /**
     * Checks that an infinity norm computer is created for the infinity norm type.
     */
    @Test
    void create_whenInfinityNorm_returnsInfinityNormComputer() {
        final var normComputer = NormComputer.create(NormType.INFINITY_NORM);

        assertEquals(NormType.INFINITY_NORM, normComputer.getNormType());
        assertInstanceOf(InfinityNormComputer.class, normComputer);
    }

    /**
     * Checks that a computer of the default norm type is created when no type is provided.
     */
    @Test
    void create_whenNoType_returnsDefaultTypeComputer() {
        final var normComputer = NormComputer.create();

        assertEquals(NormComputer.DEFAULT_NORM_TYPE, normComputer.getNormType());
    }

    /**
     * Checks that the norm and the scaled jacobian are computed for an array.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenArrayAndJacobian_returnsNormAndStoresScaledArray() throws WrongSizeException {
        final var normComputer = mockNormComputer();
        final var jacobian = new Matrix(1, ARRAY.length);

        assertEquals(NORM, normComputer.getNorm(ARRAY, jacobian), ABSOLUTE_ERROR);

        for (var j = 0; j < ARRAY.length; j++) {
            assertEquals(ARRAY[j] / NORM, jacobian.getElementAt(0, j), ABSOLUTE_ERROR);
        }
    }

    /**
     * Checks that only the norm is computed when no jacobian is provided.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenArrayAndNullJacobian_returnsNorm() throws WrongSizeException {
        final var normComputer = mockNormComputer();

        assertEquals(NORM, normComputer.getNorm(ARRAY, null), ABSOLUTE_ERROR);
    }

    /**
     * Checks that a jacobian with wrong number of rows is rejected.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenArrayAndJacobianWithWrongRows_throwsWrongSizeException() throws WrongSizeException {
        final var normComputer = mockNormComputer();
        final var jacobian = new Matrix(WRONG_ROWS, ARRAY.length);

        assertThrows(WrongSizeException.class, () -> normComputer.getNorm(ARRAY, jacobian));
    }

    /**
     * Checks that a jacobian with wrong number of columns is rejected.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenArrayAndJacobianWithWrongColumns_throwsWrongSizeException() throws WrongSizeException {
        final var normComputer = mockNormComputer();
        final var jacobian = new Matrix(1, ARRAY.length + 1);

        assertThrows(WrongSizeException.class, () -> normComputer.getNorm(ARRAY, jacobian));
    }

    /**
     * Creates a norm computer with real behaviour for its concrete members, which returns {@link #NORM} for
     * {@link #ARRAY}.
     *
     * @return created norm computer.
     */
    private static NormComputer mockNormComputer() {
        final var normComputer = mock(NormComputer.class, CALLS_REAL_METHODS);
        doReturn(NORM).when(normComputer).getNorm(ARRAY);
        return normComputer;
    }
}
