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

import com.irurueta.statistics.UniformRandomizer;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests for {@link FrobeniusNormComputer}.
 */
class FrobeniusNormComputerTest {

    /**
     * Minimum value of random elements.
     */
    private static final int MIN_LIMIT = 0;

    /**
     * Maximum value of random elements.
     */
    private static final int MAX_LIMIT = 50;

    /**
     * Minimum number of rows of random matrices.
     */
    private static final int MIN_ROWS = 1;

    /**
     * Maximum number of rows of random matrices.
     */
    private static final int MAX_ROWS = 50;

    /**
     * Minimum number of columns of random matrices.
     */
    private static final int MIN_COLUMNS = 1;

    /**
     * Maximum number of columns of random matrices.
     */
    private static final int MAX_COLUMNS = 50;

    /**
     * Minimum length of random arrays.
     */
    private static final int MIN_LENGTH = 1;

    /**
     * Maximum length of random arrays.
     */
    private static final int MAX_LENGTH = 100;

    /**
     * Absolute error tolerated when comparing norms.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Number of rows of a jacobian that does not match a 1xN layout.
     */
    private static final int WRONG_JACOBIAN_ROWS = 2;

    /**
     * Randomizer used to generate random sizes and values.
     */
    private final UniformRandomizer randomizer = new UniformRandomizer();

    /**
     * Checks that norm type is Frobenius.
     */
    @Test
    void getNormType_whenCreated_returnsFrobeniusNorm() {
        final var normComputer = new FrobeniusNormComputer();
        assertEquals(NormType.FROBENIUS_NORM, normComputer.getNormType());
    }

    /**
     * Checks that the norm of a random matrix is the root of the sum of squares.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenRandomMatrix_returnsRootOfSumOfSquares() throws WrongSizeException {
        final var normComputer = new FrobeniusNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        var sum = 0.0;
        final var m = new Matrix(rows, columns);
        for (var i = 0; i < rows; i++) {
            for (var j = 0; j < columns; j++) {
                final var value = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);
                m.setElementAt(i, j, value);
                sum += value * value;
            }
        }

        final var norm = Math.sqrt(sum);

        assertEquals(norm, normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(norm, FrobeniusNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a constant matrix is the value times the root of the number of elements.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenInitializedMatrix_returnsValueTimesRootOfElements() throws WrongSizeException {
        final var normComputer = new FrobeniusNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var initValue = randomizer.nextDouble(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        m.initialize(initValue);

        final var norm = initValue * Math.sqrt(rows * columns);

        assertEquals(norm, normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(norm, FrobeniusNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of an identity matrix is the root of its smallest dimension.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenIdentityMatrix_returnsRootOfMinimumSize() throws WrongSizeException {
        final var normComputer = new FrobeniusNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var minSize = Math.min(rows, columns);

        final var m = Matrix.identity(rows, columns);

        assertEquals(Math.sqrt(minSize), normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(Math.sqrt(minSize), FrobeniusNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a random array is the root of the sum of squares.
     */
    @Test
    void getNorm_whenRandomArray_returnsRootOfSumOfSquares() {
        final var normComputer = new FrobeniusNormComputer();
        final var v = randomArray();

        var sum = 0.0;
        for (final var value : v) {
            sum += value * value;
        }

        final var norm = Math.sqrt(sum);

        assertEquals(norm, normComputer.getNorm(v), ABSOLUTE_ERROR);
        assertEquals(norm, FrobeniusNormComputer.norm(v), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a constant array is the value times the root of its length.
     */
    @Test
    void getNorm_whenInitializedArray_returnsValueTimesRootOfLength() {
        final var normComputer = new FrobeniusNormComputer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var initValue = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);

        final var v = new double[length];
        Arrays.fill(v, initValue);

        final var norm = initValue * Math.sqrt(length);

        assertEquals(norm, normComputer.getNorm(v), ABSOLUTE_ERROR);
        assertEquals(norm, FrobeniusNormComputer.norm(v), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the static norm with jacobian returns the norm and stores the jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void norm_whenJacobianProvided_returnsNormAndStoresJacobian() throws AlgebraException {
        final var v = randomArray();
        final var norm = FrobeniusNormComputer.norm(v);

        final var jacobian = new Matrix(1, v.length);
        assertEquals(norm, FrobeniusNormComputer.norm(v, jacobian), ABSOLUTE_ERROR);
        assertEquals(expectedJacobian(v, norm), jacobian);
    }

    /**
     * Checks that the static norm with jacobian rejects a jacobian of wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void norm_whenWrongJacobianSize_throwsWrongSizeException() throws WrongSizeException {
        final var v = randomArray();

        final var wrong = new Matrix(WRONG_JACOBIAN_ROWS, v.length);
        assertThrows(WrongSizeException.class, () -> FrobeniusNormComputer.norm(v, wrong));
    }

    /**
     * Checks that the instance norm with jacobian returns the norm and stores the jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void getNorm_whenJacobianProvided_returnsNormAndStoresJacobian() throws AlgebraException {
        final var normComputer = new FrobeniusNormComputer();
        final var v = randomArray();
        final var norm = FrobeniusNormComputer.norm(v);

        final var jacobian = new Matrix(1, v.length);
        assertEquals(norm, normComputer.getNorm(v, jacobian), ABSOLUTE_ERROR);
        assertEquals(expectedJacobian(v, norm), jacobian);
    }

    /**
     * Checks that the instance norm with jacobian rejects a jacobian of wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenWrongJacobianSize_throwsWrongSizeException() throws WrongSizeException {
        final var normComputer = new FrobeniusNormComputer();
        final var v = randomArray();

        final var wrong = new Matrix(WRONG_JACOBIAN_ROWS, v.length);
        assertThrows(WrongSizeException.class, () -> normComputer.getNorm(v, wrong));
    }

    /**
     * Creates a random array.
     *
     * @return random array with random length.
     */
    private double[] randomArray() {
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var v = new double[length];
        for (var i = 0; i < length; i++) {
            v[i] = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);
        }
        return v;
    }

    /**
     * Creates the expected jacobian of a norm for provided array.
     *
     * @param v    array.
     * @param norm norm of array.
     * @return expected jacobian.
     * @throws WrongSizeException never happens.
     */
    private static Matrix expectedJacobian(final double[] v, final double norm) throws WrongSizeException {
        return Matrix.newFromArray(v).multiplyByScalarAndReturnNew(1.0 / norm).transposeAndReturnNew();
    }
}
