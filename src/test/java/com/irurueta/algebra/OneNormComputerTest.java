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
 * Tests for {@link OneNormComputer}.
 */
class OneNormComputerTest {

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
     * Checks that norm type is one norm.
     */
    @Test
    void getNormType_whenCreated_returnsOneNorm() {
        final var normComputer = new OneNormComputer();
        assertEquals(NormType.ONE_NORM, normComputer.getNormType());
    }

    /**
     * Checks that the norm of a random matrix is its maximum column sum.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenRandomMatrix_returnsMaximumColumnSum() throws WrongSizeException {
        final var normComputer = new OneNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        var maxColSum = 0.0;
        final var m = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            var colSum = 0.0;
            for (var i = 0; i < rows; i++) {
                final var value = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);
                m.setElementAt(i, j, value);
                colSum += Math.abs(value);
            }

            maxColSum = Math.max(colSum, maxColSum);
        }

        assertEquals(maxColSum, normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(maxColSum, OneNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a constant matrix is the value times the number of rows.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenInitializedMatrix_returnsValueTimesRows() throws WrongSizeException {
        final var normComputer = new OneNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var initValue = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);

        final var m = new Matrix(rows, columns);
        m.initialize(initValue);

        final var norm = initValue * rows;

        assertEquals(norm, normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(norm, OneNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of an identity matrix is one.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenIdentityMatrix_returnsOne() throws WrongSizeException {
        final var normComputer = new OneNormComputer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.identity(rows, columns);

        assertEquals(1.0, normComputer.getNorm(m), ABSOLUTE_ERROR);
        assertEquals(1.0, OneNormComputer.norm(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a random array is the sum of absolute values.
     */
    @Test
    void getNorm_whenRandomArray_returnsSumOfAbsoluteValues() {
        final var normComputer = new OneNormComputer();
        final var v = randomArray();

        var sum = 0.0;
        for (final var value : v) {
            sum += Math.abs(value);
        }

        assertEquals(sum, normComputer.getNorm(v), ABSOLUTE_ERROR);
        assertEquals(sum, OneNormComputer.norm(v), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the norm of a constant array is the value times its length.
     */
    @Test
    void getNorm_whenInitializedArray_returnsValueTimesLength() {
        final var normComputer = new OneNormComputer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var initValue = randomizer.nextDouble(MIN_LIMIT, MAX_LIMIT);

        final var v = new double[length];
        Arrays.fill(v, initValue);

        final var norm = initValue * length;

        assertEquals(norm, normComputer.getNorm(v), ABSOLUTE_ERROR);
        assertEquals(norm, OneNormComputer.norm(v), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the static norm with jacobian returns the norm and stores the jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void norm_whenJacobianProvided_returnsNormAndStoresJacobian() throws AlgebraException {
        final var v = randomArray();
        final var norm = OneNormComputer.norm(v);

        final var jacobian = new Matrix(1, v.length);
        assertEquals(norm, OneNormComputer.norm(v, jacobian), ABSOLUTE_ERROR);
        assertEquals(jacobian, expectedJacobian(v, norm));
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
        assertThrows(WrongSizeException.class, () -> OneNormComputer.norm(v, wrong));
    }

    /**
     * Checks that the instance norm with jacobian returns the norm and stores the jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void getNorm_whenJacobianProvided_returnsNormAndStoresJacobian() throws AlgebraException {
        final var normComputer = new OneNormComputer();
        final var v = randomArray();
        final var norm = OneNormComputer.norm(v);

        final var jacobian = new Matrix(1, v.length);
        assertEquals(norm, normComputer.getNorm(v, jacobian), ABSOLUTE_ERROR);
        assertEquals(jacobian, expectedJacobian(v, norm));
    }

    /**
     * Checks that the instance norm with jacobian rejects a jacobian of wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void getNorm_whenWrongJacobianSize_throwsWrongSizeException() throws WrongSizeException {
        final var normComputer = new OneNormComputer();
        final var v = randomArray();

        final var wrong = new Matrix(WRONG_JACOBIAN_ROWS, v.length);
        assertThrows(WrongSizeException.class, () -> normComputer.getNorm(v, wrong));
    }

    /**
     * Checks that the norm with jacobian of a zero array is zero and the jacobian is filled with the maximum value.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void norm_whenZeroArray_returnsZeroAndFillsJacobianWithMaxValue() throws AlgebraException {
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var jacobian = new Matrix(1, length);

        assertEquals(0.0, OneNormComputer.norm(new double[length], jacobian), 0.0);
        for (var j = 0; j < length; j++) {
            assertEquals(Double.MAX_VALUE, jacobian.getElementAt(0, j), 0.0);
        }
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
