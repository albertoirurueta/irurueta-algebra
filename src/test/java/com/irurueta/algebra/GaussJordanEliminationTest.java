/*
 * Copyright (C) 2015 Alberto Irurueta Carro (alberto@irurueta.com)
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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for {@link GaussJordanElimination}.
 */
class GaussJordanEliminationTest {

    /**
     * Minimum value of random matrices and vectors.
     */
    private static final double MIN_RANDOM_VALUE = 0.0;

    /**
     * Maximum value of random matrices and vectors.
     */
    private static final double MAX_RANDOM_VALUE = 50.0;

    /**
     * Minimum number of columns of random matrices.
     */
    private static final int MIN_COLUMNS = 1;

    /**
     * Maximum number of columns of random matrices.
     */
    private static final int MAX_COLUMNS = 50;

    /**
     * Offset added to the bounds of the number of rows of random matrices.
     */
    private static final int ROWS_OFFSET = 5;

    /**
     * Maximum difference allowed between expected and actual values.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * A square system is solved, storing the inverse of the matrix and the solution in the provided matrices.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void process_whenMatrixRightHandSide_computesInverseAndSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);
        final var colsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var a = createWellConditionedMatrix(rows);
        final var b = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var a2 = new Matrix(a);
        final var b2 = new Matrix(b);

        GaussJordanElimination.process(a2, b2);

        final var invA = Utils.inverse(a);
        final var x = Utils.solve(a, b);

        assertTrue(a2.equals(invA, ABSOLUTE_ERROR), "inverse does not match");
        assertTrue(b2.equals(x, ABSOLUTE_ERROR), "solution does not match");
    }

    /**
     * Non-square matrices and right-hand sides with a different number of rows are rejected.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void process_whenWrongSizeMatrices_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);
        final var colsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // non square matrix a
        final var a3 = new Matrix(rows, rows + 1);
        final var b3 = new Matrix(rows, colsB);
        assertThrows(WrongSizeException.class, () -> GaussJordanElimination.process(a3, b3));

        // different rows
        final var a4 = new Matrix(rows, rows);
        final var b4 = new Matrix(rows + 1, colsB);
        assertThrows(WrongSizeException.class, () -> GaussJordanElimination.process(a4, b4));
    }

    /**
     * A singular matrix is rejected.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void process_whenSingularMatrix_throwsSingularMatrixException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);
        final var colsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var a5 = new Matrix(rows, rows);
        final var b5 = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        assertThrows(SingularMatrixException.class, () -> GaussJordanElimination.process(a5, b5));
    }

    /**
     * A square system is solved, storing the inverse of the matrix and the solution in the provided matrix and array.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void process_whenArrayRightHandSide_computesInverseAndSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        final var a = createWellConditionedMatrix(rows);
        final var b = new double[rows];
        randomizer.fill(b, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var a2 = new Matrix(a);
        final var b2 = Arrays.copyOf(b, rows);

        GaussJordanElimination.process(a2, b2);

        final var invA = Utils.inverse(a);
        final var x = Utils.solve(a, b);

        assertTrue(a2.equals(invA, ABSOLUTE_ERROR), "inverse does not match");
        assertArrayEquals(x, b2, ABSOLUTE_ERROR);
    }

    /**
     * Non-square matrices and right-hand sides with a different length are rejected.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void process_whenWrongSizeArray_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        // non square matrix a
        final var a3 = new Matrix(rows, rows + 1);
        final var b3 = new double[rows];
        assertThrows(WrongSizeException.class, () -> GaussJordanElimination.process(a3, b3));

        // different lengths
        final var a4 = new Matrix(rows, rows);
        final var b4 = new double[rows + 1];
        assertThrows(WrongSizeException.class, () -> GaussJordanElimination.process(a4, b4));
    }

    /**
     * A singular matrix is rejected when the right-hand side is an array.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void process_whenSingularMatrixAndArray_throwsSingularMatrixException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        final var a5 = new Matrix(rows, rows);
        final var b5 = new double[rows];
        assertThrows(SingularMatrixException.class, () -> GaussJordanElimination.process(a5, b5));
    }

    /**
     * The inverse of a non-singular square matrix is stored in the provided matrix.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void inverse_whenNonSingularMatrix_computesInverse() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        final var a = createWellConditionedMatrix(rows);

        final var a2 = new Matrix(a);

        GaussJordanElimination.inverse(a2);

        final var invA = Utils.inverse(a);

        assertTrue(a2.equals(invA, ABSOLUTE_ERROR), "inverse does not match");
    }

    /**
     * A non-square matrix is rejected.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void inverse_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        final var a3 = new Matrix(rows, rows + 1);
        assertThrows(WrongSizeException.class, () -> GaussJordanElimination.inverse(a3));
    }

    /**
     * A singular matrix is rejected.
     *
     * @throws WrongSizeException if an unexpected error occurs.
     */
    @Test
    void inverse_whenSingularMatrix_throwsSingularMatrixException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);

        final var a4 = new Matrix(rows, rows);
        assertThrows(SingularMatrixException.class, () -> GaussJordanElimination.inverse(a4));
    }

    /**
     * Creates a random well-conditioned square matrix, so that solutions obtained with different algorithms can be
     * compared. Largest elements are located in the anti-diagonal, so that elimination needs to pivot.
     *
     * @param size number of rows and columns of the matrix.
     * @return created matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    private static Matrix createWellConditionedMatrix(final int size) throws WrongSizeException {
        final var result = Matrix.createWithUniformRandomValues(size, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        for (var i = 0; i < size; i++) {
            final var j = size - 1 - i;
            result.setElementAt(i, j, result.getElementAt(i, j) + size * MAX_RANDOM_VALUE);
        }
        return result;
    }
}
