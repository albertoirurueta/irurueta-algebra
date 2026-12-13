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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests {@link RQDecomposer}.
 */
class RQDecomposerTest {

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
     * Margin added to the column range so that matrices have strictly more columns than rows.
     */
    private static final int WIDE_COLUMNS_MARGIN = 2;

    /**
     * Minimum value of random matrix elements.
     */
    private static final int MIN_RANDOM_VALUE = 0;

    /**
     * Maximum value of random matrix elements.
     */
    private static final int MAX_RANDOM_VALUE = 100;

    /**
     * Relative error used when comparing diagonal values of orthogonality products.
     */
    private static final double RELATIVE_ERROR = 1.0;

    /**
     * Absolute error used when comparing values obtained from decompositions.
     */
    private static final double ROUND_ERROR = 1e-3;

    /**
     * Verifies that a decomposer created without arguments is not ready and has no decomposition.
     */
    @Test
    void constructor_whenNoArguments_isNotReady() {
        final var decomposer = new RQDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.RQ_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that a decomposer created with an input matrix is ready and keeps that matrix.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenInputMatrix_isReadyAndKeepsMatrix() throws WrongSizeException {
        final var m = createRandomMatrix();

        final var decomposer = new RQDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.RQ_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that setting an input matrix makes the decomposer ready without computing any decomposition.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void setInputMatrix_whenValidMatrix_makesDecomposerReady() throws WrongSizeException, LockedException {
        final var m = createRandomMatrix();

        final var decomposer = new RQDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.RQ_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that decomposition becomes unavailable when a new input matrix is set after decomposing.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     * @throws NotReadyException  never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void setInputMatrix_whenAlreadyDecomposed_invalidatesDecomposition() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException {

        // RQ decomposition works for any rectangular matrix size
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + 1, MAX_COLUMNS + 1);
        final var rows = randomizer.nextInt(MIN_ROWS, columns);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new RQDecomposer();
        assertEquals(DecomposerType.RQ_DECOMPOSITION, decomposer.getDecomposerType());
        assertFalse(decomposer.isReady());

        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        // When setting a new input matrix, decomposition becomes unavailable
        // and must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
    }

    /**
     * Verifies that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new RQDecomposer();

        assertThrows(NotReadyException.class, decomposer::decompose);
    }

    /**
     * Verifies that a matrix with fewer rows than columns is decomposed so that R * Q equals the input matrix.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     * @throws NotReadyException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void decompose_whenWideMatrix_decomposesIntoRAndQ() throws WrongSizeException, LockedException,
            DecomposerException, NotReadyException, NotAvailableException {
        // Works for any rectangular matrix size having rows < columns (it also
        // works for square matrices)
        final var m = createWideRandomMatrix();

        final var decomposer = new RQDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        // Check decomposition
        final var r = decomposer.getR();
        final var q = decomposer.getQ();

        final var m2 = r.multiplyAndReturnNew(q);

        assertEquals(m2.getRows(), m.getRows());
        assertEquals(m2.getColumns(), m.getColumns());
        assertTrue(m.equals(m2, ROUND_ERROR), "Decomposition product does not match input matrix");
    }

    /**
     * Verifies that a matrix with more rows than columns throws {@link DecomposerException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void decompose_whenMoreRowsThanColumns_throwsDecomposerException() throws WrongSizeException, LockedException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + WIDE_COLUMNS_MARGIN, MAX_COLUMNS + WIDE_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(MIN_ROWS, columns - 1);

        final var m = Matrix.createWithUniformRandomValues(columns, rows, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new RQDecomposer(m);

        assertThrows(DecomposerException.class, decomposer::decompose);
    }

    /**
     * Verifies that retrieving R before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void getR_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new RQDecomposer(createWideRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getR);
    }

    /**
     * Verifies that R has the size of the input matrix and zeros below its main diagonal.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getR_whenDecomposed_returnsUpperTriangularMatrix() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {

        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + WIDE_COLUMNS_MARGIN, MAX_COLUMNS + WIDE_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(MIN_ROWS, columns - 1);

        final var decomposer = new RQDecomposer();

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        decomposer.setInputMatrix(m);

        decomposer.decompose();
        final var r = decomposer.getR();

        assertEquals(rows, r.getRows());
        assertEquals(columns, r.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i > j) {
                    assertEquals(0.0, r.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }
    }

    /**
     * Verifies that retrieving Q before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void getQ_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new RQDecomposer(createWideRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getQ);
    }

    /**
     * Verifies that Q is orthogonal when decomposing a non-square matrix having fewer rows than columns.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getQ_whenWideMatrix_returnsOrthogonalMatrix() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {

        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + WIDE_COLUMNS_MARGIN, MAX_COLUMNS + WIDE_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(MIN_ROWS, columns - 1);

        final var decomposer = new RQDecomposer();

        // Test for non-square matrix having rows <= columns
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        decomposer.setInputMatrix(m);

        decomposer.decompose();
        final var q = decomposer.getQ();

        assertEquals(columns, q.getRows());
        assertEquals(columns, q.getColumns());

        // Q is an orthogonal matrix, which mean that Q * Q' = I
        final var qTransposed = q.transposeAndReturnNew();

        final var test = qTransposed.multiplyAndReturnNew(q);

        assertEquals(columns, test.getRows());
        assertEquals(columns, test.getColumns());

        // Check that test is similar to identity
        assertSimilarToIdentity(test, rows);
    }

    /**
     * Verifies that Q is orthogonal when decomposing a square matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getQ_whenSquareMatrix_returnsOrthogonalMatrix() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {

        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var decomposer = new RQDecomposer();

        // Test for square matrix
        final var m = Matrix.createWithUniformRandomValues(rows, rows, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        decomposer.setInputMatrix(m);

        // Force NotAvailableException
        assertThrows(NotAvailableException.class, decomposer::getQ);

        decomposer.decompose();

        final var q = decomposer.getQ();

        assertEquals(rows, q.getRows());
        assertEquals(rows, q.getColumns());

        // Q is an orthogonal matrix, which means that Q * Q' = I
        final var qTransposed = q.transposeAndReturnNew();

        final var test = qTransposed.multiplyAndReturnNew(q);

        assertEquals(rows, test.getRows());
        assertEquals(rows, test.getColumns());

        // Check that test is similar to identity
        assertSimilarToIdentity(test, rows);
    }

    /**
     * Creates a random matrix of random size.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        return Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
    }

    /**
     * Creates a random matrix having strictly fewer rows than columns.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createWideRandomMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + WIDE_COLUMNS_MARGIN, MAX_COLUMNS + WIDE_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(MIN_ROWS, columns - 1);

        return Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
    }

    /**
     * Asserts that the top-left block of provided matrix is similar to the identity matrix.
     *
     * @param matrix matrix to be checked.
     * @param size   size of the top-left block to be checked.
     */
    private static void assertSimilarToIdentity(final Matrix matrix, final int size) {
        for (var j = 0; j < size; j++) {
            for (var i = 0; i < size; i++) {
                if (i == j) {
                    assertEquals(1.0, Math.abs(matrix.getElementAt(i, j)), RELATIVE_ERROR);
                } else {
                    assertEquals(0.0, matrix.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }
    }
}
