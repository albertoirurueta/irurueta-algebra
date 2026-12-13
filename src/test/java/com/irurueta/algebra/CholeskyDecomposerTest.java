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

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link CholeskyDecomposer}.
 */
class CholeskyDecomposerTest {

    /**
     * Minimum number of rows of random matrices.
     */
    private static final int MIN_ROWS = 2;

    /**
     * Maximum number of rows of random matrices.
     */
    private static final int MAX_ROWS = 10;

    /**
     * Minimum number of columns of random matrices.
     */
    private static final int MIN_COLUMNS = 2;

    /**
     * Maximum number of columns of random matrices.
     */
    private static final int MAX_COLUMNS = 10;

    /**
     * Minimum value of random matrix elements.
     */
    private static final double MIN_RANDOM_VALUE = 1.0;

    /**
     * Maximum value of random matrix elements.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Absolute error tolerated when comparing floating point values.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Offset added to the upper triangular part of a matrix to make it non-symmetric.
     */
    private static final double ASYMMETRY_OFFSET = 1.0;

    /**
     * Number of rows and columns of the small square matrices used by the error handling tests.
     */
    private static final int SQUARE_SIZE = 3;

    /**
     * Values, in row order, of a small well-conditioned symmetric positive definite square matrix.
     */
    private static final double[] SQUARE_VALUES = {4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0};

    /**
     * Checks that the default constructor creates a decomposer that is not ready, locked or decomposed.
     */
    @Test
    void constructor_whenNoArguments_createsNotReadyDecomposer() {
        final var decomposer = new CholeskyDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.CHOLESKY_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Checks that a matrix set after the default constructor makes the decomposer ready.
     *
     * @throws WrongSizeException if the random matrix cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void constructor_whenNoArgumentsAndMatrixSetLater_isReady() throws WrongSizeException, LockedException {
        final var m = createRandomMatrix();

        final var decomposer = new CholeskyDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(decomposer.getInputMatrix(), m);
        assertEquals(DecomposerType.CHOLESKY_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Checks that the constructor receiving an input matrix creates a ready decomposer.
     *
     * @throws WrongSizeException if the random matrix cannot be created.
     */
    @Test
    void constructor_whenInputMatrix_createsReadyDecomposer() throws WrongSizeException {
        final var m = createRandomMatrix();

        final var decomposer = new CholeskyDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(decomposer.getInputMatrix(), m);
        assertEquals(DecomposerType.CHOLESKY_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Checks that setting an input matrix makes the decomposer ready and that setting it again discards an
     * available decomposition.
     *
     * @throws WrongSizeException if the random matrix cannot be created.
     * @throws LockedException    if the decomposer is locked.
     * @throws NotReadyException  if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     */
    @Test
    void setInputMatrix_whenMatrixProvided_updatesReadyAndDecompositionState() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = Matrix.createWithUniformRandomValues(rows, rows, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new CholeskyDecomposer();

        assertEquals(DecomposerType.CHOLESKY_DECOMPOSITION, decomposer.getDecomposerType());
        assertFalse(decomposer.isReady());

        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(decomposer.getInputMatrix(), m);

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(decomposer.getInputMatrix(), m);

        // When setting a new input matrix, decomposition becomes unavailable and
        // must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(decomposer.getInputMatrix(), m);
    }

    /**
     * Checks that decomposing a symmetric positive definite matrix returns the unique Cholesky factors, which
     * are transposes of each other and multiply back to the original matrix.
     *
     * @throws WrongSizeException      if matrices cannot be created.
     * @throws LockedException         if the decomposer is locked.
     * @throws NotReadyException       if the decomposer is not ready.
     * @throws DecomposerException     if the decomposition fails.
     * @throws NotAvailableException   if the decomposition is not available.
     */
    @Test
    void decompose_whenSymmetricPositiveDefiniteMatrix_returnsUniqueFactors() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var decomposer = new CholeskyDecomposer();

        // Initialize initL as a lower triangular matrix of size (rows, rows)
        // and initR as its transpose. Cholesky decomposition is unique, hence
        // obtained factors will be exactly the same initL and initR
        // Compute a new random symmetric positive definite matrix instance as
        // well as its Cholesky left Lower triangular factor. Notice that
        // Cholesky decomposition is unique for a symmetric positive definite
        // matrix.
        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);

        // Right Upper triangular factor of Cholesky decomposition is equal to
        // the transpose of initL
        final var initR = initL.transposeAndReturnNew();

        // Set input matrix to decompose
        assertFalse(decomposer.isReady());
        decomposer.setInputMatrix(m);
        assertTrue(decomposer.isReady());

        assertFalse(decomposer.isDecompositionAvailable());
        decomposer.decompose();
        assertTrue(decomposer.isDecompositionAvailable());
        final var l = decomposer.getL();
        final var r = decomposer.getR();
        assertTrue(decomposer.isSPD());
        // Ensure that obtained decomposition factors are equal to the initial
        // ones since Cholesky decomposition is unique for symmetric positive
        // definite matrices
        assertEquals(l.getRows(), initL.getRows());
        assertEquals(l.getColumns(), initL.getColumns());

        assertEquals(r.getRows(), initR.getRows());
        assertEquals(r.getColumns(), initR.getColumns());

        // Check that factors are equal (initL == l and initR == r) because
        // Cholesky decomposition is unique
        for (var j = 0; j < l.getColumns(); j++) {
            for (var i = 0; i < l.getRows(); i++) {
                assertEquals(initL.getElementAt(i, j), l.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }

        for (var j = 0; j < r.getColumns(); j++) {
            for (var i = 0; i < r.getRows(); i++) {
                assertEquals(initR.getElementAt(i, j), r.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }

        final var l2 = l.transposeAndReturnNew();
        final var r2 = r.transposeAndReturnNew();

        // ensure that left and right factors are just their respective
        // transposed ones
        assertTrue(l.equals(r2, ABSOLUTE_ERROR), "L must be the transpose of R");
        assertTrue(r.equals(l2, ABSOLUTE_ERROR), "R must be the transpose of L");

        // compute new matrix using computed factors
        final var m2 = l.multiplyAndReturnNew(r);

        // ensure that new obtained matrix is equal to the original symmetric
        // positive definite matrix
        assertEquals(m2.getRows(), m.getRows());
        assertEquals(m2.getColumns(), m.getColumns());

        for (var j = 0; j < m2.getColumns(); j++) {
            for (var i = 0; i < m2.getRows(); i++) {
                assertEquals(m.getElementAt(i, j), m2.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new CholeskyDecomposer();

        assertThrows(NotReadyException.class, decomposer::decompose);
    }

    /**
     * Checks that decomposing a non-square matrix throws {@link DecomposerException}.
     *
     * @throws WrongSizeException if the matrix cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void decompose_whenNonSquareMatrix_throwsDecomposerException() throws WrongSizeException, LockedException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var decomposer = new CholeskyDecomposer();

        final var m = new Matrix(rows, rows + 1);
        decomposer.setInputMatrix(m);
        assertThrows(DecomposerException.class, decomposer::decompose);
    }

    /**
     * Checks that getting L before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if matrices cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void getL_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new CholeskyDecomposer();
        decomposer.setInputMatrix(createSymmetricPositiveDefiniteMatrix(createLowerFactor()));

        assertThrows(NotAvailableException.class, decomposer::getL);
    }

    /**
     * Checks that after decomposing, L equals the initial lower triangular factor and is the transpose of R.
     *
     * @throws WrongSizeException  if matrices cannot be created.
     * @throws LockedException     if the decomposer is locked.
     * @throws NotReadyException   if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     * @throws NotAvailableException if the decomposition is not available.
     */
    @Test
    void getL_whenDecomposed_returnsLowerTriangularFactor() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var decomposer = new CholeskyDecomposer();

        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);

        decomposer.setInputMatrix(m);
        decomposer.decompose();

        final var l = decomposer.getL();
        final var r = decomposer.getR();
        assertTrue(decomposer.isSPD());

        final var l2 = r.transposeAndReturnNew();
        final var r2 = l.transposeAndReturnNew();

        assertTrue(l.equals(l2, ABSOLUTE_ERROR), "L must be the transpose of R");
        assertTrue(r.equals(r2, ABSOLUTE_ERROR), "R must be the transpose of L");

        assertEquals(l.getRows(), rows);
        assertEquals(r.getColumns(), rows);

        // Check that factors l and initL are equal
        for (var j = 0; j < l.getColumns(); j++) {
            for (var i = 0; i < l.getRows(); i++) {
                assertEquals(initL.getElementAt(i, j), l.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that getting R before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if matrices cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void getR_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new CholeskyDecomposer();
        decomposer.setInputMatrix(createSymmetricPositiveDefiniteMatrix(createLowerFactor()));

        assertThrows(NotAvailableException.class, decomposer::getR);
    }

    /**
     * Checks that after decomposing, R equals the transpose of the initial lower triangular factor.
     *
     * @throws WrongSizeException  if matrices cannot be created.
     * @throws LockedException     if the decomposer is locked.
     * @throws NotReadyException   if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     * @throws NotAvailableException if the decomposition is not available.
     */
    @Test
    void getR_whenDecomposed_returnsUpperTriangularFactor() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var decomposer = new CholeskyDecomposer();

        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var initR = initL.transposeAndReturnNew();

        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);

        decomposer.setInputMatrix(m);
        decomposer.decompose();

        final var l = decomposer.getL();
        final var r = decomposer.getR();
        assertTrue(decomposer.isSPD());

        final var l2 = r.transposeAndReturnNew();
        final var r2 = l.transposeAndReturnNew();

        assertTrue(l.equals(l2, ABSOLUTE_ERROR), "L must be the transpose of R");
        assertTrue(r.equals(r2, ABSOLUTE_ERROR), "R must be the transpose of L");

        assertEquals(r.getRows(), rows);
        assertEquals(r.getColumns(), rows);

        // Check that factors r and initR are equal
        for (var j = 0; j < r.getColumns(); j++) {
            for (var i = 0; i < r.getRows(); i++) {
                assertEquals(initR.getElementAt(i, j), r.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that querying positive definiteness before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if matrices cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void isSPD_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new CholeskyDecomposer();
        decomposer.setInputMatrix(createSymmetricPositiveDefiniteMatrix(createLowerFactor()));

        assertThrows(NotAvailableException.class, decomposer::isSPD);
    }

    /**
     * Checks that a symmetric positive definite matrix is reported as such.
     *
     * @throws WrongSizeException    if matrices cannot be created.
     * @throws LockedException       if the decomposer is locked.
     * @throws NotAvailableException if the decomposition is not available.
     * @throws NotReadyException     if the decomposer is not ready.
     * @throws DecomposerException   if the decomposition fails.
     */
    @Test
    void isSPD_whenSymmetricPositiveDefiniteMatrix_returnsTrue() throws WrongSizeException, LockedException,
            NotAvailableException, NotReadyException, DecomposerException {
        final var decomposer = new CholeskyDecomposer();
        decomposer.setInputMatrix(createSymmetricPositiveDefiniteMatrix(createLowerFactor()));

        decomposer.decompose();

        assertTrue(decomposer.isSPD());
    }

    /**
     * Checks that a non-symmetric matrix is not reported as symmetric positive definite.
     *
     * @throws WrongSizeException    if matrices cannot be created.
     * @throws LockedException       if the decomposer is locked.
     * @throws NotAvailableException if the decomposition is not available.
     * @throws NotReadyException     if the decomposer is not ready.
     * @throws DecomposerException   if the decomposition fails.
     */
    @Test
    void isSPD_whenNonSymmetricMatrix_returnsFalse() throws WrongSizeException, LockedException,
            NotAvailableException, NotReadyException, DecomposerException {
        final var decomposer = new CholeskyDecomposer();
        final var m = createSymmetricPositiveDefiniteMatrix(createLowerFactor());
        makeNonSymmetric(m);

        decomposer.setInputMatrix(m);
        decomposer.decompose();

        assertFalse(decomposer.isSPD());
    }

    /**
     * Checks that solving before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if matrices cannot be created.
     * @throws LockedException    if the decomposer is locked.
     */
    @Test
    void solve_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var decomposer = new CholeskyDecomposer();
        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);
        final var b = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        decomposer.setInputMatrix(m);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b));
    }

    /**
     * Checks that the solution of a system with a symmetric positive definite matrix satisfies m * s = b.
     *
     * @throws WrongSizeException  if matrices cannot be created.
     * @throws LockedException     if the decomposer is locked.
     * @throws NonSymmetricPositiveDefiniteMatrixException if the matrix is not positive definite.
     * @throws NotReadyException   if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     * @throws NotAvailableException if the decomposition is not available.
     */
    @Test
    void solve_whenSymmetricPositiveDefiniteMatrix_returnsSolution() throws WrongSizeException, LockedException,
            NonSymmetricPositiveDefiniteMatrixException, NotReadyException, DecomposerException,
            NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var decomposer = new CholeskyDecomposer();

        // Test for symmetric positive definite matrix
        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);

        final var b = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        decomposer.setInputMatrix(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);
        assertTrue(decomposer.isSPD());

        // Check that solution after calling solve matches following equation
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b2.getRows(), b.getRows());
        assertEquals(b2.getColumns(), b.getColumns());
        // check they are equal expect for machine accuracy
        assertTrue(b.equals(b2, ABSOLUTE_ERROR), "m * s must be equal to b");
    }

    /**
     * Checks that solving with a non-symmetric matrix throws
     * {@link NonSymmetricPositiveDefiniteMatrixException}.
     *
     * @throws WrongSizeException  if matrices cannot be created.
     * @throws LockedException     if the decomposer is locked.
     * @throws NotReadyException   if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     */
    @Test
    void solve_whenNonSymmetricMatrix_throwsNonSymmetricPositiveDefiniteMatrixException()
            throws WrongSizeException, LockedException, NotReadyException, DecomposerException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var decomposer = new CholeskyDecomposer();

        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);
        final var b = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        // Test for non-symmetric positive definite matrices
        // we build a non-symmetric positive definite matrix using m
        makeNonSymmetric(m);

        decomposer.setInputMatrix(m);
        decomposer.decompose();
        assertThrows(NonSymmetricPositiveDefiniteMatrixException.class, () -> decomposer.solve(b));
    }

    /**
     * Checks that solving with a parameters matrix having a different number of rows than the input matrix
     * throws {@link WrongSizeException}.
     *
     * @throws WrongSizeException  if matrices cannot be created.
     * @throws LockedException     if the decomposer is locked.
     * @throws NotReadyException   if the decomposer is not ready.
     * @throws DecomposerException if the decomposition fails.
     */
    @Test
    void solve_whenWrongRowsInParametersMatrix_throwsWrongSizeException() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var decomposer = new CholeskyDecomposer();

        final var initL = DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(initL);

        // Test for parameters matrix b with different number of rows than input
        // matrix m
        final var b = Matrix.createWithUniformRandomValues(rows + 1, columns, MIN_RANDOM_VALUE,
                MAX_RANDOM_VALUE);

        decomposer.setInputMatrix(m);
        decomposer.decompose();
        assertThrows(WrongSizeException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that solving resizes the result matrix when it has a wrong size.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void solve_whenResultHasWrongSize_resizesResult() throws AlgebraException {
        final var decomposer = new CholeskyDecomposer(createSquareMatrix());
        decomposer.decompose();
        final var b = new Matrix(SQUARE_SIZE, 1);
        final var result = new Matrix(1, 1);

        decomposer.solve(b, result);

        assertEquals(SQUARE_SIZE, result.getRows());
    }

    /**
     * Creates a random matrix with random size.
     *
     * @return a random matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        return Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
    }

    /**
     * Creates a random lower triangular factor of random size.
     *
     * @return a lower triangular matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createLowerFactor() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        return DecomposerHelper.getLeftLowerTriangulatorFactor(rows);
    }

    /**
     * Creates a symmetric positive definite matrix from a lower triangular factor.
     *
     * @param lowerFactor lower triangular factor.
     * @return a symmetric positive definite matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createSymmetricPositiveDefiniteMatrix(final Matrix lowerFactor)
            throws WrongSizeException {
        return DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(lowerFactor);
    }

    /**
     * Makes the provided square matrix non-symmetric by modifying its upper triangular part.
     *
     * @param m matrix to be modified.
     */
    private static void makeNonSymmetric(final Matrix m) {
        final var rows = m.getRows();
        for (var v = 0; v < rows; v++) {
            for (var u = 0; u < v; u++) {
                m.setElementAt(u, v, m.getElementAt(v, u) + ASYMMETRY_OFFSET);
            }
        }
    }

    /**
     * Creates a small well-conditioned square matrix.
     *
     * @return a new square matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createSquareMatrix() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        m.setSubmatrix(0, 0, SQUARE_SIZE - 1, SQUARE_SIZE - 1, SQUARE_VALUES, false);
        return m;
    }
}
