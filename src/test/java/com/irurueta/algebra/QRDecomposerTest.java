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
 * Tests {@link QRDecomposer}.
 */
class QRDecomposerTest {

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
     * Upper margin of the number of rows of tall matrices, so that they always have more rows than columns.
     */
    private static final int TALL_ROWS_MARGIN = 2;

    /**
     * Margin added to the column range of matrices used for rank and factor tests.
     */
    private static final int FACTOR_COLUMNS_MARGIN = 2;

    /**
     * Margin added to the row range of matrices used for factor tests.
     */
    private static final int FACTOR_ROWS_MARGIN = 4;

    /**
     * Margin added to the row range of matrices used for rank tests.
     */
    private static final int RANK_ROWS_MARGIN = 3;

    /**
     * Minimum number of rows of linear systems of equations.
     */
    private static final int MIN_SYSTEM_ROWS = MIN_ROWS + 4;

    /**
     * Maximum number of rows of linear systems of equations.
     */
    private static final int MAX_SYSTEM_ROWS = MAX_ROWS + 2;

    /**
     * Minimum number of columns of overdetermined linear systems of equations.
     */
    private static final int MIN_SYSTEM_COLUMNS = MIN_COLUMNS + 2;

    /**
     * Minimum value of random matrix elements.
     */
    private static final double MIN_RANDOM_VALUE = 0.0;

    /**
     * Minimum value of random elements of parameters matrices of linear systems of equations.
     */
    private static final double MIN_RANDOM_VALUE2 = 1.0;

    /**
     * Maximum value of random matrix elements.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Absolute error used when comparing values obtained from decompositions.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Relative error used when checking approximate solutions of overdetermined systems.
     */
    private static final double RELATIVE_ERROR = 0.35;

    /**
     * Minimum ratio of elements that must be within the relative error for an approximate solution to be valid.
     */
    private static final double VALID_RATIO = 0.25;

    /**
     * Invalid (negative) rounding error.
     */
    private static final double NEGATIVE_ROUND_ERROR = -1.0;

    /**
     * Number of rows and columns of the small square matrices used by the error handling tests.
     */
    private static final int SQUARE_SIZE = 3;

    /**
     * Values, in row order, of a small well-conditioned symmetric positive definite square matrix.
     */
    private static final double[] SQUARE_VALUES = {4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0};

    /**
     * Verifies that a decomposer created without arguments is not ready and has no decomposition.
     */
    @Test
    void constructor_whenNoArguments_isNotReady() {
        final var decomposer = new QRDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.QR_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that a decomposer created with an input matrix is ready and keeps that matrix.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenInputMatrix_isReadyAndKeepsMatrix() throws WrongSizeException {
        final var m = createRandomMatrix();

        final var decomposer = new QRDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.QR_DECOMPOSITION, decomposer.getDecomposerType());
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

        final var decomposer = new QRDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.QR_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that decomposition becomes unavailable when a new input matrix is set after decomposing.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws LockedException     never happens.
     * @throws NotReadyException   never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void setInputMatrix_whenAlreadyDecomposed_invalidatesDecomposition() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException {

        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new QRDecomposer();
        assertEquals(DecomposerType.QR_DECOMPOSITION, decomposer.getDecomposerType());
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

        // when setting a new input matrix, decomposition becomes unavailable and
        // must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
    }

    /**
     * Verifies that a matrix having more rows than columns is decomposed so that Q * R equals the input matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void decompose_whenTallMatrix_decomposesIntoQAndR() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {

        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new QRDecomposer(m);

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
        final var q = decomposer.getQ();
        final var r = decomposer.getR();

        final var m2 = q.multiplyAndReturnNew(r);

        assertEquals(m.getRows(), m2.getRows());
        assertEquals(m.getColumns(), m2.getColumns());
        for (var j = 0; j < m2.getColumns(); j++) {
            for (var i = 0; i < m2.getRows(); i++) {
                assertEquals(m2.getElementAt(i, j), m.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Verifies that a matrix having more columns than rows throws {@link DecomposerException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void decompose_whenMoreColumnsThanRows_throwsDecomposerException() throws WrongSizeException, LockedException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        final var m = Matrix.createWithUniformRandomValues(columns, rows, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new QRDecomposer(m);

        assertThrows(DecomposerException.class, decomposer::decompose);
    }

    /**
     * Verifies that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new QRDecomposer();

        assertThrows(NotReadyException.class, decomposer::decompose);
    }

    /**
     * Verifies that checking the rank before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void isFullRank_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new QRDecomposer(createRankMatrix());

        assertThrows(NotAvailableException.class, decomposer::isFullRank);
    }

    /**
     * Verifies that a negative rounding error throws {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws LockedException     never happens.
     * @throws NotReadyException   never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void isFullRank_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException {
        final var decomposer = new QRDecomposer(createRankMatrix());
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.isFullRank(NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a non-singular matrix is reported to have full rank.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isFullRank_whenNonSingularMatrix_returnsTrue() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        // Test for any rectangular or square matrix that a matrix has full rank
        final var decomposer = new QRDecomposer(createRankMatrix());
        decomposer.decompose();

        assertTrue(decomposer.isFullRank(ABSOLUTE_ERROR));
    }

    /**
     * Verifies that a singular square matrix is reported not to have full rank.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isFullRank_whenSingularSquareMatrix_returnsFalse() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + RANK_ROWS_MARGIN);

        // Test false case only for square matrix, for other sizes unreliable
        // results might be obtained because of rounding error
        final var m = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertFalse(decomposer.isFullRank(ABSOLUTE_ERROR));
    }

    /**
     * Verifies that retrieving R before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void getR_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new QRDecomposer(createFactorMatrix());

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
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN,
                MAX_COLUMNS + FACTOR_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + FACTOR_ROWS_MARGIN);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var decomposer = new QRDecomposer(m);

        decomposer.decompose();
        final var r = decomposer.getR();

        assertEquals(rows, r.getRows());
        assertEquals(columns, r.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i > j) {
                    assertEquals(0.0, r.getElementAt(i, j), ABSOLUTE_ERROR);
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
        final var decomposer = new QRDecomposer(createFactorMatrix());

        assertThrows(NotAvailableException.class, decomposer::getQ);
    }

    /**
     * Verifies that Q is orthogonal when decomposing a non-square matrix having more rows than columns.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getQ_whenTallMatrix_returnsOrthogonalMatrix() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {

        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN,
                MAX_COLUMNS + FACTOR_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + FACTOR_ROWS_MARGIN);

        // Test for non-square matrix having rows > columns
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var decomposer = new QRDecomposer(m);

        decomposer.decompose();

        assertOrthogonal(decomposer.getQ(), rows);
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
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN,
                MAX_COLUMNS + FACTOR_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + FACTOR_ROWS_MARGIN);

        // Test for square matrix
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var decomposer = new QRDecomposer(m);

        decomposer.decompose();

        assertOrthogonal(decomposer.getQ(), rows);
    }

    /**
     * Verifies that solving a system before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that solving a system with a negative rounding error throws {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     */
    @Test
    void solve_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a square system is solved so that the product of the matrix and the solution keeps the
     * size of the parameters matrix.
     *
     * @throws WrongSizeException           if a matrix cannot be created.
     * @throws RankDeficientMatrixException never happens.
     * @throws NotReadyException            never happens.
     * @throws LockedException              never happens.
     * @throws DecomposerException          never happens.
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenSquareSystem_returnsSolution() throws WrongSizeException, RankDeficientMatrixException,
            NotReadyException, LockedException, DecomposerException, NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);

        // Check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());

        assertTrue(b.equals(b, ABSOLUTE_ERROR), "Matrix is not equal to itself");
    }

    /**
     * Verifies that an overdetermined system with a negative rounding error throws
     * {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenOverdeterminedSystemAndNegativeRoundingError_throwsIllegalArgumentException()
            throws WrongSizeException, NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that an overdetermined system is approximately solved.
     *
     * @throws WrongSizeException           if a matrix cannot be created.
     * @throws RankDeficientMatrixException never happens.
     * @throws NotReadyException            never happens.
     * @throws LockedException              never happens.
     * @throws DecomposerException          never happens.
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenOverdeterminedSystem_returnsApproximateSolution() throws WrongSizeException,
            RankDeficientMatrixException, NotReadyException, LockedException, DecomposerException,
            NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());

        assertApproximatelyEqual(b, b2);
    }

    /**
     * Verifies that a parameters matrix having a different number of rows than the input matrix throws
     * {@link WrongSizeException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenParametersHaveDifferentRows_throwsWrongSizeException() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.columns(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that a rank deficient square matrix throws {@link RankDeficientMatrixException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenRankDeficientSquareMatrix_throwsRankDeficientMatrixException() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();

        // Test for Rank deficient matrix only for squared matrices
        // (for other sizes, rank deficiency might not be detected and solve
        // method would execute)
        final var m = DecomposerHelper.getSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(RankDeficientMatrixException.class, () -> decomposer.solve(b, ABSOLUTE_ERROR));
    }

    /**
     * Verifies that solving a system into a result matrix before decomposing throws
     * {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, s));
    }

    /**
     * Verifies that solving a system into a result matrix with a negative rounding error throws
     * {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenResultProvidedAndNegativeRoundingError_throwsIllegalArgumentException()
            throws WrongSizeException, NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR, s));
    }

    /**
     * Verifies that a square system is solved into the provided result matrix.
     *
     * @throws WrongSizeException           if a matrix cannot be created.
     * @throws RankDeficientMatrixException never happens.
     * @throws NotReadyException            never happens.
     * @throws LockedException              never happens.
     * @throws DecomposerException          never happens.
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenResultProvidedAndSquareSystem_storesSolution() throws WrongSizeException,
            RankDeficientMatrixException, NotReadyException, LockedException, DecomposerException,
            NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        decomposer.solve(b, s);

        // Check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());

        assertTrue(b.equals(b, ABSOLUTE_ERROR), "Matrix is not equal to itself");
    }

    /**
     * Verifies that an overdetermined system with a result matrix and a negative rounding error throws
     * {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenResultProvidedAndOverdeterminedSystemWithNegativeRoundingError_throwsIllegalArgumentException()
            throws WrongSizeException, NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.columns(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR, s));
    }

    /**
     * Verifies that an overdetermined system is approximately solved into the provided result matrix.
     *
     * @throws WrongSizeException           if a matrix cannot be created.
     * @throws RankDeficientMatrixException never happens.
     * @throws NotReadyException            never happens.
     * @throws LockedException              never happens.
     * @throws DecomposerException          never happens.
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenResultProvidedAndOverdeterminedSystem_storesApproximateSolution() throws WrongSizeException,
            RankDeficientMatrixException, NotReadyException, LockedException, DecomposerException,
            NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.columns(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        decomposer.solve(b, s);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());

        assertApproximatelyEqual(b, b2);
    }

    /**
     * Verifies that a parameters matrix having a different number of rows than the input matrix throws
     * {@link WrongSizeException} when a result matrix is provided.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenResultProvidedAndParametersHaveDifferentRows_throwsWrongSizeException()
            throws WrongSizeException, NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.columns(), sizes.columnsB());
        final var s = new Matrix(sizes.columns(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b, s));
    }

    /**
     * Verifies that a rank deficient square matrix throws {@link RankDeficientMatrixException} when a result
     * matrix is provided.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenResultProvidedAndRankDeficientSquareMatrix_throwsRankDeficientMatrixException()
            throws WrongSizeException, NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSystemSizes();

        // Test for Rank deficient matrix only for squared matrices
        // (for other sizes, rank deficiency might not be detected and solve
        // method would execute)
        final var m = DecomposerHelper.getSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = new Matrix(sizes.rows(), sizes.columnsB());

        final var decomposer = new QRDecomposer(m);
        decomposer.decompose();

        assertThrows(RankDeficientMatrixException.class, () -> decomposer.solve(b, ABSOLUTE_ERROR, s));
    }

    /**
     * Verifies that a well-conditioned square matrix is full rank when using the default rounding error.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void isFullRank_whenDefaultRoundingError_returnsTrue() throws AlgebraException {
        final var decomposer = new QRDecomposer(createSquareMatrix());
        decomposer.decompose();

        assertTrue(decomposer.isFullRank());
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
     * Creates a random non-singular matrix having at least as many rows as columns, to be used in rank tests.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRankMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + RANK_ROWS_MARGIN);

        return DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
    }

    /**
     * Creates a random non-singular matrix having more rows than columns, to be used in factor tests.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createFactorMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + FACTOR_COLUMNS_MARGIN,
                MAX_COLUMNS + FACTOR_COLUMNS_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + FACTOR_ROWS_MARGIN);

        return DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
    }

    /**
     * Creates a random parameters matrix of a linear system of equations.
     *
     * @param rows    number of rows.
     * @param columns number of columns.
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createParameters(final int rows, final int columns) throws WrongSizeException {
        return Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE2, MAX_RANDOM_VALUE);
    }

    /**
     * Generates random sizes for a linear system of equations.
     *
     * @return generated sizes.
     */
    private static SystemSizes randomSystemSizes() {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_SYSTEM_ROWS, MAX_SYSTEM_ROWS);
        final var columns = randomizer.nextInt(MIN_SYSTEM_COLUMNS, rows - 1);
        final var columnsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        return new SystemSizes(rows, columns, columnsB);
    }

    /**
     * Asserts that provided matrix is orthogonal (Q * Q' = I) and has the expected size.
     *
     * @param q    matrix to be checked.
     * @param size expected number of rows and columns.
     * @throws WrongSizeException if a matrix cannot be created.
     */
    private static void assertOrthogonal(final Matrix q, final int size) throws WrongSizeException {
        assertEquals(size, q.getRows());
        assertEquals(size, q.getColumns());

        // Q is an orthogonal matrix, which means that Q * Q' = I
        final var qTransposed = q.transposeAndReturnNew();

        final var test = qTransposed.multiplyAndReturnNew(q);

        assertEquals(size, test.getRows());
        assertEquals(size, test.getColumns());

        // Check that test is similar to identity
        assertTrue(test.equals(Matrix.identity(size, size), ABSOLUTE_ERROR), "Q is not orthogonal");
    }

    /**
     * Asserts that at least {@link #VALID_RATIO} of the elements of the actual matrix are within
     * {@link #RELATIVE_ERROR} of the expected matrix.
     *
     * @param expected expected matrix.
     * @param actual   actual matrix.
     */
    private static void assertApproximatelyEqual(final Matrix expected, final Matrix actual) {
        var valid = 0;
        final var total = actual.getColumns() * actual.getRows();
        for (var j = 0; j < actual.getColumns(); j++) {
            for (var i = 0; i < actual.getRows(); i++) {
                final var relError = Math.abs(RELATIVE_ERROR * actual.getElementAt(i, j));
                if (Math.abs(actual.getElementAt(i, j) - expected.getElementAt(i, j)) < relError) {
                    valid++;
                }
            }
        }

        assertTrue(((double) valid / (double) total) > VALID_RATIO, "Too few elements are close to expected values");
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

    /**
     * Sizes of a random linear system of equations.
     *
     * @param rows     number of rows of the matrix of the system.
     * @param columns  number of columns of an overdetermined system matrix.
     * @param columnsB number of columns of the parameters matrix.
     */
    private record SystemSizes(int rows, int columns, int columnsB) {
    }
}
