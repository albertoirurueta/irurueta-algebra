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
 * Tests {@link EconomyQRDecomposer}.
 */
class EconomyQRDecomposerTest {

    /**
     * Minimum number of rows of random matrices.
     */
    private static final int MIN_ROWS = 3;

    /**
     * Maximum number of rows of random matrices.
     */
    private static final int MAX_ROWS = 50;

    /**
     * Minimum number of columns of random matrices.
     */
    private static final int MIN_COLUMNS = 3;

    /**
     * Maximum number of columns of random matrices.
     */
    private static final int MAX_COLUMNS = 50;

    /**
     * Margin added to the number of rows and columns of matrices used in factor and rank tests.
     */
    private static final int SIZE_MARGIN = 2;

    /**
     * Margin added to the maximum number of rows of tall matrices used in rank and orthogonality tests.
     */
    private static final int TALL_ROWS_MARGIN = 3;

    /**
     * Margin added to the number of rows of linear systems of equations.
     */
    private static final int SYSTEM_ROWS_MARGIN = 3;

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
    private static final double ROUND_ERROR = 1e-3;

    /**
     * Absolute error used when comparing solutions of linear systems of equations.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Relative error used when checking approximate solutions of overdetermined systems.
     */
    private static final double RELATIVE_ERROR_OVERDETERMINED = 0.35;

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
        final var decomposer = new EconomyQRDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.QR_ECONOMY_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that a decomposer created with an input matrix is ready and keeps that matrix.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenInputMatrix_isReadyAndKeepsMatrix() throws WrongSizeException {
        final var m = createRandomMatrix();

        final var decomposer = new EconomyQRDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.QR_ECONOMY_DECOMPOSITION, decomposer.getDecomposerType());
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

        final var decomposer = new EconomyQRDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.QR_ECONOMY_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that decomposition becomes unavailable when a new input matrix is set after decomposing.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     * @throws NotReadyException  never happens.
     */
    @Test
    void setInputMatrix_whenAlreadyDecomposed_invalidatesDecomposition() throws WrongSizeException,
            LockedException, NotReadyException {
        final var m = createRandomMatrix();

        final var decomposer = new EconomyQRDecomposer();
        assertEquals(DecomposerType.QR_ECONOMY_DECOMPOSITION, decomposer.getDecomposerType());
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

        // When setting a new input matrix, decomposition becomes unavailable and
        // must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
    }

    /**
     * Verifies that a matrix is decomposed so that Q * R equals the input matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void decompose_whenValidMatrix_decomposesIntoQAndR() throws WrongSizeException, NotReadyException,
            LockedException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + 1);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new EconomyQRDecomposer(m);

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
                assertEquals(m.getElementAt(i, j), m2.getElementAt(i, j), ROUND_ERROR);
            }
        }
    }

    /**
     * Verifies that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new EconomyQRDecomposer();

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
        final var decomposer = new EconomyQRDecomposer(createRankMatrix());

        assertThrows(NotAvailableException.class, decomposer::isFullRank);
    }

    /**
     * Verifies that a negative rounding error throws {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     * @throws NotReadyException  never happens.
     */
    @Test
    void isFullRank_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            LockedException, NotReadyException {
        final var decomposer = new EconomyQRDecomposer(createRankMatrix());
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.isFullRank(NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a non-singular matrix is reported to have full rank.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isFullRank_whenNonSingularMatrix_returnsTrue() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        // Test for any rectangular or square matrix that a matrix has full rank
        final var decomposer = new EconomyQRDecomposer(createRankMatrix());
        decomposer.decompose();

        assertTrue(decomposer.isFullRank(ROUND_ERROR));
    }

    /**
     * Verifies that a singular square matrix is reported not to have full rank.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isFullRank_whenSingularSquareMatrix_returnsFalse() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        final var rows = randomRankRows();

        // Test false case only for square matrix, for other sizes unreliable
        // results might be obtained because of rounding error
        final var m = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        assertFalse(decomposer.isFullRank(ROUND_ERROR));
    }

    /**
     * Verifies that a matrix having fewer rows than columns throws {@link WrongSizeException} when checking its
     * rank.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     * @throws NotReadyException  never happens.
     */
    @Test
    void isFullRank_whenFewerRowsThanColumns_throwsWrongSizeException() throws WrongSizeException,
            LockedException, NotReadyException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        // Try for a matrix having less rows than columns to force
        // WrongSizeException
        final var m = DecomposerHelper.getNonSingularMatrixInstance(columns, rows);
        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, decomposer::isFullRank);
    }

    /**
     * Verifies that retrieving H before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void getH_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new EconomyQRDecomposer(createFactorMatrix());

        assertThrows(NotAvailableException.class, decomposer::getH);
    }

    /**
     * Verifies that H has the size of the input matrix and zeros above its main diagonal.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getH_whenDecomposed_returnsLowerTrapezoidalMatrix() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SIZE_MARGIN, MAX_ROWS + SIZE_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var decomposer = new EconomyQRDecomposer(m);

        decomposer.decompose();
        final var h = decomposer.getH();

        assertEquals(h.getRows(), rows);
        assertEquals(h.getColumns(), columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i < j) {
                    assertEquals(0.0, h.getElementAt(i, j), 0.0);
                }
            }
        }
    }

    /**
     * Verifies that retrieving R before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void getR_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var decomposer = new EconomyQRDecomposer(createFactorMatrix());

        assertThrows(NotAvailableException.class, decomposer::getR);
    }

    /**
     * Verifies that R is a square upper triangular matrix having as many rows as columns has the input matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getR_whenDecomposed_returnsUpperTriangularMatrix() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SIZE_MARGIN, MAX_ROWS + SIZE_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var decomposer = new EconomyQRDecomposer(m);

        decomposer.decompose();
        final var r = decomposer.getR();

        assertEquals(r.getRows(), columns);
        assertEquals(r.getColumns(), columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < columns; i++) {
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
        final var decomposer = new EconomyQRDecomposer(createFactorMatrix());

        assertThrows(NotAvailableException.class, decomposer::getQ);
    }

    /**
     * Verifies that Q has orthonormal columns when decomposing a matrix having more rows than columns.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getQ_whenTallMatrix_returnsOrthonormalColumns() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        // Test for non-square matrix having rows > columns
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var decomposer = new EconomyQRDecomposer(m);

        decomposer.decompose();
        final var q = decomposer.getQ();

        assertEquals(q.getRows(), rows);
        assertEquals(q.getColumns(), columns);

        assertIdentityProduct(q, columns);
    }

    /**
     * Verifies that Q is orthogonal when decomposing a square matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getQ_whenSquareMatrix_returnsOrthogonalMatrix() throws WrongSizeException, LockedException,
            NotReadyException, NotAvailableException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        // Test for square matrix
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var decomposer = new EconomyQRDecomposer(m);

        decomposer.decompose();
        final var q = decomposer.getQ();

        assertEquals(q.getRows(), rows);
        assertEquals(q.getColumns(), rows);

        assertIdentityProduct(q, rows);
    }

    /**
     * Verifies that a matrix having fewer rows than columns throws {@link WrongSizeException} when retrieving Q.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     * @throws NotReadyException  never happens.
     */
    @Test
    void getQ_whenFewerRowsThanColumns_throwsWrongSizeException() throws WrongSizeException, LockedException,
            NotReadyException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        // Test for matrix having rows < columns (Throws WrongSizeException)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(columns, rows);
        final var decomposer = new EconomyQRDecomposer(m);

        // Force NotAvailableException
        assertThrows(NotAvailableException.class, decomposer::getQ);

        decomposer.decompose();

        // Force WrongSizeException
        assertThrows(WrongSizeException.class, decomposer::getQ);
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

        final var decomposer = new EconomyQRDecomposer(m);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that solving a square system with a negative rounding error throws
     * {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws NotReadyException  never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void solve_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            NotReadyException, LockedException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a square system is solved so that the product of the matrix and the solution equals the
     * parameters matrix.
     *
     * @throws WrongSizeException           if a matrix cannot be created.
     * @throws RankDeficientMatrixException never happens.
     * @throws NotReadyException            never happens.
     * @throws LockedException              never happens.
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenSquareSystem_returnsSolution() throws WrongSizeException, RankDeficientMatrixException,
            NotReadyException, LockedException, NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b2.getRows(), b.getRows());
        assertEquals(b2.getColumns(), b.getColumns());

        for (var j = 0; j < b2.getColumns(); j++) {
            for (var i = 0; i < b2.getRows(); i++) {
                assertEquals(b.getElementAt(i, j), b2.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Verifies that an overdetermined system with a negative rounding error throws
     * {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws NotReadyException  never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void solve_whenOverdeterminedSystemAndNegativeRoundingError_throwsIllegalArgumentException()
            throws WrongSizeException, NotReadyException, LockedException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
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
     * @throws NotAvailableException        never happens.
     */
    @Test
    void solve_whenOverdeterminedSystem_returnsApproximateSolution() throws WrongSizeException,
            RankDeficientMatrixException, NotReadyException, LockedException, NotAvailableException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b2.getRows(), b.getRows());
        assertEquals(b2.getColumns(), b.getColumns());

        var valid = 0;
        final var total = b2.getColumns() * b2.getRows();
        for (var j = 0; j < b2.getColumns(); j++) {
            for (var i = 0; i < b2.getRows(); i++) {
                final var relError = Math.abs(RELATIVE_ERROR_OVERDETERMINED * b2.getElementAt(i, j));
                if (Math.abs(b2.getElementAt(i, j) - b.getElementAt(i, j)) < relError) {
                    valid++;
                }
            }
        }

        assertTrue((double) valid / (double) total > VALID_RATIO,
                "Too few elements are close to expected values");
    }

    /**
     * Verifies that a matrix having fewer rows than columns throws {@link WrongSizeException} when solving a
     * system, and {@link IllegalArgumentException} when using a negative rounding error.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws NotReadyException  never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void solve_whenFewerRowsThanColumns_throwsWrongSizeException() throws WrongSizeException, NotReadyException,
            LockedException {
        final var sizes = randomSystemSizes();

        // Try for matrix having rows < columns (Throws WrongSizeException)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.columns(), sizes.rows());
        final var b = createParameters(sizes.columns(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        // Force IllegalArgumentException
        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR));

        // Force WrongSizeException
        assertThrows(WrongSizeException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that a parameters matrix having a different number of rows than the input matrix throws
     * {@link WrongSizeException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws NotReadyException  never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void solve_whenParametersHaveDifferentRows_throwsWrongSizeException() throws WrongSizeException,
            NotReadyException, LockedException {
        final var sizes = randomSystemSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.columns(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that a rank deficient square matrix throws {@link RankDeficientMatrixException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws NotReadyException  never happens.
     * @throws LockedException    never happens.
     */
    @Test
    void solve_whenRankDeficientSquareMatrix_throwsRankDeficientMatrixException() throws WrongSizeException,
            NotReadyException, LockedException {
        final var sizes = randomSystemSizes();

        // Test for rank deficient matrix only for squared matrices
        // (for other sizes, rank deficiency might not be detected and solve
        // method would execute)
        final var m = DecomposerHelper.getSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new EconomyQRDecomposer(m);
        decomposer.decompose();

        assertThrows(RankDeficientMatrixException.class, () -> decomposer.solve(b, ROUND_ERROR));
    }

    /**
     * Verifies that a well-conditioned square matrix is full rank when using the default rounding error.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void isFullRank_whenDefaultRoundingError_returnsTrue() throws AlgebraException {
        final var decomposer = new EconomyQRDecomposer(createSquareMatrix());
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
     * Generates a random number of rows for matrices used in rank tests.
     *
     * @return number of rows.
     */
    private static int randomRankRows() {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        return randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);
    }

    /**
     * Creates a random non-singular matrix having more rows than columns, to be used in rank tests.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRankMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + TALL_ROWS_MARGIN);

        return DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
    }

    /**
     * Creates a random non-singular matrix to be used in factor tests.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createFactorMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SIZE_MARGIN, MAX_ROWS + SIZE_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SIZE_MARGIN, MAX_COLUMNS + SIZE_MARGIN);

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
        final var rows = randomizer.nextInt(MIN_ROWS + SYSTEM_ROWS_MARGIN, MAX_ROWS + SYSTEM_ROWS_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS, rows - 1);
        final var columnsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        return new SystemSizes(rows, columns, columnsB);
    }

    /**
     * Asserts that the product of the transpose of provided matrix by itself is similar to the identity.
     *
     * @param q    matrix to be checked.
     * @param size expected number of rows and columns of the product.
     * @throws WrongSizeException if a matrix cannot be created.
     */
    private static void assertIdentityProduct(final Matrix q, final int size) throws WrongSizeException {
        // Q is an orthogonal matrix, which means that Q * Q' = I
        final var qTransposed = q.transposeAndReturnNew();

        final var test = qTransposed.multiplyAndReturnNew(q);

        assertEquals(test.getRows(), size);
        assertEquals(test.getColumns(), size);

        // Check that test is similar to identity
        for (var j = 0; j < size; j++) {
            for (var i = 0; i < size; i++) {
                if (i == j) {
                    assertEquals(1.0, test.getElementAt(i, j), ROUND_ERROR);
                } else {
                    assertEquals(0.0, test.getElementAt(i, j), ROUND_ERROR);
                }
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
