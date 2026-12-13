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
 * Tests {@link LUDecomposer}.
 */
class LUDecomposerTest {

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
     * Minimum value of random matrix elements that must not be zero.
     */
    private static final double MIN_NON_ZERO_VALUE = MIN_RANDOM_VALUE + 1.0;

    /**
     * Maximum value of random matrix elements that must not be zero.
     */
    private static final double MAX_NON_ZERO_VALUE = MAX_RANDOM_VALUE + 1.0;

    /**
     * Relative error used when comparing absolute values of pivoted L elements.
     */
    private static final double RELATIVE_ERROR = 1.0;

    /**
     * Absolute error used when comparing values obtained from decompositions.
     */
    private static final double ROUND_ERROR = 1e-3;

    /**
     * Value below which a determinant is considered to be zero.
     */
    private static final double EPSILON = 1e-10;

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
     * Number of rows or columns that is smaller than the one expected by the error handling tests.
     */
    private static final int SHORT_SIZE = 2;

    /**
     * Verifies that a decomposer created without arguments is not ready and has no decomposition.
     */
    @Test
    void constructor_whenNoArguments_isNotReady() {
        final var decomposer = new LUDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.LU_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Verifies that a decomposer created with an input matrix is ready and keeps that matrix.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenInputMatrix_isReadyAndKeepsMatrix() throws WrongSizeException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.LU_DECOMPOSITION, decomposer.getDecomposerType());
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

        final var decomposer = new LUDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.LU_DECOMPOSITION, decomposer.getDecomposerType());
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
    void setInputMatrix_whenAlreadyDecomposed_invalidatesDecomposition() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer();
        assertEquals(DecomposerType.LU_DECOMPOSITION, decomposer.getDecomposerType());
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
     * Verifies that the product of the pivoted L factor and U matches the input matrix with its rows permuted
     * by the pivot.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void decompose_whenUsingPivottedL_reconstructsPermutedInputMatrix() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException, NotAvailableException {

        // works for any rectangular matrix size with rows >= columns
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        // Check using pivoted L
        final var l = decomposer.getPivottedL();
        final var u = decomposer.getU();
        final var pivot = decomposer.getPivot();

        final var m2 = l.multiplyAndReturnNew(u);

        assertEquals(m.getRows(), m2.getRows());
        assertEquals(m.getColumns(), m2.getColumns());
        for (var j = 0; j < m2.getColumns(); j++) {
            for (var i = 0; i < m2.getRows(); i++) {
                final var pivotIndex = pivot[i];
                if (!Double.isNaN(m2.getElementAt(i, j))) {
                    assertEquals(m2.getElementAt(i, j), m.getElementAt(pivotIndex, j), ROUND_ERROR);
                }
            }
        }
    }

    /**
     * Verifies that the product of the L and U factors matches the input matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void decompose_whenUsingL_reconstructsInputMatrix() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {

        // works for any rectangular matrix size with rows >= columns
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        // Check using L : A = L * U
        final var l = decomposer.getL();
        final var u = decomposer.getU();

        final var m2 = l.multiplyAndReturnNew(u);

        assertEquals(m.getRows(), m2.getRows());
        assertEquals(m.getColumns(), m2.getColumns());
        for (var j = 0; j < m2.getColumns(); j++) {
            for (var i = 0; i < m2.getRows(); i++) {
                if (!Double.isNaN(m2.getElementAt(i, j))) {
                    assertEquals(m2.getElementAt(i, j), m.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }
    }

    /**
     * Verifies that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new LUDecomposer();

        assertThrows(NotReadyException.class, decomposer::decompose);
    }

    /**
     * Verifies that checking singularity before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     * @throws LockedException    never happens.
     */
    @Test
    void isSingular_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException, LockedException {
        final var rows = randomSizes().rows();
        final var decomposer = new LUDecomposer(DecomposerHelper.getSingularMatrixInstance(rows, rows));

        assertThrows(NotAvailableException.class, decomposer::isSingular);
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
    void isSingular_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            LockedException, NotReadyException, DecomposerException {
        final var rows = randomSizes().rows();
        final var decomposer = new LUDecomposer(DecomposerHelper.getSingularMatrixInstance(rows, rows));
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.isSingular(NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a singular square matrix is reported as singular.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isSingular_whenSingularSquareMatrix_returnsTrue() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        // Test for square matrix
        final var rows = randomSizes().rows();
        final var decomposer = new LUDecomposer(DecomposerHelper.getSingularMatrixInstance(rows, rows));
        decomposer.decompose();

        assertTrue(decomposer.isSingular());
    }

    /**
     * Verifies that a non-singular square matrix is not reported as singular.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws LockedException       never happens.
     * @throws NotReadyException     never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void isSingular_whenNonSingularSquareMatrix_returnsFalse() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException, NotAvailableException {
        final var rows = randomSizes().rows();
        final var decomposer = new LUDecomposer(DecomposerHelper.getNonSingularMatrixInstance(rows, rows));
        decomposer.decompose();

        assertFalse(decomposer.isSingular());
    }

    /**
     * Verifies that a non-square matrix throws {@link WrongSizeException} when checking singularity.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws LockedException     never happens.
     * @throws NotReadyException   never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void isSingular_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException, LockedException,
            NotReadyException, DecomposerException {
        final var sizes = randomSizes();

        // Test for non-square matrix (Force WrongSizeException
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, decomposer::isSingular);
    }

    /**
     * Verifies that retrieving the pivoted L factor before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getPivottedL_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getPivottedL);
    }

    /**
     * Verifies that the pivoted L factor has the size of the input matrix, zeros above its diagonal and unit
     * magnitude elsewhere.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getPivottedL_whenDecomposed_returnsLowerTriangularMatrix() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException, NotAvailableException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        final var l = decomposer.getPivottedL();

        // Ensure size of l is correct
        assertEquals(l.getRows(), m.getRows());
        assertEquals(l.getColumns(), m.getColumns());

        for (var j = 0; j < l.getColumns(); j++) {
            for (var i = 0; i < l.getRows(); i++) {
                if (j > i) {
                    assertEquals(0.0, l.getElementAt(i, j), ROUND_ERROR);
                } else {
                    assertEquals(1.0, Math.abs(l.getElementAt(i, j)), RELATIVE_ERROR);
                }
            }
        }
    }

    /**
     * Verifies that retrieving the L factor before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getL_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getL);
    }

    /**
     * Verifies that the L factor is the pivoted L factor with its rows permuted by the pivot.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getL_whenDecomposed_returnsPermutedPivottedL() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        final var pivottedL = decomposer.getPivottedL();
        final var l = decomposer.getL();
        final var pivot = decomposer.getPivot();

        assertEquals(l.getRows(), pivottedL.getRows());
        assertEquals(l.getColumns(), pivottedL.getColumns());

        for (var j = 0; j < l.getColumns(); j++) {
            for (var i = 0; i < l.getRows(); i++) {
                final var pivotIndex = pivot[i];
                assertEquals(l.getElementAt(pivotIndex, j), pivottedL.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Verifies that retrieving the U factor before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getU_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getU);
    }

    /**
     * Verifies that the U factor is a square upper triangular matrix having as many rows as columns has the
     * input matrix.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getU_whenDecomposed_returnsUpperTriangularMatrix() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        final var u = decomposer.getU();

        // Ensure size of u is correct
        assertEquals(u.getRows(), m.getColumns());
        assertEquals(u.getColumns(), m.getColumns());

        for (var j = 0; j < u.getColumns(); j++) {
            for (var i = 0; i < u.getRows(); i++) {
                if (i > j) {
                    assertEquals(0.0, u.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }
    }

    /**
     * Verifies that retrieving the pivot before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getPivot_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createRandomMatrix());

        assertThrows(NotAvailableException.class, decomposer::getPivot);
    }

    /**
     * Verifies that the pivot has as many elements as rows has the input matrix and that all of them are valid
     * row indices.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void getPivot_whenDecomposed_returnsValidRowIndices() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var m = createRandomMatrix();

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        final var pivot = decomposer.getPivot();

        final var length = pivot.length;
        assertEquals(m.getRows(), length);

        for (var i = 0; i < length; i++) {
            assertTrue(pivot[i] < length);
        }
    }

    /**
     * Verifies that computing the determinant before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void determinant_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var m = new Matrix(1, 1);
        m.initialize(MIN_NON_ZERO_VALUE);

        final var decomposer = new LUDecomposer(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        assertThrows(NotAvailableException.class, decomposer::determinant);
    }

    /**
     * Verifies that the determinant of a matrix having a single element is that element.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void determinant_whenOneElementMatrix_returnsElement() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var randomizer = new UniformRandomizer();

        // TEST FOR ONE ELEMENT MATRIX (DETERMINANT EQUAL TO THE ELEMENT)
        // Check for matrix of size (1, 1)
        final var m = new Matrix(1, 1);
        m.initialize(randomizer.nextDouble(MIN_NON_ZERO_VALUE, MAX_NON_ZERO_VALUE));

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        final var determinant = decomposer.determinant();

        // Check determinant is equal to element located at (0, 0)
        assertEquals(m.getElementAt(0, 0), determinant, ROUND_ERROR);
    }

    /**
     * Verifies that the determinant of a non-singular square matrix is not zero.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void determinant_whenNonSingularSquareMatrix_returnsNonZero() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var rows = randomSizes().rows();

        // Square matrix
        // TEST FOR NON LD MATRIX (NON_ZERO DETERMINANT)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);

        final var decomposer = new LUDecomposer();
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

        final var determinant = decomposer.determinant();

        // Check that determinant is different of zero (we give a margin of
        // epsilon to take into account possible rounding error
        assertTrue(Math.abs(determinant) > EPSILON, "Determinant must not be zero");
    }

    /**
     * Verifies that the determinant of a singular square matrix is zero.
     *
     * @throws WrongSizeException    if a matrix cannot be created.
     * @throws NotReadyException     never happens.
     * @throws LockedException       never happens.
     * @throws DecomposerException   never happens.
     * @throws NotAvailableException never happens.
     */
    @Test
    void determinant_whenSingularSquareMatrix_returnsZero() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException, NotAvailableException {
        final var rows = randomSizes().rows();

        // TEST FOR LD MATRIX (ZERO DETERMINANT)
        // Initialize matrix with 2 ld rows
        final var m = DecomposerHelper.getSingularMatrixInstance(rows, rows);

        final var decomposer = new LUDecomposer();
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

        final var determinant = decomposer.determinant();

        // Check that determinant is equal to zero (we give a margin of epsilon
        // to take into account possible rounding error
        assertEquals(0.0, determinant, ROUND_ERROR);
    }

    /**
     * Verifies that a non-square matrix throws {@link WrongSizeException} when computing its determinant.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void determinant_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException {
        final var sizes = randomSizes();

        // Test for non square matrix (Force WrongSizeException)
        final var m = Matrix.createWithUniformRandomValues(sizes.rows(), sizes.columns(),
                MIN_NON_ZERO_VALUE, MAX_NON_ZERO_VALUE);

        final var decomposer = new LUDecomposer();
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

        // Force WrongSizeException
        assertThrows(WrongSizeException.class, decomposer::determinant);
    }

    /**
     * Verifies that solving a system with a negative rounding error throws {@link IllegalArgumentException}.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenNegativeRoundingError_throwsIllegalArgumentException() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSizes();
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        // Force IllegalArgumentException
        final var b = createParameters(sizes.rows(), sizes.columnsB());
        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, NEGATIVE_ROUND_ERROR));
    }

    /**
     * Verifies that a square system is solved so that the product of the matrix and the solution equals the
     * parameters matrix.
     *
     * @throws WrongSizeException     if a matrix cannot be created.
     * @throws NotReadyException      never happens.
     * @throws LockedException        never happens.
     * @throws DecomposerException    never happens.
     * @throws NotAvailableException  never happens.
     * @throws SingularMatrixException never happens.
     */
    @Test
    void solve_whenSquareSystem_returnsSolution() throws WrongSizeException, NotReadyException, LockedException,
            DecomposerException, NotAvailableException, SingularMatrixException {
        final var sizes = randomSizes();

        // Try for square matrix
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.rows());

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        final var b = createParameters(sizes.rows(), sizes.columnsB());
        final var s = decomposer.solve(b);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());
        for (var j = 0; j < b2.getColumns(); j++) {
            for (var i = 0; i < b2.getRows(); i++) {
                assertEquals(b.getElementAt(i, j), b2.getElementAt(i, j), ROUND_ERROR);
            }
        }
    }

    /**
     * Verifies that a non-square matrix throws {@link WrongSizeException} when solving a system.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException, NotReadyException,
            LockedException, DecomposerException {
        final var sizes = randomSizes();

        // Try for non-square matrix (Throw WrongSizeException)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(sizes.rows(), sizes.columns());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        // Force WrongSizeException
        assertThrows(WrongSizeException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that a singular square matrix throws {@link SingularMatrixException} when solving a system.
     *
     * @throws WrongSizeException  if a matrix cannot be created.
     * @throws NotReadyException   never happens.
     * @throws LockedException     never happens.
     * @throws DecomposerException never happens.
     */
    @Test
    void solve_whenSingularSquareMatrix_throwsSingularMatrixException() throws WrongSizeException,
            NotReadyException, LockedException, DecomposerException {
        final var sizes = randomSizes();

        // Test for singular square matrix (Throw SingularMatrixException)
        final var m = DecomposerHelper.getSingularMatrixInstance(sizes.rows(), sizes.rows());
        final var b = createParameters(sizes.rows(), sizes.columnsB());

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        assertThrows(SingularMatrixException.class, () -> decomposer.solve(b));
    }

    /**
     * Verifies that retrieving the pivoted L factor into a result matrix before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getPivottedL_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getPivottedL(m));
    }

    /**
     * Verifies that retrieving the L factor into a result matrix before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getL_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getL(m));
    }

    /**
     * Verifies that retrieving the U factor into a result matrix before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getU_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getU(m));
    }

    /**
     * Verifies that solving into a result matrix before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        final var b = new Matrix(SQUARE_SIZE, 1);
        final var result = new Matrix(SQUARE_SIZE, 1);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, ROUND_ERROR, result));
    }

    /**
     * Verifies that solving before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        final var b = new Matrix(SQUARE_SIZE, 1);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, ROUND_ERROR));
    }

    /**
     * Verifies that decomposing a matrix with more columns than rows throws {@link DecomposerException}.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void decompose_whenMoreColumnsThanRows_throwsDecomposerException() throws AlgebraException {
        final var decomposer = new LUDecomposer(new Matrix(SHORT_SIZE, SQUARE_SIZE));

        assertThrows(DecomposerException.class, decomposer::decompose);
    }

    /**
     * Verifies that solving throws {@link WrongSizeException} when the parameters matrix has a wrong number of rows.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void solve_whenParametersHaveWrongRowsAndResultProvided_throwsWrongSizeException() throws AlgebraException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        decomposer.decompose();
        final var wrongB = new Matrix(SHORT_SIZE, 1);
        final var result = new Matrix(SQUARE_SIZE, 1);

        assertThrows(WrongSizeException.class, () -> decomposer.solve(wrongB, ROUND_ERROR, result));
    }

    /**
     * Verifies that solving resizes the result matrix when it has a wrong size.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void solve_whenResultHasWrongSize_resizesResult() throws AlgebraException {
        final var decomposer = new LUDecomposer(createSquareMatrix());
        decomposer.decompose();
        final var b = new Matrix(SQUARE_SIZE, 1);
        final var result = new Matrix(1, 1);

        decomposer.solve(b, ROUND_ERROR, result);

        assertEquals(SQUARE_SIZE, result.getRows());
    }

    /**
     * Creates a random matrix having at least as many rows as columns.
     *
     * @return created matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomMatrix() throws WrongSizeException {
        final var sizes = randomSizes();
        return Matrix.createWithUniformRandomValues(sizes.rows(), sizes.columns(), MIN_RANDOM_VALUE,
                MAX_RANDOM_VALUE);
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
     * Generates random sizes, where the number of rows is not lower than the number of columns.
     *
     * @return generated sizes.
     */
    private static Sizes randomSizes() {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = columns + randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columnsB = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        return new Sizes(rows, columns, columnsB);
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
     * Random sizes of a matrix and of the parameters matrix of a linear system of equations.
     *
     * @param rows     number of rows of the matrix.
     * @param columns  number of columns of the matrix.
     * @param columnsB number of columns of the parameters matrix.
     */
    private record Sizes(int rows, int columns, int columnsB) {
    }
}
