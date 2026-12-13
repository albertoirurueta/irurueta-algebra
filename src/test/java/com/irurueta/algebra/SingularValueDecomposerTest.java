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
 * Tests for {@link SingularValueDecomposer}.
 */
class SingularValueDecomposerTest {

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
     * Minimum value of random matrix elements.
     */
    private static final double MIN_RANDOM_VALUE = 0.0;

    /**
     * Maximum value of random matrix elements.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Minimum number of iterations used in random tests.
     */
    private static final int MIN_ITERS = 2;

    /**
     * Maximum number of iterations used in random tests.
     */
    private static final int MAX_ITERS = 50;

    /**
     * Large relative error used when checking orthogonality diagonals and condition numbers.
     */
    private static final double RELATIVE_ERROR = 3.0;

    /**
     * Relative error tolerated when checking least squares solutions of overdetermined systems.
     */
    private static final double RELATIVE_ERROR_OVERDETERMINED = 0.36;

    /**
     * Absolute error tolerated when comparing floating point values.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Minimum ratio of elements that must be valid when checking overdetermined solutions.
     */
    private static final double VALID_RATIO = 0.15;

    /**
     * Rounding error tolerated when checking orthogonality.
     */
    private static final double ROUND_ERROR = 1e-3;

    /**
     * Value below which singular values are considered to be zero when checking condition numbers.
     */
    private static final double EPS = 1e-12;

    /**
     * Ratio used to bound the smallest singular value of an exactly rank-deficient matrix when
     * a tight convergence tolerance is used.
     */
    private static final double TIGHT_RATIO = 1e-14;

    /**
     * Coefficient of x of the plane z = A * x + B * y + C containing the points of the planar covariance case.
     */
    private static final double PLANE_A = 1.5;

    /**
     * Coefficient of y of the plane z = A * x + B * y + C containing the points of the planar covariance case.
     */
    private static final double PLANE_B = 1.0;

    /**
     * Offset of the plane z = A * x + B * y + C containing the points of the planar covariance case.
     */
    private static final double PLANE_C = -1.0;

    /**
     * Number of coordinates of the points of the planar covariance case.
     */
    private static final int PLANE_DIMENSION = 3;

    /**
     * Fixed (x, y) coordinates of the points used in the planar covariance case. All values are small integers,
     * so that sums and means are exactly representable and the covariance matrix is exactly rank deficient
     * up to the rounding of a few operations.
     */
    private static final double[][] PLANE_POINTS_XY = {
            {0.0, -8.0}, {-6.0, 8.0}, {-3.0, -2.0}, {-2.0, -4.0},
            {5.0, 1.0}, {-8.0, -9.0}, {-6.0, -5.0}, {-10.0, -9.0}
    };

    /**
     * Value of the small singular value of the matrix used to test the effect of a looser tolerance.
     */
    private static final double SMALL_SINGULAR_VALUE = 1e-6;

    /**
     * Rotation angle (in radians) used to turn a diagonal matrix into a full matrix.
     */
    private static final double ROTATION_ANGLE = Math.PI / 6.0;

    /**
     * Factor applied to the ratio of singular values to obtain a tolerance that makes the smallest singular value
     * negligible.
     */
    private static final double LOOSE_EPS_FACTOR = 10.0;

    /**
     * Relative error allowed when comparing the negligible singular value threshold.
     */
    private static final double THRESHOLD_RELATIVE_ERROR = 1e-12;

    /**
     * Relative error allowed when comparing {@link #SMALL_SINGULAR_VALUE} against the small singular value
     * actually obtained from decomposition. Much tighter than {@link #ABSOLUTE_ERROR}, so the assertion
     * actually verifies the magnitude instead of accepting anything close to zero.
     */
    private static final double SMALL_SINGULAR_VALUE_RELATIVE_ERROR = 1e-6;

    /**
     * Number of times random tests are repeated.
     */
    private static final int TIMES = 10;

    /**
     * Factor of the negligible singular value threshold.
     */
    private static final double THRESHOLD_FACTOR = 0.5;

    /**
     * Number of rows and columns of the matrix with a small singular value.
     */
    private static final int SMALL_SINGULAR_MATRIX_SIZE = 2;

    /**
     * Rank of the matrix with a small singular value when the default tolerance is used.
     */
    private static final int SMALL_SINGULAR_MATRIX_RANK = 2;

    /**
     * Epsilon value used as a custom convergence tolerance.
     */
    private static final double CUSTOM_EPS = 1e-8;

    /**
     * Another epsilon value used as a custom convergence tolerance.
     */
    private static final double OTHER_CUSTOM_EPS = 1e-10;

    /**
     * Negative threshold, which is not a valid singular value threshold.
     */
    private static final double INVALID_THRESHOLD = -1.0;

    /**
     * Exclusive upper bound of the random integer used to zero singular values with 50% probability.
     */
    private static final int ZEROING_BOUND = 2;

    /**
     * Offset added to the minimum and maximum number of columns when testing the range space.
     */
    private static final int RANGE_COLUMNS_OFFSET = 3;

    /**
     * Offset added to the maximum number of rows when testing the range space.
     */
    private static final int RANGE_ROWS_OFFSET = 4;

    /**
     * Offset added to the minimum and maximum number of columns when testing the null-space.
     */
    private static final int NULLSPACE_COLUMNS_OFFSET = 2;

    /**
     * Offset added to the maximum number of rows when testing the null-space.
     */
    private static final int NULLSPACE_ROWS_OFFSET = 3;

    /**
     * Offset added to the minimum and maximum number of rows when testing solutions.
     */
    private static final int SOLVE_ROWS_OFFSET = 4;

    /**
     * Offset added to the minimum number of columns when testing solutions.
     */
    private static final int SOLVE_COLUMNS_OFFSET = 2;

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
     * Checks that the default constructor creates a decomposer that is not ready and uses the default number of
     * iterations.
     */
    @Test
    void constructor_whenNoArguments_createsNotReadyDecomposer() {
        final var decomposer = new SingularValueDecomposer();

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.SINGULAR_VALUE_DECOMPOSITION, decomposer.getDecomposerType());
        assertEquals(SingularValueDecomposer.DEFAULT_MAX_ITERS, decomposer.getMaxIterations());
    }

    /**
     * Checks that a matrix set after the default constructor makes the decomposer ready.
     *
     * @throws AlgebraException if the matrix cannot be created or set.
     */
    @Test
    void constructor_whenNoArgumentsAndMatrixSetLater_isReady() throws AlgebraException {
        final var m = createRandomMatrix();

        final var decomposer = new SingularValueDecomposer();
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.SINGULAR_VALUE_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Checks that the constructor receiving the maximum number of iterations stores it and creates a decomposer
     * that is not ready until a matrix is set.
     *
     * @throws AlgebraException if the matrix cannot be created or set.
     */
    @Test
    void constructor_whenMaxIterations_setsMaxIterations() throws AlgebraException {
        final var m = createRandomMatrix();

        final var decomposer = new SingularValueDecomposer(SingularValueDecomposer.DEFAULT_MAX_ITERS + 1);

        assertFalse(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(DecomposerType.SINGULAR_VALUE_DECOMPOSITION, decomposer.getDecomposerType());
        assertEquals(SingularValueDecomposer.DEFAULT_MAX_ITERS + 1, decomposer.getMaxIterations());

        decomposer.setInputMatrix(m);
        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(DecomposerType.SINGULAR_VALUE_DECOMPOSITION, decomposer.getDecomposerType());
    }

    /**
     * Checks that the constructor receiving an input matrix creates a ready decomposer, that decomposing makes the
     * decomposition available and that setting a new matrix discards it.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void constructor_whenInputMatrix_createsReadyDecomposer() throws AlgebraException {
        final var m = createRandomMatrix();

        final var decomposer = new SingularValueDecomposer(m);
        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
        assertEquals(SingularValueDecomposer.DEFAULT_MAX_ITERS, decomposer.getMaxIterations());

        decomposer.decompose();

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertTrue(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());

        // when setting a new input matrix, decomposition becomes unavailable
        // must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
    }

    /**
     * Checks that setting an input matrix makes the decomposer ready and that setting it again discards an
     * available decomposition.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void setInputMatrix_whenMatrixProvided_updatesReadyAndDecompositionState() throws AlgebraException {
        final var m = createRandomMatrix();

        final var decomposer = new SingularValueDecomposer();
        assertEquals(DecomposerType.SINGULAR_VALUE_DECOMPOSITION, decomposer.getDecomposerType());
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

        // when setting a new input matrix, decomposition becomes unavailable
        // and must be recomputed
        decomposer.setInputMatrix(m);

        assertTrue(decomposer.isReady());
        assertFalse(decomposer.isLocked());
        assertFalse(decomposer.isDecompositionAvailable());
        assertEquals(m, decomposer.getInputMatrix());
    }

    /**
     * Checks that decomposing without an input matrix throws {@link NotReadyException}.
     */
    @Test
    void decompose_whenNoInputMatrix_throwsNotReadyException() {
        final var decomposer = new SingularValueDecomposer();

        assertThrows(NotReadyException.class, decomposer::decompose);
    }

    /**
     * Checks that decomposing a random matrix yields a diagonal matrix of descending singular values and that
     * the factors multiply back to the original matrix.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void decompose_whenRandomMatrix_returnsFactorsThatReconstructMatrix() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + 1);

        final var decomposer = new SingularValueDecomposer();

        // randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        decomposer.setInputMatrix(m);
        decomposer.decompose();

        final var u = decomposer.getU();
        final var w = decomposer.getW();
        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // check that w is diagonal with descending singular values
        assertEquals(columns, w.getRows());
        assertEquals(columns, w.getColumns());
        var prevSingularValue = Double.MAX_VALUE;
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < columns; i++) {
                if (i == j) {
                    assertTrue(w.getElementAt(i, j) <= prevSingularValue);
                    prevSingularValue = w.getElementAt(i, j);
                } else {
                    assertEquals(0.0, w.getElementAt(i, j), 0.0);
                }
            }
        }

        final var m2 = u.multiplyAndReturnNew(w.multiplyAndReturnNew(vTrans));

        // check that m2 is equal (except for rounding errors to m
        assertEquals(rows, m2.getRows());
        assertEquals(columns, m2.getColumns());
        assertTrue(m.equals(m2, ABSOLUTE_ERROR), "U * W * V' must be equal to the input matrix");
    }

    /**
     * Checks that the maximum number of iterations defaults to {@link SingularValueDecomposer#DEFAULT_MAX_ITERS},
     * and can be changed before and after decomposing and through the constructor.
     *
     * @throws AlgebraException if the matrix cannot be created or the decomposer is locked.
     */
    @Test
    void getMaxIterations_whenSetBeforeAndAfterDecomposing_returnsConfiguredValue() throws AlgebraException {
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            var maxIters = randomizer.nextInt(MIN_ITERS, MAX_ITERS);
            final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
            final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

            final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

            final var decomposer = new SingularValueDecomposer(m);

            // Check default value
            assertEquals(SingularValueDecomposer.DEFAULT_MAX_ITERS, decomposer.getMaxIterations());

            // Try before decomposing
            decomposer.setMaxIterations(maxIters);
            assertEquals(maxIters, decomposer.getMaxIterations());

            try {
                decomposer.decompose();
            } catch (final DecomposerException ex) {
                continue;
            }

            // Try after decomposing
            maxIters = randomizer.nextInt(MIN_ITERS, MAX_ITERS);
            decomposer.setMaxIterations(maxIters);
            assertEquals(maxIters, decomposer.getMaxIterations());

            // Try on constructor
            final var decomposer2 = new SingularValueDecomposer(m, maxIters);
            assertEquals(maxIters, decomposer2.getMaxIterations());

            break;
        }
    }

    /**
     * Checks that setting a non-positive number of iterations throws {@link IllegalArgumentException}.
     *
     * @throws AlgebraException if the matrix cannot be created.
     */
    @Test
    void setMaxIterations_whenZero_throwsIllegalArgumentException() throws AlgebraException {
        final var m = createRandomMatrix();

        final var decomposer = new SingularValueDecomposer(m, MIN_ITERS);

        assertThrows(IllegalArgumentException.class, () -> decomposer.setMaxIterations(0));
    }

    /**
     * Checks that every constructor sets the default convergence tolerance.
     *
     * @throws WrongSizeException if the random matrix cannot be created.
     */
    @Test
    void getEps_whenAnyConstructor_returnsDefaultTolerance() throws WrongSizeException {
        final var m = Matrix.createWithUniformRandomValues(MIN_ROWS, MIN_COLUMNS, MIN_RANDOM_VALUE,
                MAX_RANDOM_VALUE);

        assertEquals(SingularValueDecomposer.EPS, new SingularValueDecomposer().getEps(), 0.0);
        assertEquals(SingularValueDecomposer.EPS,
                new SingularValueDecomposer(SingularValueDecomposer.DEFAULT_MAX_ITERS + 1).getEps(), 0.0);
        assertEquals(SingularValueDecomposer.EPS, new SingularValueDecomposer(m).getEps(), 0.0);
        assertEquals(SingularValueDecomposer.EPS,
                new SingularValueDecomposer(m, SingularValueDecomposer.DEFAULT_MAX_ITERS + 1).getEps(), 0.0);
    }

    /**
     * Checks that valid convergence tolerances are stored.
     *
     * @throws LockedException if the decomposer is unexpectedly locked.
     */
    @Test
    void setEps_whenValidValue_updatesTolerance() throws LockedException {
        final var decomposer = new SingularValueDecomposer();

        // check default value
        assertEquals(SingularValueDecomposer.EPS, decomposer.getEps(), 0.0);

        // set a valid value
        decomposer.setEps(Math.ulp(1.0));
        assertEquals(Math.ulp(1.0), decomposer.getEps(), 0.0);

        decomposer.setEps(CUSTOM_EPS);
        assertEquals(CUSTOM_EPS, decomposer.getEps(), 0.0);

        // a value just below MAX_EPS is still valid
        decomposer.setEps(SingularValueDecomposer.MAX_EPS - CUSTOM_EPS);
        assertEquals(SingularValueDecomposer.MAX_EPS - CUSTOM_EPS, decomposer.getEps(), 0.0);
    }

    /**
     * Checks that invalid convergence tolerances throw {@link IllegalArgumentException} and the previous value
     * is kept.
     *
     * @throws LockedException if the decomposer is unexpectedly locked.
     */
    @Test
    void setEps_whenInvalidValue_throwsIllegalArgumentExceptionAndKeepsValue() throws LockedException {
        final var decomposer = new SingularValueDecomposer();
        decomposer.setEps(CUSTOM_EPS);

        // force IllegalArgumentException, previous value is kept
        assertThrows(IllegalArgumentException.class, () -> decomposer.setEps(0.0));
        assertThrows(IllegalArgumentException.class, () -> decomposer.setEps(-CUSTOM_EPS));
        assertThrows(IllegalArgumentException.class, () -> decomposer.setEps(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> decomposer.setEps(SingularValueDecomposer.MAX_EPS));
        assertThrows(IllegalArgumentException.class,
                () -> decomposer.setEps(SingularValueDecomposer.MAX_EPS + 1.0));
        assertEquals(CUSTOM_EPS, decomposer.getEps(), 0.0);
    }

    /**
     * Checks that setting the convergence tolerance while locked throws {@link LockedException}, keeps the
     * previous value, and that the value can be changed again once unlocked.
     * The locked state is simulated by setting the protected {@code locked} field of the decomposer, which is
     * accessible because this test lives in the same package as the decomposer. This is deterministic, unlike
     * trying to call {@code setEps} from another thread while {@code decompose} is running.
     *
     * @throws LockedException if the decomposer is unexpectedly locked.
     */
    @Test
    void setEps_whenLocked_throwsLockedExceptionAndKeepsValue() throws LockedException {
        final var decomposer = new SingularValueDecomposer();
        decomposer.setEps(CUSTOM_EPS);

        // force LockedException, previous value is kept
        decomposer.locked = true;
        assertTrue(decomposer.isLocked());
        assertThrows(LockedException.class, () -> decomposer.setEps(OTHER_CUSTOM_EPS));
        assertEquals(CUSTOM_EPS, decomposer.getEps(), 0.0);

        // once unlocked the value can be changed again
        decomposer.locked = false;
        decomposer.setEps(OTHER_CUSTOM_EPS);
        assertEquals(OTHER_CUSTOM_EPS, decomposer.getEps(), 0.0);
    }

    /**
     * Checks that a tighter convergence tolerance resolves the smallest singular value of an exactly
     * rank-deficient symmetric matrix (covariance of points lying on a plane) far below the default accuracy.
     *
     * @throws AlgebraException if the covariance matrix cannot be created or decomposed.
     */
    @Test
    void decompose_whenTighterEps_resolvesSmallestSingularValueBelowDefaultAccuracy() throws AlgebraException {
        final var covariance = planarCovariance();

        // default tolerance only resolves the smallest singular value up to about eps * s[0]
        final var defaultDecomposer = new SingularValueDecomposer(covariance);
        defaultDecomposer.decompose();
        final var defaultS = defaultDecomposer.getSingularValues();
        assertTrue(defaultS[2] > TIGHT_RATIO * defaultS[0]);

        // tight tolerance, default number of iterations must be enough to converge
        final var decomposer = new SingularValueDecomposer(covariance);
        decomposer.setEps(Math.ulp(1.0));
        assertEquals(Math.ulp(1.0), decomposer.getEps(), 0.0);
        assertDoesNotThrow(decomposer::decompose);
        assertTrue(decomposer.isDecompositionAvailable());

        final var s = decomposer.getSingularValues();
        assertTrue(s[0] > 0.0);
        assertTrue(s[2] <= TIGHT_RATIO * s[0]);
        assertTrue(s[2] < defaultS[2]);
    }

    /**
     * Checks that with the default tolerance the negligible singular value threshold follows the default
     * convergence tolerance and a matrix with a small but non-zero singular value has full rank.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getRank_whenDefaultEps_returnsFullRank() throws AlgebraException {
        final var m = rotatedDiagonal();
        final var rows = m.getRows();
        final var columns = m.getColumns();

        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();
        final var s = decomposer.getSingularValues();
        assertEquals(SMALL_SINGULAR_MATRIX_SIZE, s.length);
        assertEquals(1.0, s[0], ABSOLUTE_ERROR);
        assertEquals(SMALL_SINGULAR_VALUE, s[1], SMALL_SINGULAR_VALUE_RELATIVE_ERROR * SMALL_SINGULAR_VALUE);

        final var expectedDefault = THRESHOLD_FACTOR * Math.sqrt(rows + columns + 1.0) * s[0]
                * SingularValueDecomposer.EPS;
        assertEquals(expectedDefault, decomposer.getNegligibleSingularValueThreshold(),
                THRESHOLD_RELATIVE_ERROR * expectedDefault);
        assertEquals(SMALL_SINGULAR_MATRIX_RANK, decomposer.getRank());
        assertEquals(0, decomposer.getNullity());
    }

    /**
     * Checks that the negligible singular value threshold, and hence the rank, follow a looser configured
     * convergence tolerance.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getRank_whenLooserEps_returnsReducedRank() throws AlgebraException {
        final var m = rotatedDiagonal();
        final var rows = m.getRows();
        final var columns = m.getColumns();

        final var decomposer = new SingularValueDecomposer(m);

        // default tolerance
        decomposer.decompose();
        final var s = decomposer.getSingularValues();

        // looser tolerance above the ratio of singular values
        final var looseEps = LOOSE_EPS_FACTOR * s[1] / s[0];
        decomposer.setEps(looseEps);
        decomposer.decompose();
        final var s2 = decomposer.getSingularValues();

        final var expectedLoose = THRESHOLD_FACTOR * Math.sqrt(rows + columns + 1.0) * s2[0] * looseEps;
        assertEquals(expectedLoose, decomposer.getNegligibleSingularValueThreshold(),
                THRESHOLD_RELATIVE_ERROR * expectedLoose);
        assertEquals(1, decomposer.getRank());
        assertEquals(1, decomposer.getNullity());
    }

    /**
     * Checks that U has orthonormal columns: U' * U = I.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getU_whenDecomposed_returnsMatrixWithOrthonormalColumns() throws AlgebraException {
        final var randomizer = new UniformRandomizer();

        // Works for any matrix size
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + 1);

        // Randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var u = decomposer.getU();
        final var uTrans = u.transposeAndReturnNew();

        // Check that U is orthogonal: U' * U = I
        final var ident = uTrans.multiplyAndReturnNew(u);
        assertEquals(rows, u.getRows());
        assertEquals(columns, u.getColumns());
        assertIdentity(ident);
    }

    /**
     * Checks that V is an orthogonal square matrix: V' * V = I.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getV_whenDecomposed_returnsOrthogonalMatrix() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        // Works for any matrix size
        final var row = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // Randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(row, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // Check that V is orthogonal: V' * V = I
        final var ident = vTrans.multiplyAndReturnNew(v);
        assertEquals(columns, v.getRows());
        assertEquals(columns, v.getColumns());
        assertIdentity(ident);
    }

    /**
     * Checks that singular values are non-negative and sorted from largest to smallest.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getSingularValues_whenDecomposed_returnsDescendingNonNegativeValues() throws AlgebraException {
        // Works for any matrix size
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // Randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var singularValues = decomposer.getSingularValues();

        // Check that singular values are ordered from largest to smallest
        assertEquals(singularValues.length, columns);
        for (var i = 1; i < columns; i++) {
            assertTrue(singularValues[i] <= singularValues[i - 1]);
            // Algorithm computes positive singular values
            assertTrue(singularValues[i] >= 0.0);
            assertTrue(singularValues[i - 1] >= 0.0);
        }
    }

    /**
     * Checks that W is a diagonal matrix of descending non-negative singular values and that the version
     * storing the result into a provided matrix returns the same matrix.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getW_whenDecomposed_returnsDiagonalMatrixOfSingularValues() throws AlgebraException {
        // Works for any matrix size
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // Randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var w2 = new Matrix(columns, columns);
        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var w = decomposer.getW();
        decomposer.getW(w2);

        // Check that singular values are ordered from largest to smallest and
        // that W is diagonal
        assertEquals(w.getRows(), columns);
        assertEquals(w.getColumns(), columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < columns; i++) {
                if (i == j) {
                    if (i >= 1) {
                        assertTrue(w.getElementAt(i, j) <= w.getElementAt(i - 1, j - 1));
                        //Algorithm computes positive singular values
                        assertTrue(w.getElementAt(i, j) >= 0.0);
                        assertTrue(w.getElementAt(i - 1, j - 1) >= 0.0);
                    }
                } else {
                    assertEquals(0.0, w.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }

        assertEquals(w, w2);
    }

    /**
     * Checks that providing a result matrix of the wrong size throws {@link WrongSizeException}.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getW_whenWrongSizeResult_throwsWrongSizeException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var m1 = new Matrix(columns + 1, columns);
        assertThrows(WrongSizeException.class, () -> decomposer.getW(m1));
        final var m2 = new Matrix(columns, columns + 1);
        assertThrows(WrongSizeException.class, () -> decomposer.getW(m2));
    }

    /**
     * Checks that the 2-norm obtained from the singular values approximates the square root of the norm of
     * m' * m.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getNorm2_whenDecomposed_returnsApproximatedNorm() throws AlgebraException {
        final var normComputer = new FrobeniusNormComputer();

        // works for any matrix size
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // Randomly initialize m
        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var decomposer = new SingularValueDecomposer(m);

        final var mTrans = m.transposeAndReturnNew();
        final var m2 = mTrans.multiplyAndReturnNew(m);
        final var normFro = Math.sqrt(normComputer.getNorm(m2));

        decomposer.decompose();
        final var norm2 = decomposer.getNorm2();
        assertEquals(norm2, normFro, norm2 * RELATIVE_ERROR_OVERDETERMINED);
    }

    /**
     * Checks that the condition number and its reciprocal are consistent with the singular values.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getConditionNumber_whenDecomposed_isConsistentWithReciprocalConditionNumber() throws AlgebraException {
        // Works for any matrix size
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();
        final var condNumber = decomposer.getConditionNumber();
        final var recCondNumber = decomposer.getReciprocalConditionNumber();
        final var w = decomposer.getSingularValues();

        if (recCondNumber > EPS) {
            assertEquals(condNumber, 1.0 / recCondNumber, condNumber * RELATIVE_ERROR);
        }

        if (w[0] >= EPS && w[columns - 1] >= EPS) {
            assertEquals(w[columns - 1] / w[0], recCondNumber, ABSOLUTE_ERROR);
        }
    }

    /**
     * Checks that the rank equals the number of non-zero singular values of a matrix built with some singular
     * values randomly set to zero.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getRank_whenSomeSingularValuesAreZero_returnsNumberOfNonZeroSingularValues() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + 1);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();
        final var u = decomposer.getU();
        final var w = decomposer.getW();
        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // Randomly set some singular values to zero
        var rank = columns;
        for (var i = 0; i < columns; i++) {
            if (randomizer.nextInt(0, ZEROING_BOUND) == 0) {
                // Set singular value with 50% probability
                w.setElementAt(i, i, 0.0);
                rank--;
            }
        }

        final var m2 = u.multiplyAndReturnNew(w.multiplyAndReturnNew(vTrans));
        decomposer = new SingularValueDecomposer(m2);
        decomposer.decompose();

        assertEquals(decomposer.getRank(), rank);
    }

    /**
     * Checks that the nullity equals the number of zero singular values of a matrix built with some singular
     * values randomly set to zero.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getNullity_whenSomeSingularValuesAreZero_returnsNumberOfZeroSingularValues() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + 1);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();
        final var u = decomposer.getU();
        final var w = decomposer.getW();
        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // Randomly set some singular values to zero
        var nullity = 0;
        for (var i = 0; i < columns; i++) {
            if (randomizer.nextInt(0, ZEROING_BOUND) == 0) {
                // Set singular value with 50% probability
                w.setElementAt(i, i, 0.0);
                nullity++;
            }
        }

        final var m2 = u.multiplyAndReturnNew(w.multiplyAndReturnNew(vTrans));
        decomposer = new SingularValueDecomposer(m2);
        decomposer.decompose();

        assertEquals(decomposer.getNullity(), nullity);
    }

    /**
     * Checks that the range space of a matrix with some singular values randomly set to zero has orthonormal
     * columns and as many columns as the rank, or that {@link NotAvailableException} is thrown when the rank
     * is zero.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getRange_whenSomeSingularValuesAreZero_returnsOrthonormalBasisOrThrowsWhenRankIsZero()
            throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + RANGE_COLUMNS_OFFSET,
                MAX_COLUMNS + RANGE_COLUMNS_OFFSET);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + RANGE_ROWS_OFFSET);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        final var r2 = new Matrix(1, 1);

        decomposer.decompose();
        final var u = decomposer.getU();
        final var w = decomposer.getW();
        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // Randomly set some singular values to zero
        var rank = columns;
        for (var i = 0; i < columns; i++) {
            if (randomizer.nextInt(0, ZEROING_BOUND) == 0) {
                // Set singular value with 50% probability
                w.setElementAt(i, i, 0.0);
                rank--;
            }
        }

        final var m2 = u.multiplyAndReturnNew(w.multiplyAndReturnNew(vTrans));
        final var decomposer2 = new SingularValueDecomposer(m2);
        decomposer2.decompose();

        if (rank == 0) {
            assertThrows(NotAvailableException.class, decomposer2::getRange);
            assertThrows(NotAvailableException.class, () -> decomposer2.getRange(r2));
        } else {
            final var r = decomposer2.getRange();
            decomposer2.getRange(r2);
            final var rTrans = r.transposeAndReturnNew();
            final var ident = rTrans.multiplyAndReturnNew(r);
            assertEquals(rank, r.getColumns());
            assertEquals(rows, r.getRows());
            assertEquals(r2, r);

            assertIdentity(ident);
        }
    }

    /**
     * Checks that the null-space of a matrix with some singular values randomly set to zero has orthonormal
     * columns and as many columns as the nullity, or that {@link NotAvailableException} is thrown when the
     * nullity is zero.
     *
     * @throws AlgebraException if the matrix cannot be created or decomposed.
     */
    @Test
    void getNullspace_whenSomeSingularValuesAreZero_returnsOrthonormalBasisOrThrowsWhenNullityIsZero()
            throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + NULLSPACE_COLUMNS_OFFSET,
                MAX_COLUMNS + NULLSPACE_COLUMNS_OFFSET);
        final var rows = randomizer.nextInt(columns, MAX_ROWS + NULLSPACE_ROWS_OFFSET);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        final var ns2 = new Matrix(1, 1);

        decomposer.decompose();
        final var u = decomposer.getU();
        final var w = decomposer.getW();
        final var v = decomposer.getV();
        final var vTrans = v.transposeAndReturnNew();

        // Randomly set some singular values to zero
        var nullity = 0;
        for (var i = 0; i < columns; i++) {
            if (randomizer.nextInt(0, ZEROING_BOUND) == 0) {
                // Set singular value with 50% probability
                w.setElementAt(i, i, 0.0);
                nullity++;
            }
        }

        final var m2 = u.multiplyAndReturnNew(w.multiplyAndReturnNew(vTrans));

        final var decomposer2 = new SingularValueDecomposer(m2);
        decomposer2.decompose();

        if (nullity == 0) {
            assertThrows(NotAvailableException.class, decomposer2::getNullspace);
            assertThrows(NotAvailableException.class, () -> decomposer2.getNullspace(new Matrix(1, 1)));
        } else {
            final var ns = decomposer2.getNullspace();
            decomposer2.getNullspace(ns2);
            final var nsTrans = ns.transposeAndReturnNew();
            final var ident = nsTrans.multiplyAndReturnNew(ns);
            assertEquals(nullity, ns.getColumns());
            assertEquals(columns, ns.getRows());
            assertEquals(ns2, ns);

            assertIdentity(ident);
        }
    }

    /**
     * Checks that solving a system with a matrix right-hand side before decomposing throws
     * {@link NotAvailableException}.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenMatrixAndNotDecomposed_throwsNotAvailableException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s2 = new Matrix(1, 1);

        final var decomposer = new SingularValueDecomposer(m);

        // Force NotAvailableException
        assertThrows(NotAvailableException.class, () -> decomposer.solve(b));
        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, s2));
    }

    /**
     * Checks that solving a system with a matrix right-hand side and a negative threshold throws
     * {@link IllegalArgumentException}.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenMatrixAndNegativeThreshold_throwsIllegalArgumentException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s2 = new Matrix(1, 1);

        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, INVALID_THRESHOLD));
        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, INVALID_THRESHOLD, s2));
    }

    /**
     * Checks that solving a square system with a matrix right-hand side returns a solution s such that
     * m * s = b.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenMatrixAndSquareSystem_returnsExactSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // Try for square matrix
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s2 = new Matrix(1, 1);

        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);
        decomposer.solve(b, s2);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b.getRows(), b2.getRows());
        assertEquals(b.getColumns(), b2.getColumns());
        assertTrue(b2.equals(b, ROUND_ERROR), "m * s must be equal to b");
        assertEquals(s2, s);
    }

    /**
     * Checks that solving an overdetermined system with a matrix right-hand side returns a least squares
     * solution that is consistent with the result stored in a provided matrix.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenMatrixAndOverdeterminedSystem_returnsLeastSquaresSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SOLVE_COLUMNS_OFFSET, rows - 1);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var b = Matrix.createWithUniformRandomValues(rows, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s2 = new Matrix(1, 1);

        // Try for overdetermined system (rows > columns)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b3 = Matrix.createWithUniformRandomValues(rows, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b3);
        decomposer.solve(b3, s2);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(s);

        assertEquals(b3.getRows(), b2.getRows());
        assertEquals(b3.getColumns(), b2.getColumns());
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

        assertEquals(s, s2);

        assertTrue(((double) valid / (double) total) > VALID_RATIO);
    }

    /**
     * Checks that solving with a matrix right-hand side having a different number of rows than the input matrix
     * throws {@link WrongSizeException}.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenMatrixWithWrongRows_throwsWrongSizeException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SOLVE_COLUMNS_OFFSET, rows - 1);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var s2 = new Matrix(1, 1);

        // Try for b matrix having different number of rows than m (Throws
        // WrongSizeException
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b4 = Matrix.createWithUniformRandomValues(columns, columns2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b4));
        assertThrows(WrongSizeException.class, () -> decomposer.solve(b4, s2));
    }

    /**
     * Checks that solving a system with an array right-hand side before decomposing throws
     * {@link NotAvailableException}.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenArrayAndNotDecomposed_throwsNotAvailableException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s2 = new double[rows];

        final var decomposer = new SingularValueDecomposer(m);

        // Force NotAvailableException
        assertThrows(NotAvailableException.class, () -> decomposer.solve(b));
        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, s2));
    }

    /**
     * Checks that solving a system with an array right-hand side and a negative threshold throws
     * {@link IllegalArgumentException}.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenArrayAndNegativeThreshold_throwsIllegalArgumentException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s2 = new double[rows];

        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, INVALID_THRESHOLD));
        assertThrows(IllegalArgumentException.class, () -> decomposer.solve(b, INVALID_THRESHOLD, s2));
    }

    /**
     * Checks that solving a square system with an array right-hand side returns a solution s such that
     * m * s = b.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenArrayAndSquareSystem_returnsExactSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);

        // Try for square matrix
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s2 = new double[rows];

        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);
        decomposer.solve(b, s2);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(Matrix.newFromArray(s));

        assertEquals(b2.getRows(), b.length);
        assertEquals(1, b2.getColumns());
        assertTrue(b2.equals(Matrix.newFromArray(b), ROUND_ERROR), "m * s must be equal to b");
        assertArrayEquals(s, s2, 0.0);
    }

    /**
     * Checks that solving an overdetermined system with an array right-hand side returns a least squares
     * solution that is consistent with the result stored in a provided array.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenArrayAndOverdeterminedSystem_returnsLeastSquaresSolution() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SOLVE_COLUMNS_OFFSET, rows - 1);

        final var b = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();

        // Try for overdetermined system (rows > columns)
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b3 = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s3 = new double[columns];
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b3);
        decomposer.solve(b3, s3);

        // check that solution after calling solve matches following equation:
        // m * s = b
        final var b2 = m.multiplyAndReturnNew(Matrix.newFromArray(s3));

        assertEquals(b.length, b2.getRows());
        assertEquals(1, b2.getColumns());
        var valid = 0;
        final var total = b2.getColumns() * b2.getRows();
        for (var j = 0; j < b2.getColumns(); j++) {
            for (var i = 0; i < b2.getRows(); i++) {
                final var relError = Math.abs(RELATIVE_ERROR_OVERDETERMINED * b2.getElementAt(i, j));
                if (Math.abs(b2.getElementAt(i, j) - b[i]) < relError) {
                    valid++;
                }
            }
        }

        assertArrayEquals(s3, s, 0.0);

        assertTrue(((double) valid / (double) total) > VALID_RATIO);
    }

    /**
     * Checks that solving with an array right-hand side having a different length than the number of rows of
     * the input matrix throws {@link WrongSizeException}.
     *
     * @throws AlgebraException if matrices cannot be created or decomposed.
     */
    @Test
    void solve_whenArrayWithWrongLength_throwsWrongSizeException() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SOLVE_ROWS_OFFSET, MAX_ROWS + SOLVE_ROWS_OFFSET);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SOLVE_COLUMNS_OFFSET, rows - 1);

        final var s2 = new double[rows];

        // Try for b matrix having different number of rows than m (Throws
        // WrongSizeException
        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b4 = Matrix.createWithUniformRandomValues(columns, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE)
                .toArray();
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b4));
        assertThrows(WrongSizeException.class, () -> decomposer.solve(b4, s2));
    }

    /**
     * Verifies that retrieving U before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getU_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getU);
    }

    /**
     * Verifies that retrieving V before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getV_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getV);
    }

    /**
     * Verifies that retrieving the singular values before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getSingularValues_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getSingularValues);
    }

    /**
     * Verifies that retrieving W into a result matrix before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getW_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getW(m));
    }

    /**
     * Verifies that retrieving W before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getW_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getW);
    }

    /**
     * Verifies that retrieving the norm 2 before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getNorm2_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getNorm2);
    }

    /**
     * Verifies that retrieving the reciprocal condition number before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getReciprocalConditionNumber_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, decomposer::getReciprocalConditionNumber);
    }

    /**
     * Verifies that retrieving the rank before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getRank_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, () -> decomposer.getRank(ROUND_ERROR));
    }

    /**
     * Verifies that retrieving the range into a result matrix before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getRange_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getRange(ROUND_ERROR, m));
    }

    /**
     * Verifies that retrieving the range before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getRange_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, () -> decomposer.getRange(ROUND_ERROR));
    }

    /**
     * Verifies that retrieving the null-space into a result matrix before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getNullspace_whenResultProvidedAndNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(NotAvailableException.class, () -> decomposer.getNullspace(ROUND_ERROR, m));
    }

    /**
     * Verifies that retrieving the null-space before decomposing throws {@link NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getNullspace_whenNotDecomposed_throwsNotAvailableException() throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());

        assertThrows(NotAvailableException.class, () -> decomposer.getNullspace(ROUND_ERROR));
    }

    /**
     * Verifies that solving a system with matrix parameters into a result matrix before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenMatrixParametersAndResultProvidedAndNotDecomposed_throwsNotAvailableException()
            throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var b = new Matrix(SQUARE_SIZE, 1);

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, ROUND_ERROR, m));
    }

    /**
     * Verifies that solving a system with array parameters into a result array before decomposing throws {@link
     * NotAvailableException}.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void solve_whenArrayParametersAndResultProvidedAndNotDecomposed_throwsNotAvailableException()
            throws WrongSizeException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        final var b = new double[SQUARE_SIZE];
        final var result = new double[SQUARE_SIZE];

        assertThrows(NotAvailableException.class, () -> decomposer.solve(b, ROUND_ERROR, result));
    }

    /**
     * Verifies that retrieving the rank throws {@link IllegalArgumentException} when the threshold is negative.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void getRank_whenNegativeThreshold_throwsIllegalArgumentException() throws AlgebraException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        decomposer.decompose();

        assertThrows(IllegalArgumentException.class, () -> decomposer.getRank(INVALID_THRESHOLD));
    }

    /**
     * Verifies that solving with array parameters throws {@link WrongSizeException} when the result array has a wrong
     * length.
     *
     * @throws AlgebraException if the decomposition or the solution fails.
     */
    @Test
    void solve_whenArrayResultHasWrongLength_throwsWrongSizeException() throws AlgebraException {
        final var decomposer = new SingularValueDecomposer(createSquareMatrix());
        decomposer.decompose();
        final var b = new double[SQUARE_SIZE];
        final var result = new double[SHORT_SIZE];

        assertThrows(WrongSizeException.class, () -> decomposer.solve(b, ROUND_ERROR, result));
    }

    /**
     * Creates a random matrix of random size.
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
     * Asserts that diagonal elements are close to one and the rest of elements are close to zero.
     *
     * @param ident matrix expected to be close to the identity.
     */
    private static void assertIdentity(final Matrix ident) {
        for (var j = 0; j < ident.getColumns(); j++) {
            for (var i = 0; i < ident.getRows(); i++) {
                if (i == j) {
                    assertEquals(1.0, ident.getElementAt(i, j), RELATIVE_ERROR);
                } else {
                    assertEquals(0.0, ident.getElementAt(i, j), ROUND_ERROR);
                }
            }
        }
    }

    /**
     * Computes the covariance matrix of a fixed set of points lying exactly on the plane
     * z = A * x + B * y + C, which is a rank-deficient symmetric 3x3 matrix.
     *
     * @return covariance matrix of the points.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix planarCovariance() throws WrongSizeException {
        final var n = PLANE_POINTS_XY.length;
        final var points = new double[n][PLANE_DIMENSION];
        final var mean = new double[PLANE_DIMENSION];
        for (var i = 0; i < n; i++) {
            final var x = PLANE_POINTS_XY[i][0];
            final var y = PLANE_POINTS_XY[i][1];
            points[i][0] = x;
            points[i][1] = y;
            points[i][2] = PLANE_A * x + PLANE_B * y + PLANE_C;
            for (var k = 0; k < PLANE_DIMENSION; k++) {
                mean[k] += points[i][k] / n;
            }
        }

        final var covariance = new Matrix(PLANE_DIMENSION, PLANE_DIMENSION);
        for (var i = 0; i < n; i++) {
            for (var r = 0; r < PLANE_DIMENSION; r++) {
                for (var c = 0; c < PLANE_DIMENSION; c++) {
                    covariance.setElementAt(r, c, covariance.getElementAt(r, c)
                            + (points[i][r] - mean[r]) * (points[i][c] - mean[c]) / n);
                }
            }
        }
        return covariance;
    }

    /**
     * Builds a full 2x2 matrix having singular values 1 and {@link #SMALL_SINGULAR_VALUE}, by rotating a
     * diagonal matrix.
     *
     * @return a full matrix with a small but non-zero singular value.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix rotatedDiagonal() throws WrongSizeException {
        final var diagonal = Matrix.diagonal(new double[]{1.0, SMALL_SINGULAR_VALUE});
        final var cos = Math.cos(ROTATION_ANGLE);
        final var sin = Math.sin(ROTATION_ANGLE);
        final var rotation = new Matrix(SMALL_SINGULAR_MATRIX_SIZE, SMALL_SINGULAR_MATRIX_SIZE);
        rotation.setElementAt(0, 0, cos);
        rotation.setElementAt(0, 1, -sin);
        rotation.setElementAt(1, 0, sin);
        rotation.setElementAt(1, 1, cos);

        return rotation.multiplyAndReturnNew(diagonal).multiplyAndReturnNew(rotation.transposeAndReturnNew());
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
