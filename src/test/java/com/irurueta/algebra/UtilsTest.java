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

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for {@link Utils}.
 */
class UtilsTest {

    /**
     * Minimum value used to generate random matrices and arrays.
     */
    private static final double MIN_RANDOM_VALUE = 0.0;

    /**
     * Maximum value used to generate random matrices and arrays.
     */
    private static final double MAX_RANDOM_VALUE = 50.0;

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
     * Minimum size of triangular matrices.
     */
    private static final int MIN_TRIANGULAR_SIZE = 2;

    /**
     * Value that is not zero, used to break structures such as triangular or symmetric matrices.
     */
    private static final double NON_ZERO_VALUE = 1.0;

    /**
     * Minimum size of Toeplitz matrices having at least one diagonal with several elements.
     */
    private static final int MIN_TOEPLITZ_SIZE = 2;

    /**
     * Maximum size of Toeplitz matrices, small enough to perturb all their elements one by one.
     */
    private static final int MAX_TOEPLITZ_SIZE = 10;

    /**
     * Size of the matrix used to check the detection of a drift along a diagonal.
     */
    private static final int DRIFT_SIZE = 5;

    /**
     * Increment between neighbours of a drifting diagonal, relative to the threshold.
     */
    private static final double DRIFT_FACTOR = 0.6;

    /**
     * Error tolerated when comparing results that are mathematically equal but numerically different.
     */
    private static final double ROUND_ERROR = 1e-3;

    /**
     * Large error tolerated when checking pseudo-inverses of non-square matrices.
     */
    private static final double BIG_ROUND_ERROR = 1.0;

    /**
     * Error tolerated when comparing results computed by the same algorithm.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Number of repetitions of tests depending on random values.
     */
    private static final int TIMES = 10;

    /**
     * Offset added to the random bounds of the number of rows of linear systems.
     */
    private static final int ROWS_OFFSET = 5;

    /**
     * Offset added to the random bounds of the number of columns of linear systems and inverses.
     */
    private static final int COLUMNS_OFFSET = 2;

    /**
     * Offset added to the maximum number of rows of inverted matrices.
     */
    private static final int INVERSE_ROWS_OFFSET = 3;

    /**
     * Length of vectors used in skew matrices and cross products.
     */
    private static final int VECTOR_SIZE = 3;

    /**
     * Number of rows of jacobians of skew matrices.
     */
    private static final int JACOBIAN_ROWS = 9;

    /**
     * Number of columns of jacobians of skew matrices.
     */
    private static final int JACOBIAN_COLUMNS = 3;

    /**
     * Factor used to scale matrices and to define a large threshold.
     */
    private static final double SCALE_FACTOR = 2.0;

    /**
     * Divisor used to obtain values that are inside of a threshold.
     */
    private static final double INSIDE_DIVISOR = 2.0;

    /**
     * Multiplier used to obtain values that are outside of a threshold.
     */
    private static final double OUTSIDE_MULTIPLIER = 2.0;

    /**
     * Multiplier of the size of rectangular Toeplitz matrices.
     */
    private static final int RECTANGULAR_MULTIPLIER = 2;

    /**
     * Vector used to compute skew matrices and as first operand of cross products.
     */
    private static final double[] FIRST_VECTOR = {1.0, 4.0, 2.0};

    /**
     * Vector stored as a column matrix to compute skew matrices.
     */
    private static final double[] MATRIX_VECTOR = {1.0, 4.0, 3.0};

    /**
     * Second operand of cross products of vectors.
     */
    private static final double[] SECOND_VECTOR = {4.0, 2.0, 3.0};

    /**
     * Cross product of {@link #FIRST_VECTOR} and {@link #SECOND_VECTOR}.
     */
    private static final double[] EXPECTED_CROSS_PRODUCT = {8.0, 5.0, -14.0};

    /**
     * Columns of the matrix used as second operand of cross products with matrices.
     */
    private static final double[][] CROSS_MATRIX_COLUMNS = {{4.0, 2.0, 3.0}, {3.0, 1.0, 7.0}, {8.0, 1.0, 3.0}};

    /**
     * Columns resulting of the cross product of {@link #FIRST_VECTOR} and {@link #CROSS_MATRIX_COLUMNS}.
     */
    private static final double[][] EXPECTED_CROSS_MATRIX_COLUMNS = {
            {8.0, 5.0, -14.0}, {26.0, -1.0, -11.0}, {10.0, 13.0, -31.0}};

    /**
     * Expected jacobian of skew matrices, indexed by row and column.
     */
    private static final double[][] EXPECTED_SKEW_JACOBIAN = {
            {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0},
            {0.0, 0.0, -1.0}, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

    /**
     * Length or size that is smaller than the one expected by the error handling tests.
     */
    private static final int SHORT_SIZE = 2;

    /**
     * Negative threshold, which is not a valid threshold.
     */
    private static final double NEGATIVE_THRESHOLD = -1.0;

    /**
     * Size of the smallest covariance matrices checked.
     */
    private static final int COV_SIZE_ONE = 1;

    /**
     * Size of small covariance matrices checked.
     */
    private static final int COV_SIZE_TWO = 2;

    /**
     * Size of medium covariance matrices checked.
     */
    private static final int COV_SIZE_THREE = 3;

    /**
     * Size of large covariance matrices checked.
     */
    private static final int COV_SIZE_LARGE = 10;

    /**
     * Rank of the rank-deficient 3x3 covariance matrix.
     */
    private static final int COV_RANK_SMALL = 2;

    /**
     * Rank of the rank-deficient large covariance matrix.
     */
    private static final int COV_RANK_LARGE = 4;

    /**
     * Explicit relative threshold used to check covariance matrices.
     */
    private static final double COV_THRESHOLD = 1e-6;

    /**
     * Large scale used to check that the covariance threshold is relative.
     */
    private static final double COV_LARGE_SCALE = 1e6;

    /**
     * Large diagonal element of matrices having diagonal elements of very different magnitude (for example m²).
     */
    private static final double COV_LARGE_DIAGONAL = 1e6;

    /**
     * Small diagonal element of matrices having diagonal elements of very different magnitude (for example rad²),
     * whose ratio to the large one is far below any threshold.
     */
    private static final double COV_SMALL_DIAGONAL = 1e-8;

    /**
     * Large standard deviation used to scale a correlation matrix into a covariance with mixed units.
     */
    private static final double COV_LARGE_STD = 1e3;

    /**
     * Small standard deviation used to scale a correlation matrix into a covariance with mixed units.
     */
    private static final double COV_SMALL_STD = 1e-4;

    /**
     * Relative asymmetry between the small-variance components of a mixed-units covariance, far above the default
     * threshold relative to their own variances but far below it relative to the largest variance.
     */
    private static final double COV_SMALL_ASYMMETRY = 1e-2;

    /**
     * Huge but finite magnitude used to check that the covariance checks do not overflow.
     */
    private static final double COV_HUGE_VALUE = 1e200;

    /**
     * Symmetric positive definite 3x3 correlation matrix.
     */
    private static final double[][] CORRELATION_3X3 = {{1.0, 0.5, 0.2}, {0.5, 1.0, 0.3}, {0.2, 0.3, 1.0}};

    /**
     * Values that are not finite.
     */
    private static final double[] NON_FINITE_VALUES = {Double.NaN, Double.POSITIVE_INFINITY,
            Double.NEGATIVE_INFINITY};

    /**
     * Symmetric positive definite 2x2 matrix.
     */
    private static final double[][] POSITIVE_DEFINITE_2X2 = {{2.0, 0.5}, {0.5, 2.0}};

    /**
     * Symmetric indefinite matrix whose 2x2 principal minors are non-negative but whose determinant is negative.
     */
    private static final double[][] INDEFINITE_NON_NEGATIVE_MINORS = {{1.0, 1.0, 0.0}, {1.0, 1.0, 1.0},
            {0.0, 1.0, 1.0}};

    /**
     * Matrix having a zero diagonal element and a non-zero off-diagonal element.
     */
    private static final double[][] ZERO_DIAGONAL_NON_ZERO_OFF_DIAGONAL = {{0.0, 1.0}, {1.0, 1.0}};

    /**
     * Symmetric 3x3 matrix whose upper left 2x2 block is a valid covariance but whose last variance is negative.
     */
    private static final double[][] NEGATIVE_LAST_VARIANCE = {{2.0, 0.5, 0.0}, {0.5, 2.0, 0.0},
            {0.0, 0.0, -1.0}};

    /**
     * Symmetric 3x3 positive definite matrix used to build 3x4 matrices with a valid leading block.
     */
    private static final double[][] POSITIVE_DEFINITE_3X4 = {{2.0, 0.5, 0.0, 7.0}, {0.5, 2.0, 0.0, -3.0},
            {0.0, 0.0, 1.0, 5.0}};

    /**
     * Checks that the trace of a random matrix is the sum of the elements of its diagonal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void trace_whenRandomMatrix_returnsSumOfDiagonalElements() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        var trace = 0.0;

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i == j) {
                    trace += m.getElementAt(i, j);
                }
            }
        }

        assertEquals(trace, Utils.trace(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the condition number of a random matrix matches the one of its singular value decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void cond_whenRandomMatrix_matchesSingularValueDecomposerConditionNumber() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);

        decomposer.decompose();

        final var condNumber = decomposer.getConditionNumber();

        assertEquals(condNumber, Utils.cond(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the rank of a random matrix matches the one of its singular value decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void rank_whenRandomMatrix_matchesSingularValueDecomposerRank() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();

        final var rank = decomposer.getRank();

        assertEquals(rank, Utils.rank(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the determinant of a random square matrix matches the one of its LU decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void det_whenSquareMatrix_matchesLuDecomposerDeterminant() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = Matrix.createWithUniformRandomValues(rows, rows, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        final var det = decomposer.determinant();

        assertEquals(det, Utils.det(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that computing the determinant of a non-square matrix fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void det_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        int columns;
        var t = 0;
        do {
            columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
            t++;
        } while (rows == columns && t < TIMES);

        assertNotEquals(rows, columns);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        assertThrows(WrongSizeException.class, () -> Utils.det(m));
    }

    /**
     * Checks that solving a non-singular square system matches the solution of the LU decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void solve_whenNonSingularSquareMatrixAndMatrixParameters_matchesLuDecomposerSolution()
            throws AlgebraException {
        final var sizes = randomSolveSizes(true);
        final var rows = sizes.rows();
        final var colsB = sizes.colsB();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s3 = new Matrix(rows, colsB);

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(b);
        final var s2 = Utils.solve(m, b);
        Utils.solve(m, b, s3);

        assertMatricesEqual(s, s2, ABSOLUTE_ERROR);
        assertEquals(s2, s3);
    }

    /**
     * Checks that solving a singular square system with matrix parameters fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenSingularSquareMatrixAndMatrixParameters_throwsRankDeficientMatrixException()
            throws AlgebraException {
        final var sizes = randomSolveSizes(true);
        final var rows = sizes.rows();
        final var colsB = sizes.colsB();

        final var b = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s3 = new Matrix(rows, colsB);

        final var m2 = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.solve(m2, b));
        assertThrows(RankDeficientMatrixException.class, () -> Utils.solve(m2, b, s3));
    }

    /**
     * Checks that solving a non rank deficient system having more rows than columns and matrix parameters
     * matches the solution of the economy QR decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void solve_whenMoreRowsThanColumnsAndMatrixParameters_matchesEconomyQrDecomposerSolution()
            throws AlgebraException {
        final var sizes = randomSolveSizes(true);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m3 = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b2 = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s4 = new Matrix(columns, colsB);

        final var decomposer2 = new EconomyQRDecomposer(m3);
        decomposer2.decompose();

        final var s = decomposer2.solve(b2);
        final var s2 = Utils.solve(m3, b2);
        Utils.solve(m3, b2, s4);

        assertMatricesEqual(s, s2, ABSOLUTE_ERROR);
        assertEquals(s2, s4);
    }

    /**
     * Checks that solving a system having fewer rows than columns with matrix parameters fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenFewerRowsThanColumnsAndMatrixParameters_throwsWrongSizeException() throws AlgebraException {
        final var sizes = randomSolveSizes(true);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m4 = DecomposerHelper.getSingularMatrixInstance(columns, rows);
        final var b3 = Matrix.createWithUniformRandomValues(columns, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s5 = new Matrix(rows, colsB);
        assertThrows(WrongSizeException.class, () -> Utils.solve(m4, b3));
        assertThrows(WrongSizeException.class, () -> Utils.solve(m4, b3, s5));
    }

    /**
     * Checks that solving a system whose parameters have a different number of rows than the system matrix fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenParametersHaveDifferentNumberOfRowsThanMatrix_throwsWrongSizeException()
            throws AlgebraException {
        final var sizes = randomSolveSizes(true);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m5 = DecomposerHelper.getSingularMatrixInstance(rows, columns);
        final var b4 = Matrix.createWithUniformRandomValues(columns, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var s6 = new Matrix(columns, colsB);
        assertThrows(WrongSizeException.class, () -> Utils.solve(m5, b4));
        assertThrows(WrongSizeException.class, () -> Utils.solve(m5, b4, s6));
    }

    /**
     * Checks that solving a non-singular square system with array parameters matches the solution of the LU
     * decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void solve_whenNonSingularSquareMatrixAndArrayParameters_matchesLuDecomposerSolution()
            throws AlgebraException {
        final var sizes = randomSolveSizes(false);
        final var rows = sizes.rows();
        final var colsB = sizes.colsB();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var b = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s3 = new double[rows];

        final var decomposer = new LUDecomposer(m);
        decomposer.decompose();

        final var s = decomposer.solve(Matrix.newFromArray(b));
        final var s2 = Utils.solve(m, b);
        Utils.solve(m, b, s3);

        assertArrayEquals(s.toArray(), s2, ABSOLUTE_ERROR);
        assertArrayEquals(s2, s3, 0.0);
    }

    /**
     * Checks that solving a singular square system with array parameters fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenSingularSquareMatrixAndArrayParameters_throwsDecomposerException() throws AlgebraException {
        final var sizes = randomSolveSizes(false);
        final var rows = sizes.rows();
        final var colsB = sizes.colsB();

        final var b = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s3 = new double[rows];

        final var m2 = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        assertThrows(DecomposerException.class, () -> Utils.solve(m2, b));
        assertThrows(DecomposerException.class, () -> Utils.solve(m2, b, s3));
    }

    /**
     * Checks that solving a non rank deficient system having more rows than columns and array parameters
     * matches the solution of the economy QR decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void solve_whenMoreRowsThanColumnsAndArrayParameters_matchesEconomyQrDecomposerSolution()
            throws AlgebraException {
        final var sizes = randomSolveSizes(false);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m3 = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var b2 = Matrix.createWithUniformRandomValues(rows, colsB, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE)
                .toArray();
        final var s4 = new double[columns];

        final var decomposer2 = new EconomyQRDecomposer(m3);
        decomposer2.decompose();

        final var s = decomposer2.solve(Matrix.newFromArray(b2));
        final var s2 = Utils.solve(m3, b2);
        Utils.solve(m3, b2, s4);

        assertArrayEquals(s.toArray(), s2, ABSOLUTE_ERROR);
        assertArrayEquals(s2, s4, 0.0);
    }

    /**
     * Checks that solving a system having fewer rows than columns with array parameters fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenFewerRowsThanColumnsAndArrayParameters_throwsDecomposerException() throws AlgebraException {
        final var sizes = randomSolveSizes(false);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m4 = DecomposerHelper.getSingularMatrixInstance(columns, rows);
        final var b3 = Matrix.createWithUniformRandomValues(columns, colsB,
                MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s5 = new double[rows];
        assertThrows(DecomposerException.class, () -> Utils.solve(m4, b3));
        assertThrows(DecomposerException.class, () -> Utils.solve(m4, b3, s5));
    }

    /**
     * Checks that solving a system whose array parameters have a different length than the number of rows of the
     * system matrix fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void solve_whenArrayParametersHaveDifferentLengthThanMatrixRows_throwsDecomposerException()
            throws AlgebraException {
        final var sizes = randomSolveSizes(false);
        final var rows = sizes.rows();
        final var columns = sizes.columns();
        final var colsB = sizes.colsB();

        final var m5 = DecomposerHelper.getSingularMatrixInstance(rows, columns);
        final var b4 = Matrix.createWithUniformRandomValues(columns, colsB,
                MIN_RANDOM_VALUE, MAX_RANDOM_VALUE).toArray();
        final var s6 = new double[columns];
        assertThrows(DecomposerException.class, () -> Utils.solve(m5, b4));
        assertThrows(DecomposerException.class, () -> Utils.solve(m5, b4, s6));
    }

    /**
     * Checks that the Frobenius norm of a matrix matches the one of a Frobenius norm computer.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void normF_whenRandomMatrix_matchesFrobeniusNormComputer() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var normComputer = new FrobeniusNormComputer();

        final var norm = normComputer.getNorm(m);
        assertEquals(norm, Utils.normF(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the infinity norm of a matrix matches the one of an infinity norm computer.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void normInf_whenRandomMatrix_matchesInfinityNormComputer() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var normComputer = new InfinityNormComputer();

        final var norm = normComputer.getNorm(m);
        assertEquals(norm, Utils.normInf(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the infinity norm of an array matches the one of an infinity norm computer.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void normInf_whenRandomArray_matchesInfinityNormComputer() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var normComputer = new InfinityNormComputer();

        final var norm = normComputer.getNorm(m.toArray());
        assertEquals(norm, Utils.normInf(m.toArray()), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the spectral norm of a matrix matches the one of its singular value decomposition.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void norm2_whenRandomMatrix_matchesSingularValueDecomposerNorm2() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var decomposer = new SingularValueDecomposer(m);
        decomposer.decompose();
        final var norm2 = decomposer.getNorm2();
        assertEquals(norm2, Utils.norm2(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the spectral norm of an array matches the one of the equivalent column matrix.
     *
     * @throws AlgebraException if decomposition fails.
     */
    @Test
    void norm2_whenRandomArray_matchesNorm2OfColumnMatrix() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var norm2 = Utils.norm2(m);
        assertEquals(norm2, Utils.norm2(m.toArray()), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the one norm of a matrix matches the one of a one norm computer.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void norm1_whenRandomMatrix_matchesOneNormComputer() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var normComputer = new OneNormComputer();

        final var norm = normComputer.getNorm(m);
        assertEquals(norm, Utils.norm1(m), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the one norm of an array matches the one of a one norm computer.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void norm1_whenRandomArray_matchesOneNormComputer() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = Matrix.createWithUniformRandomValues(rows, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var normComputer = new OneNormComputer();

        final var norm = normComputer.getNorm(m);
        assertEquals(norm, Utils.norm1(m.toArray()), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the inverse of a non-singular square matrix multiplied by the matrix is the identity.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void inverse_whenNonSingularSquareMatrix_returnsInverse() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var inverse = Utils.inverse(m);
        final var identity = m.multiplyAndReturnNew(inverse);
        // Check identity is correct
        assertIdentity(identity, rows, ROUND_ERROR);
    }

    /**
     * Checks that inverting a singular square matrix fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void inverse_whenSingularSquareMatrix_throwsRankDeficientMatrixException() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var m2 = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.inverse(m2));
    }

    /**
     * Checks that inverting a non-singular matrix having more rows than columns returns its pseudo-inverse.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void inverse_whenMoreRowsThanColumns_returnsPseudoInverse() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();
        final var columns = sizes.columns();

        // pseudo-inverse is tested, hence BIG_ROUND_ERROR is used to test correctness
        final var m3 = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var inverse = Utils.inverse(m3);

        final var identity = m3.multiplyAndReturnNew(inverse);
        // Check identity is correct
        assertIdentityElements(identity, rows, BIG_ROUND_ERROR);
    }

    /**
     * Checks that inverting a matrix having fewer rows than columns fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void inverse_whenFewerRowsThanColumns_throwsWrongSizeException() throws AlgebraException {
        final var sizes = randomInverseSizes();

        final var m4 = DecomposerHelper.getSingularMatrixInstance(sizes.columns(), sizes.rows());
        assertThrows(WrongSizeException.class, () -> Utils.inverse(m4));
    }

    /**
     * Checks that inverting a non-singular square matrix in place stores its inverse.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void inverse_whenNonSingularSquareMatrixAndResult_storesInverseInResult() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var inverse = new Matrix(m);
        Utils.inverse(inverse, inverse);
        final var identity = m.multiplyAndReturnNew(inverse);
        // Check identity is correct
        assertIdentity(identity, rows, ROUND_ERROR);
    }

    /**
     * Checks that inverting a singular square matrix storing the result fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void inverse_whenSingularSquareMatrixAndResult_throwsRankDeficientMatrixException() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var inverse = new Matrix(rows, rows);
        final var m2 = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.inverse(m2, inverse));
    }

    /**
     * Checks that inverting a non-singular matrix having more rows than columns storing the result returns its
     * pseudo-inverse.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void inverse_whenMoreRowsThanColumnsAndResult_storesPseudoInverseInResult() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();
        final var columns = sizes.columns();

        // pseudo-inverse is tested, hence BIG_ROUND_ERROR is used to test correctness
        final var m3 = DecomposerHelper.getNonSingularMatrixInstance(rows, columns);
        final var inverse2 = new Matrix(rows, columns);
        Utils.inverse(m3, inverse2);

        final var identity = m3.multiplyAndReturnNew(inverse2);
        // Check identity is correct
        assertIdentityElements(identity, rows, BIG_ROUND_ERROR);
    }

    /**
     * Checks that inverting a matrix having fewer rows than columns storing the result fails.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void inverse_whenFewerRowsThanColumnsAndResult_throwsWrongSizeException() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var inverse = new Matrix(rows, rows);
        final var m4 = DecomposerHelper.getSingularMatrixInstance(sizes.columns(), rows);
        assertThrows(WrongSizeException.class, () -> Utils.inverse(m4, inverse));
    }

    /**
     * Checks that the inverse of a column array matches the pseudo-inverse of the equivalent matrix.
     *
     * @throws AlgebraException if the array cannot be inverted.
     */
    @Test
    void inverse_whenColumnArray_matchesPseudoInverse() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = DecomposerHelper.getNonSingularMatrixInstance(length, 1);
        final var array = m.toArray();
        final var inverse1 = Utils.pseudoInverse(m);
        final var inverse2 = new Matrix(inverse1.getRows(), inverse1.getColumns());
        Utils.inverse(array, inverse2);
        final var inverse3 = Utils.inverse(array);
        final var inverse4 = Utils.pseudoInverse(array);

        assertMatricesEqual(inverse1, inverse2, ABSOLUTE_ERROR);
        assertEquals(inverse2, inverse3);
        assertEquals(inverse1, inverse4);
    }

    /**
     * Checks that the pseudo-inverse of a non-singular square matrix is its inverse.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void pseudoInverse_whenNonSingularSquareMatrix_returnsInverse() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(rows, rows);
        final var inverse = Utils.pseudoInverse(m);
        final var identity = m.multiplyAndReturnNew(inverse);
        // Check identity is correct and that pseudo-inverse is equal to the inverse
        assertIdentity(identity, rows, ROUND_ERROR);
    }

    /**
     * Checks that the pseudo-inverse of a singular square matrix is computed.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void pseudoInverse_whenSingularSquareMatrix_returnsPseudoInverse() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var rows = sizes.rows();

        final var m = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        final var inverse = Utils.pseudoInverse(m);
        final var identity = m.multiplyAndReturnNew(inverse);
        // Check identity is correct
        assertIdentity(identity, rows, BIG_ROUND_ERROR);
    }

    /**
     * Checks that the pseudo-inverse of a non-singular matrix having fewer rows than columns is computed.
     *
     * @throws AlgebraException if the matrix cannot be inverted.
     */
    @Test
    void pseudoInverse_whenFewerRowsThanColumns_returnsPseudoInverse() throws AlgebraException {
        final var sizes = randomInverseSizes();
        final var columns = sizes.columns();

        final var m = DecomposerHelper.getNonSingularMatrixInstance(columns, sizes.rows());
        final var inverse = Utils.pseudoInverse(m);
        final var identity = m.multiplyAndReturnNew(inverse);
        assertIdentity(identity, columns, BIG_ROUND_ERROR);
    }

    /**
     * Checks that the skew matrix of an array has the expected elements.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenArray_returnsSkewSymmetricMatrix() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();

        final var m = Utils.skewMatrix(array);

        assertEquals(-array[2], m.getElementAt(0, 1), ABSOLUTE_ERROR);
        assertEquals(array[1], m.getElementAt(0, 2), ABSOLUTE_ERROR);
        assertEquals(array[2], m.getElementAt(1, 0), ABSOLUTE_ERROR);
        assertEquals(-array[0], m.getElementAt(1, 2), ABSOLUTE_ERROR);
        assertEquals(-array[1], m.getElementAt(2, 0), ABSOLUTE_ERROR);
        assertEquals(array[0], m.getElementAt(2, 1), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the skew matrix of an array stored into a result matrix is the same as the returned one.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenArrayAndResult_storesSkewSymmetricMatrixInResult() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();

        final var m = Utils.skewMatrix(array);

        final var m2 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        Utils.skewMatrix(array, m2);

        assertEquals(m, m2);
    }

    /**
     * Checks that the skew matrix of an array and its jacobian are computed.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenArrayAndJacobian_storesSkewSymmetricMatrixAndJacobian() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();

        final var m = Utils.skewMatrix(array);

        final var jacobian = new Matrix(JACOBIAN_ROWS, JACOBIAN_COLUMNS);
        final var m3 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        Utils.skewMatrix(array, m3, jacobian);

        assertEquals(m, m3);
        assertSkewJacobian(jacobian);
    }

    /**
     * Checks that computing the skew matrix of an array with a jacobian of the wrong size fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenArrayAndWrongJacobianSize_throwsWrongSizeException() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();
        final var m3 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        final var m1 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.skewMatrix(array, m3, m1));
    }

    /**
     * Checks that the skew matrix of a column matrix has the expected elements.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenColumnMatrix_returnsSkewSymmetricMatrix() throws WrongSizeException {
        final var m = createColumnMatrix();

        final var mSkew = Utils.skewMatrix(m);

        assertEquals(-m.getElementAt(2, 0), mSkew.getElementAt(0, 1), ABSOLUTE_ERROR);
        assertEquals(m.getElementAt(1, 0), mSkew.getElementAt(0, 2), ABSOLUTE_ERROR);
        assertEquals(m.getElementAt(2, 0), mSkew.getElementAt(1, 0), ABSOLUTE_ERROR);
        assertEquals(-m.getElementAt(0, 0), mSkew.getElementAt(1, 2), ABSOLUTE_ERROR);
        assertEquals(-m.getElementAt(1, 0), mSkew.getElementAt(2, 0), ABSOLUTE_ERROR);
        assertEquals(m.getElementAt(0, 0), mSkew.getElementAt(2, 1), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the skew matrix of a column matrix stored into a result matrix is the same as the returned one.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenColumnMatrixAndResult_storesSkewSymmetricMatrixInResult() throws WrongSizeException {
        final var m = createColumnMatrix();

        final var mSkew = Utils.skewMatrix(m);

        final var m2 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        Utils.skewMatrix(m, m2);

        assertEquals(mSkew, m2);
    }

    /**
     * Checks that the skew matrix of a column matrix and its jacobian are computed.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenColumnMatrixAndJacobian_storesSkewSymmetricMatrixAndJacobian() throws WrongSizeException {
        final var m = createColumnMatrix();

        final var mSkew = Utils.skewMatrix(m);

        final var jacobian = new Matrix(JACOBIAN_ROWS, JACOBIAN_COLUMNS);
        final var m3 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        Utils.skewMatrix(m, m3, jacobian);

        assertEquals(mSkew, m3);
        assertSkewJacobian(jacobian);
    }

    /**
     * Checks that computing the skew matrix of a column matrix with a jacobian of the wrong size fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void skewMatrix_whenColumnMatrixAndWrongJacobianSize_throwsWrongSizeException() throws WrongSizeException {
        final var m = createColumnMatrix();
        final var m3 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        final var m1 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.skewMatrix(m, m3, m1));
    }

    /**
     * Checks that the cross product of two arrays has the expected value, whether it is returned or stored into a
     * result array.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenTwoArrays_returnsCrossProduct() throws WrongSizeException {
        final var array1 = FIRST_VECTOR.clone();
        final var array2 = SECOND_VECTOR.clone();

        final var output = Utils.crossProduct(array1, array2);
        final var output2 = new double[VECTOR_SIZE];
        Utils.crossProduct(array1, array2, output2);

        assertEquals(EXPECTED_CROSS_PRODUCT[0], output[0], ABSOLUTE_ERROR);
        assertEquals(EXPECTED_CROSS_PRODUCT[1], output[1], ABSOLUTE_ERROR);
        assertEquals(EXPECTED_CROSS_PRODUCT[2], output[2], ABSOLUTE_ERROR);

        assertArrayEquals(output, output2, 0.0);
    }

    /**
     * Checks that the jacobians of the cross product of two arrays are the skew matrices of the operands.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenTwoArraysAndJacobians_storesJacobians() throws WrongSizeException {
        final var array1 = FIRST_VECTOR.clone();
        final var array2 = SECOND_VECTOR.clone();
        final var output2 = new double[VECTOR_SIZE];

        final var jacobian1 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        final var jacobian2 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        Utils.crossProduct(array1, array2, output2, jacobian1, jacobian2);

        assertEquals(Utils.skewMatrix(array1).multiplyByScalarAndReturnNew(-1.0), jacobian1);
        assertEquals(Utils.skewMatrix(array2), jacobian2);
    }

    /**
     * Checks that the cross product of two arrays fails when jacobians or result arrays have the wrong size.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenTwoArraysAndWrongSizes_throwsWrongSizeException() throws WrongSizeException {
        final var array1 = FIRST_VECTOR.clone();
        final var array2 = SECOND_VECTOR.clone();
        final var output2 = new double[VECTOR_SIZE];

        final var jacobian1 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        final var jacobian2 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        final var m1 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array1, array2, m1, jacobian2));
        final var m2 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array1, array2, jacobian1, m2));

        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array1, array2, new double[1], jacobian1,
                jacobian2));
        final var m3 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array1, array2, output2, m3, jacobian2));
        final var m4 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array1, array2, output2, jacobian1, m4));
    }

    /**
     * Checks that the cross product of an array and each column of a matrix has the expected value.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenArrayAndMatrix_returnsCrossProductOfEachColumn() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();
        final var m = createCrossMatrix();

        final var output = Utils.crossProduct(array, m);

        assertCrossMatrix(output);
    }

    /**
     * Checks that the cross product of an array and a matrix fails when operands have the wrong size.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenArrayAndMatrixWithWrongSize_throwsWrongSizeException() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();
        final var m = createCrossMatrix();

        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(new double[1], m));
        final var m1 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array, m1));
    }

    /**
     * Checks that the cross product of an array and each column of a matrix is stored into a result matrix.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenArrayMatrixAndResult_storesCrossProductOfEachColumn() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();
        final var m = createCrossMatrix();

        final var output = new Matrix(VECTOR_SIZE, 1);
        Utils.crossProduct(array, m, output);

        assertCrossMatrix(output);
    }

    /**
     * Checks that the cross product of an array and a matrix storing the result fails when operands have the wrong
     * size.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void crossProduct_whenArrayMatrixAndResultWithWrongSize_throwsWrongSizeException() throws WrongSizeException {
        final var array = FIRST_VECTOR.clone();
        final var m = createCrossMatrix();
        final var output = new Matrix(VECTOR_SIZE, 1);

        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(new double[1], m, output));
        final var m1 = new Matrix(1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(array, m1, output));
    }

    /**
     * Checks that a symmetric matrix is detected, that a perturbed one is not, and that a large enough threshold
     * accepts it again.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isSymmetric_whenPerturbedMatrix_detectsAsymmetryUnlessThresholdIsLarge() throws WrongSizeException {
        var numValid = 0;
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

            final var m = DecomposerHelper.getSymmetricMatrix(rows);

            assertTrue(Utils.isSymmetric(m));
            assertTrue(Utils.isSymmetric(m, ABSOLUTE_ERROR));

            // now make matrix non-symmetric
            m.setElementAt(0, rows - 1, m.getElementAt(0, rows - 1) + NON_ZERO_VALUE);

            if (Utils.isSymmetric(m)) {
                continue;
            }
            assertFalse(Utils.isSymmetric(m));
            assertFalse(Utils.isSymmetric(m, ABSOLUTE_ERROR));

            // but if we provide a threshold large enough, matrix will still be
            // considered to be symmetric
            assertTrue(Utils.isSymmetric(m, NON_ZERO_VALUE));

            numValid++;
            break;
        }

        assertTrue(numValid > 0);
    }

    /**
     * Checks that an orthonormal matrix is both orthonormal and orthogonal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isOrthonormal_whenOrthonormalMatrix_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);

        final var m = DecomposerHelper.getOrthonormalMatrix(rows);

        assertTrue(Utils.isOrthonormal(m));
        assertTrue(Utils.isOrthonormal(m, ABSOLUTE_ERROR));
        assertTrue(Utils.isOrthogonal(m));
        assertTrue(Utils.isOrthogonal(m, ABSOLUTE_ERROR));
    }

    /**
     * Checks that a scaled orthonormal matrix is no longer orthonormal, unless the threshold is large enough, but
     * continues to be orthogonal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isOrthonormal_whenScaledOrthonormalMatrix_returnsFalseUnlessThresholdIsLarge() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);

        final var m = DecomposerHelper.getOrthonormalMatrix(rows);

        // if we scale the matrix it will no longer will be orthonormal, but it
        // will continue to be orthogonal
        m.multiplyByScalar(SCALE_FACTOR);

        assertFalse(Utils.isOrthonormal(m));
        assertFalse(Utils.isOrthonormal(m, ABSOLUTE_ERROR));
        assertTrue(Utils.isOrthogonal(m));
        assertTrue(Utils.isOrthogonal(m, ABSOLUTE_ERROR));
        // unless threshold is large enough, in which case matrix will still be
        // considered as orthonormal
        assertTrue(Utils.isOrthonormal(m, SCALE_FACTOR));
    }

    /**
     * Checks that a singular matrix is neither orthogonal nor orthonormal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isOrthogonal_whenSingularMatrix_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);

        final var m = DecomposerHelper.getSingularMatrixInstance(rows, rows);
        assertFalse(Utils.isOrthogonal(m));
        assertFalse(Utils.isOrthogonal(m, ABSOLUTE_ERROR));
        assertFalse(Utils.isOrthonormal(m));
        assertFalse(Utils.isOrthonormal(m, ABSOLUTE_ERROR));
    }

    /**
     * Checks that a non-square matrix is neither orthogonal nor orthonormal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isOrthogonal_whenNonSquareMatrix_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);

        final var m = new Matrix(rows, rows + 1);
        assertFalse(Utils.isOrthogonal(m));
        assertFalse(Utils.isOrthogonal(m, ABSOLUTE_ERROR));
        assertFalse(Utils.isOrthonormal(m));
        assertFalse(Utils.isOrthonormal(m, ABSOLUTE_ERROR));
    }

    /**
     * Checks that using a negative threshold to detect orthogonal or orthonormal matrices fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isOrthogonal_whenNegativeThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);

        final var m2 = new Matrix(rows, rows + 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.isOrthogonal(m2, -ABSOLUTE_ERROR));
        assertThrows(IllegalArgumentException.class, () -> Utils.isOrthonormal(m2, -ABSOLUTE_ERROR));
    }

    /**
     * Checks that random upper triangular matrices are detected as such, even when they have a non-zero element
     * above the diagonal, in which case they are not lower triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenUpperTriangularMatrix_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            // random upper triangular matrix (zeros below the diagonal)
            final var upper = createRandomUpperTriangularMatrix(size);

            assertTrue(Utils.isUpperTriangular(upper));
            assertTrue(Utils.isUpperTriangular(upper, ABSOLUTE_ERROR));
            assertTrue(Utils.isUpperTriangular(upper, 0.0));

            // an upper triangular matrix with a non-zero element above the diagonal is not lower triangular
            upper.setElementAt(0, size - 1, NON_ZERO_VALUE);
            assertTrue(Utils.isUpperTriangular(upper));
            assertFalse(Utils.isLowerTriangular(upper));
            assertFalse(Utils.isLowerTriangular(upper, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that a lower triangular matrix with a non-zero upper part is not upper triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenLowerTriangularMatrixWithNonZeroUpperPart_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var lower = createRandomLowerTriangularMatrix(size);
            lower.setElementAt(size - 1, 0, NON_ZERO_VALUE);
            lower.setElementAt(0, size - 1, NON_ZERO_VALUE);
            assertFalse(Utils.isUpperTriangular(lower));
            assertFalse(Utils.isUpperTriangular(lower, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that diagonal matrices are upper triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenDiagonalMatrix_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var diagonalValues = new double[size];
            randomizer.fill(diagonalValues, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            final var diagonal = Matrix.diagonal(diagonalValues);
            assertTrue(Utils.isUpperTriangular(diagonal));
            assertTrue(Utils.isUpperTriangular(diagonal, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that full matrices are not upper triangular, unless the threshold is large enough.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenFullMatrix_returnsFalseUnlessThresholdIsLarge() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            // element below the diagonal is explicitly non-zero
            final var full = Matrix.createWithUniformRandomValues(size, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            full.setElementAt(size - 1, 0, NON_ZERO_VALUE);
            assertFalse(Utils.isUpperTriangular(full));
            assertFalse(Utils.isUpperTriangular(full, ABSOLUTE_ERROR));

            // a large enough threshold accepts a full matrix
            assertTrue(Utils.isUpperTriangular(full, MAX_RANDOM_VALUE));
        }
    }

    /**
     * Checks that values just inside the threshold, exactly equal to it and just outside of it are handled when
     * detecting upper triangular matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenValuesAroundThreshold_returnsTrueOnlyWithinThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m = new Matrix(size, size);
            m.setElementAt(size - 1, 0, ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isUpperTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(size - 1, 0, -ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isUpperTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(size - 1, 0, ABSOLUTE_ERROR);
            assertTrue(Utils.isUpperTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(size - 1, 0, ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isUpperTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(size - 1, 0, -ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isUpperTriangular(m, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that values above the diagonal do not affect upper triangular detection.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenValuesAboveDiagonal_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m1 = new Matrix(size, size);
            m1.setElementAt(0, size - 1, NON_ZERO_VALUE);
            assertTrue(Utils.isUpperTriangular(m1));
        }
    }

    /**
     * Checks that the default threshold is used when detecting upper triangular matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenDefaultThreshold_usesDefaultTriangularThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m2 = new Matrix(size, size);
            m2.setElementAt(size - 1, 0, Utils.DEFAULT_TRIANGULAR_THRESHOLD / INSIDE_DIVISOR);
            assertTrue(Utils.isUpperTriangular(m2));
            m2.setElementAt(size - 1, 0, Utils.DEFAULT_TRIANGULAR_THRESHOLD * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isUpperTriangular(m2));
        }
    }

    /**
     * Checks that non-square matrices are never upper triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenNonSquareMatrix_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var moreColumns = new Matrix(size, size + 1);
            assertFalse(Utils.isUpperTriangular(moreColumns));
            assertFalse(Utils.isUpperTriangular(moreColumns, ABSOLUTE_ERROR));
            final var moreRows = new Matrix(size + 1, size);
            assertFalse(Utils.isUpperTriangular(moreRows));
            assertFalse(Utils.isUpperTriangular(moreRows, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that a 1x1 matrix is upper (and lower) triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenSingleElementMatrix_returnsTrue() throws WrongSizeException {
        final var single = new Matrix(1, 1);
        single.setElementAt(0, 0, NON_ZERO_VALUE);
        assertTrue(Utils.isUpperTriangular(single));
        assertTrue(Utils.isUpperTriangular(single, ABSOLUTE_ERROR));
        assertTrue(Utils.isLowerTriangular(single));
        assertTrue(Utils.isLowerTriangular(single, ABSOLUTE_ERROR));
    }

    /**
     * Checks that using a negative threshold to detect upper triangular matrices fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isUpperTriangular_whenNegativeThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var m3 = new Matrix(MIN_TRIANGULAR_SIZE, MIN_TRIANGULAR_SIZE);
        assertThrows(IllegalArgumentException.class, () -> Utils.isUpperTriangular(m3, -ABSOLUTE_ERROR));
        final var m4 = new Matrix(MIN_TRIANGULAR_SIZE, MIN_TRIANGULAR_SIZE + 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.isUpperTriangular(m4, -ABSOLUTE_ERROR));
    }

    /**
     * Checks that random lower triangular matrices are detected as such, even when they have a non-zero element
     * below the diagonal, in which case they are not upper triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenLowerTriangularMatrix_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            // random lower triangular matrix (zeros above the diagonal)
            final var lower = createRandomLowerTriangularMatrix(size);

            assertTrue(Utils.isLowerTriangular(lower));
            assertTrue(Utils.isLowerTriangular(lower, ABSOLUTE_ERROR));
            assertTrue(Utils.isLowerTriangular(lower, 0.0));

            // a lower triangular matrix with a non-zero element below the diagonal is not upper triangular
            lower.setElementAt(size - 1, 0, NON_ZERO_VALUE);
            assertTrue(Utils.isLowerTriangular(lower));
            assertFalse(Utils.isUpperTriangular(lower));
            assertFalse(Utils.isUpperTriangular(lower, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that an upper triangular matrix with a non-zero upper part is not lower triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenUpperTriangularMatrixWithNonZeroUpperPart_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var upper = createRandomUpperTriangularMatrix(size);
            upper.setElementAt(0, size - 1, NON_ZERO_VALUE);
            upper.setElementAt(size - 1, 0, NON_ZERO_VALUE);
            assertFalse(Utils.isLowerTriangular(upper));
            assertFalse(Utils.isLowerTriangular(upper, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that diagonal matrices are lower triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenDiagonalMatrix_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var diagonalValues = new double[size];
            randomizer.fill(diagonalValues, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            final var diagonal = Matrix.diagonal(diagonalValues);
            assertTrue(Utils.isLowerTriangular(diagonal));
            assertTrue(Utils.isLowerTriangular(diagonal, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that full matrices are not lower triangular, unless the threshold is large enough.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenFullMatrix_returnsFalseUnlessThresholdIsLarge() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            // element above the diagonal is explicitly non-zero
            final var full = Matrix.createWithUniformRandomValues(size, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            full.setElementAt(0, size - 1, NON_ZERO_VALUE);
            assertFalse(Utils.isLowerTriangular(full));
            assertFalse(Utils.isLowerTriangular(full, ABSOLUTE_ERROR));

            // a large enough threshold accepts a full matrix
            assertTrue(Utils.isLowerTriangular(full, MAX_RANDOM_VALUE));
        }
    }

    /**
     * Checks that values just inside the threshold, exactly equal to it and just outside of it are handled when
     * detecting lower triangular matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenValuesAroundThreshold_returnsTrueOnlyWithinThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m = new Matrix(size, size);
            m.setElementAt(0, size - 1, ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isLowerTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(0, size - 1, -ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isLowerTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(0, size - 1, ABSOLUTE_ERROR);
            assertTrue(Utils.isLowerTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(0, size - 1, ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isLowerTriangular(m, ABSOLUTE_ERROR));
            m.setElementAt(0, size - 1, -ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isLowerTriangular(m, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that values below the diagonal do not affect lower triangular detection.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenValuesBelowDiagonal_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m1 = new Matrix(size, size);
            m1.setElementAt(size - 1, 0, NON_ZERO_VALUE);
            assertTrue(Utils.isLowerTriangular(m1));
        }
    }

    /**
     * Checks that the default threshold is used when detecting lower triangular matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenDefaultThreshold_usesDefaultTriangularThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var m2 = new Matrix(size, size);
            m2.setElementAt(0, size - 1, Utils.DEFAULT_TRIANGULAR_THRESHOLD / INSIDE_DIVISOR);
            assertTrue(Utils.isLowerTriangular(m2));
            m2.setElementAt(0, size - 1, Utils.DEFAULT_TRIANGULAR_THRESHOLD * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isLowerTriangular(m2));
        }
    }

    /**
     * Checks that non-square matrices are never lower triangular.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenNonSquareMatrix_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TRIANGULAR_SIZE, MAX_ROWS);

            final var moreColumns = new Matrix(size, size + 1);
            assertFalse(Utils.isLowerTriangular(moreColumns));
            assertFalse(Utils.isLowerTriangular(moreColumns, ABSOLUTE_ERROR));
            final var moreRows = new Matrix(size + 1, size);
            assertFalse(Utils.isLowerTriangular(moreRows));
            assertFalse(Utils.isLowerTriangular(moreRows, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that using a negative threshold to detect lower triangular matrices fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isLowerTriangular_whenNegativeThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var m3 = new Matrix(MIN_TRIANGULAR_SIZE, MIN_TRIANGULAR_SIZE);
        assertThrows(IllegalArgumentException.class, () -> Utils.isLowerTriangular(m3, -ABSOLUTE_ERROR));
        final var m4 = new Matrix(MIN_TRIANGULAR_SIZE, MIN_TRIANGULAR_SIZE + 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.isLowerTriangular(m4, -ABSOLUTE_ERROR));
    }

    /**
     * Checks that square matrices, symmetric or not, are detected as Toeplitz and that perturbing any of their
     * elements is detected.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenSquareMatrix_returnsTrueAndDetectsPerturbations() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE);

            // square non-symmetric
            final var square = createToeplitz(size, size);
            square.setElementAt(size - 1, 0, square.getElementAt(0, size - 1) + NON_ZERO_VALUE);
            assertFalse(Utils.isSymmetric(square));
            assertToeplitz(square);
            assertPerturbationsDetected(square);

            // square symmetric
            final var symmetric = createToeplitz(size, size);
            for (var j = 0; j < size; j++) {
                for (var i = j + 1; i < size; i++) {
                    symmetric.setElementAt(i, j, symmetric.getElementAt(j, i));
                }
            }
            assertTrue(Utils.isSymmetric(symmetric));
            assertToeplitz(symmetric);
            assertPerturbationsDetected(symmetric);
        }
    }

    /**
     * Checks that rectangular matrices are detected as Toeplitz and that perturbing any of their elements is
     * detected.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenRectangularMatrix_returnsTrueAndDetectsPerturbations() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE);

            final var wide = createToeplitz(size, RECTANGULAR_MULTIPLIER * size);
            assertToeplitz(wide);
            assertPerturbationsDetected(wide);
            final var tall = createToeplitz(RECTANGULAR_MULTIPLIER * size, size);
            assertToeplitz(tall);
            assertPerturbationsDetected(tall);
        }
    }

    /**
     * Checks that any matrix having a single row or column is Toeplitz.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenSingleRowOrColumn_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE);

            assertToeplitz(Matrix.createWithUniformRandomValues(1, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            assertToeplitz(Matrix.createWithUniformRandomValues(1, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            assertToeplitz(Matrix.createWithUniformRandomValues(size, 1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
        }
    }

    /**
     * Checks that values inside an explicit threshold, exactly equal to it and outside of it are handled when
     * detecting Toeplitz matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenValuesAroundThreshold_returnsTrueOnlyWithinThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE);

            final var m1 = new Matrix(size, size);
            m1.setElementAt(size - 1, size - 1, ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isToeplitz(m1, ABSOLUTE_ERROR));
            assertFalse(Utils.isToeplitz(m1));
            m1.setElementAt(size - 1, size - 1, -ABSOLUTE_ERROR / INSIDE_DIVISOR);
            assertTrue(Utils.isToeplitz(m1, ABSOLUTE_ERROR));
            m1.setElementAt(size - 1, size - 1, ABSOLUTE_ERROR);
            assertTrue(Utils.isToeplitz(m1, ABSOLUTE_ERROR));
            m1.setElementAt(size - 1, size - 1, ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isToeplitz(m1, ABSOLUTE_ERROR));
            m1.setElementAt(size - 1, size - 1, -ABSOLUTE_ERROR * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isToeplitz(m1, ABSOLUTE_ERROR));
        }
    }

    /**
     * Checks that the default threshold is used when detecting Toeplitz matrices.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenDefaultThreshold_usesDefaultToeplitzThreshold() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        for (var t = 0; t < TIMES; t++) {
            final var size = randomizer.nextInt(MIN_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE);

            final var m2 = new Matrix(size, size);
            m2.setElementAt(size - 1, size - 1, Utils.DEFAULT_TOEPLITZ_THRESHOLD / INSIDE_DIVISOR);
            assertTrue(Utils.isToeplitz(m2));
            assertFalse(Utils.isToeplitz(m2, 0.0));
            m2.setElementAt(size - 1, size - 1, Utils.DEFAULT_TOEPLITZ_THRESHOLD * OUTSIDE_MULTIPLIER);
            assertFalse(Utils.isToeplitz(m2));
        }
    }

    /**
     * Checks that a drift along a diagonal is detected even when its neighbours differ less than the threshold.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenDiagonalDrifts_returnsFalseUnlessThresholdCoversTheDrift() throws WrongSizeException {
        // neighbours in the diagonal differ less than the threshold, but the drift along it is larger
        final var drift = new Matrix(DRIFT_SIZE, DRIFT_SIZE);
        for (var i = 0; i < DRIFT_SIZE; i++) {
            drift.setElementAt(i, i, i * DRIFT_FACTOR * ABSOLUTE_ERROR);
        }
        assertFalse(Utils.isToeplitz(drift, ABSOLUTE_ERROR));
        assertTrue(Utils.isToeplitz(drift, DRIFT_SIZE * ABSOLUTE_ERROR));
    }

    /**
     * Checks that using a negative threshold to detect Toeplitz matrices fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenNegativeThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var m3 = new Matrix(MIN_TOEPLITZ_SIZE, MIN_TOEPLITZ_SIZE);
        assertThrows(IllegalArgumentException.class, () -> Utils.isToeplitz(m3, -ABSOLUTE_ERROR));
        final var m4 = new Matrix(1, 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.isToeplitz(m4, -ABSOLUTE_ERROR));
    }

    /**
     * Checks that matrices containing NaN at any position are not Toeplitz.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenNaN_returnsFalse() throws WrongSizeException {
        for (var rows = 1; rows <= DRIFT_SIZE; rows++) {
            for (var columns = 1; columns <= DRIFT_SIZE; columns++) {
                final var m = createToeplitz(rows, columns);
                for (var j = 0; j < columns; j++) {
                    for (var i = 0; i < rows; i++) {
                        final var value = m.getElementAt(i, j);
                        m.setElementAt(i, j, Double.NaN);
                        assertFalse(Utils.isToeplitz(m));
                        assertFalse(Utils.isToeplitz(m, Double.POSITIVE_INFINITY));
                        m.setElementAt(i, j, value);
                    }
                }
            }
        }

        // constant NaN diagonals
        final var m = new Matrix(DRIFT_SIZE, DRIFT_SIZE);
        m.initialize(Double.NaN);
        assertFalse(Utils.isToeplitz(m));

        // NaN threshold does not accept different values
        assertFalse(Utils.isToeplitz(Matrix.diagonal(new double[]{0.0, NON_ZERO_VALUE}), Double.NaN));
    }

    /**
     * Checks that infinite values are only Toeplitz when they are constant along a diagonal.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void isToeplitz_whenInfiniteValues_returnsTrueOnlyWhenConstantAlongDiagonal() throws WrongSizeException {
        final var m = new Matrix(DRIFT_SIZE, DRIFT_SIZE);
        for (var i = 0; i < DRIFT_SIZE; i++) {
            m.setElementAt(i, i, Double.POSITIVE_INFINITY);
        }
        assertToeplitz(m);

        m.setElementAt(1, 1, Double.NEGATIVE_INFINITY);
        assertFalse(Utils.isToeplitz(m));
        m.setElementAt(1, 1, 0.0);
        assertFalse(Utils.isToeplitz(m));
    }

    /**
     * Checks that the dot product of two arrays is the sum of the products of their elements.
     */
    @Test
    void dotProduct_whenTwoArrays_returnsSumOfProducts() {
        final var fixture = createDotProductFixture();

        final var result = Utils.dotProduct(fixture.input1(), fixture.input2());

        // check correctness
        assertEquals(fixture.expectedResult(), result, 0.0);
    }

    /**
     * Checks that the dot product of arrays having different lengths fails.
     */
    @Test
    void dotProduct_whenArraysHaveDifferentLengths_throwsIllegalArgumentException() {
        final var fixture = createDotProductFixture();
        final var input1 = fixture.input1();
        final var input2 = fixture.input2();

        final var wrongArray = new double[fixture.length() + 1];
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(input1, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(wrongArray, input2));
    }

    /**
     * Checks that the dot product of two arrays and its jacobians are computed.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenTwoArraysAndJacobians_storesJacobians() throws WrongSizeException {
        final var fixture = createDotProductFixture();
        final var input1 = fixture.input1();
        final var input2 = fixture.input2();

        final var jacobian1 = new Matrix(1, fixture.length());
        final var jacobian2 = new Matrix(1, fixture.length());
        final var result = Utils.dotProduct(input1, input2, jacobian1, jacobian2);

        // check correctness
        assertEquals(fixture.expectedResult(), result, 0.0);

        assertArrayEquals(input1, jacobian1.getBuffer(), 0.0);
        assertArrayEquals(input2, jacobian2.getBuffer(), 0.0);
    }

    /**
     * Checks that the dot product of two arrays with jacobians fails when arrays or jacobians have the wrong size.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenTwoArraysAndWrongSizes_throwsIllegalArgumentException() throws WrongSizeException {
        final var fixture = createDotProductFixture();
        final var input1 = fixture.input1();
        final var input2 = fixture.input2();

        final var jacobian1 = new Matrix(1, fixture.length());
        final var jacobian2 = new Matrix(1, fixture.length());
        final var wrongArray = new double[fixture.length() + 1];

        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(wrongArray, input2, jacobian1, jacobian2));
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(input1, wrongArray, jacobian1, jacobian2));
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(input1, input2,
                new Matrix(1, 1), jacobian2));
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(input1, input2, jacobian1,
                new Matrix(1, 1)));
    }

    /**
     * Checks that the dot product of a row matrix and a column matrix is the sum of the products of their
     * elements.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenRowAndColumnMatrices_returnsSumOfProducts() throws WrongSizeException {
        final var fixture = createDotProductFixture();

        final var m1 = Matrix.newFromArray(fixture.input1(), false);
        final var m2 = Matrix.newFromArray(fixture.input2(), true);

        final var result = Utils.dotProduct(m1, m2);

        // check correctness
        assertEquals(fixture.expectedResult(), result, 0.0);
    }

    /**
     * Checks that the dot product of matrices having the wrong size fails.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenMatricesHaveWrongSize_throwsWrongSizeException() throws WrongSizeException {
        final var fixture = createDotProductFixture();

        final var m1 = Matrix.newFromArray(fixture.input1(), false);
        final var m2 = Matrix.newFromArray(fixture.input2(), true);

        final var wrongMatrix = new Matrix(fixture.length() + 1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.dotProduct(m1, wrongMatrix));
        assertThrows(WrongSizeException.class, () -> Utils.dotProduct(wrongMatrix, m2));
    }

    /**
     * Checks that the dot product of a row matrix and a column matrix and its jacobians are computed.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenRowAndColumnMatricesAndJacobians_storesJacobians() throws WrongSizeException {
        final var fixture = createDotProductFixture();

        final var m1 = Matrix.newFromArray(fixture.input1(), false);
        final var m2 = Matrix.newFromArray(fixture.input2(), true);
        final var jacobian1 = new Matrix(1, fixture.length());
        final var jacobian2 = new Matrix(1, fixture.length());

        final var result = Utils.dotProduct(m1, m2, jacobian1, jacobian2);

        // check correctness
        assertEquals(fixture.expectedResult(), result, 0.0);

        assertArrayEquals(m1.getBuffer(), jacobian1.getBuffer(), 0.0);
        assertArrayEquals(m2.getBuffer(), jacobian2.getBuffer(), 0.0);
    }

    /**
     * Checks that the dot product of matrices with jacobians fails when matrices or jacobians have the wrong size.
     *
     * @throws WrongSizeException if matrices cannot be created.
     */
    @Test
    void dotProduct_whenMatricesAndJacobiansHaveWrongSize_throwsException() throws WrongSizeException {
        final var fixture = createDotProductFixture();

        final var m1 = Matrix.newFromArray(fixture.input1(), false);
        final var m2 = Matrix.newFromArray(fixture.input2(), true);
        final var jacobian1 = new Matrix(1, fixture.length());
        final var jacobian2 = new Matrix(1, fixture.length());

        final var wrongMatrix = new Matrix(fixture.length() + 1, 1);
        assertThrows(WrongSizeException.class, () -> Utils.dotProduct(wrongMatrix, m2, jacobian1, jacobian2));
        assertThrows(WrongSizeException.class, () -> Utils.dotProduct(m1, wrongMatrix, jacobian1, jacobian2));

        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(m1, m2, new Matrix(1, 1),
                jacobian2));
        assertThrows(IllegalArgumentException.class, () -> Utils.dotProduct(m1, m2, jacobian1,
                new Matrix(1, 1)));
    }

    /**
     * Checks that the square root of the Schur complement of A and the inverse block are computed starting from
     * the origin.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartWithSqrtAndInverseBlock_returnsSquareRootOfSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var iA = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), true, true, result, iA);

        // result is the sqr root of the Schur complement of A
        assertSquareRootOfSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that the Schur complement of A and the inverse block are computed starting from the origin.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartWithoutSqrtAndInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var iA = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), true, false, result, iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that the square root of the Schur complement of D and the inverse block are computed starting from
     * the end.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndWithSqrtAndInverseBlock_returnsSquareRootOfSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), false, true, result, iA);

        // result is the sqrt root of the Schur complement of D
        assertSquareRootOfSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that the Schur complement of D and the inverse block are computed starting from the end.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndWithoutSqrtAndInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), false, false, result, iA);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that computing the Schur complement with sqrt flag and inverse block fails when the matrix is not
     * square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenSqrtFlagAndInvalidArguments_throwsIllegalArgumentException() throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result3 = new Matrix(size - pos, size - pos);
        final var iA2 = new Matrix(pos, pos);
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurc(wrong, pos, true, true, result3, iA2));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurc(m, size, true, true, result3, iA2));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurc(m, 0, true, true, result3, iA2));
    }

    /**
     * Checks that computing the Schur complement with sqrt flag and inverse block fails when the matrix is
     * singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenSqrtFlagAndSingularMatrix_throwsRankDeficientMatrixException() throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var result3 = new Matrix(size - pos, size - pos);
        final var iA2 = new Matrix(pos, pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class,
                () -> Utils.schurc(m2, pos, true, true, result3, iA2));
    }

    /**
     * Checks that the Schur complement of A and the inverse block are computed starting from the origin without
     * sqrt flag.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartAndInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var iA = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), true, result, iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that the Schur complement of D and the inverse block are computed starting from the end without sqrt
     * flag.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndAndInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), false, result, iA);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that computing the Schur complement with from start flag and inverse block fails when the matrix is
     * not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenFromStartFlagAndInvalidArguments_throwsIllegalArgumentException() throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result4 = new Matrix(pos, pos);
        final var iA3 = new Matrix(size - pos, size - pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(wrong, pos, false, result4, iA3));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, size, true, result4, iA3));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, 0, false, result4, iA3));
    }

    /**
     * Checks that computing the Schur complement with from start flag and inverse block fails when the matrix is
     * singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenFromStartFlagAndSingularMatrix_throwsRankDeficientMatrixException() throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var result4 = new Matrix(pos, pos);
        final var iA3 = new Matrix(size - pos, size - pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.schurc(m2, pos, true, result4, iA3));
    }

    /**
     * Checks that the Schur complement of A and the inverse block are computed for a given position.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenPositionAndInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var iA = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), result, iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that computing the Schur complement for a given position and inverse block fails when the matrix is
     * not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenPositionAndInvalidArguments_throwsIllegalArgumentException() throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result5 = new Matrix(size - pos, size - pos);
        final var iA4 = new Matrix(pos, pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(wrong, pos, result5, iA4));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, size, result5, iA4));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, 0, result5, iA4));
    }

    /**
     * Checks that computing the Schur complement for a given position and inverse block fails when the matrix is
     * singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenPositionAndSingularMatrix_throwsRankDeficientMatrixException() throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var result5 = new Matrix(size - pos, size - pos);
        final var iA4 = new Matrix(pos, pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.schurc(m2, pos, result5, iA4));
    }

    /**
     * Checks that the square root of the Schur complement of A is computed starting from the origin, without
     * inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartWithSqrtAndNoInverseBlock_returnsSquareRootOfSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), true, true, result);

        assertSquareRootOfSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that the Schur complement of A is computed starting from the origin, without sqrt flag nor inverse
     * block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartWithoutSqrtAndNoInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), true, false, result);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that the square root of the Schur complement of D is computed starting from the end, without inverse
     * block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndWithSqrtAndNoInverseBlock_returnsSquareRootOfSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), false, true, result);

        assertSquareRootOfSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that the Schur complement of D is computed starting from the end, without sqrt flag nor inverse
     * block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndWithoutSqrtAndNoInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), false, false, result);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that computing the Schur complement with sqrt flag and no inverse block fails when the matrix is not
     * square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenSqrtFlagAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result6 = new Matrix(pos, pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(wrong, pos, true, true, result6));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, size, true, true, result6));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, 0, true, true, result6));
    }

    /**
     * Checks that the Schur complement of A is computed starting from the origin, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromStartAndNoInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), true, result);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that the Schur complement of D is computed starting from the end, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenFromEndAndNoInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.pos(), f.pos());
        Utils.schurc(f.m(), f.pos(), false, result);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that computing the Schur complement with from start flag and no inverse block fails when the matrix
     * is not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenFromStartFlagAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result7 = new Matrix(size - pos, size - pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(wrong, pos, false, result7));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, size, true, result7));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, 0, false, result7));
    }

    /**
     * Checks that the Schur complement of A is computed for a given position, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurc_whenPositionAndNoInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        Utils.schurc(f.m(), f.pos(), result);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that computing the Schur complement for a given position and no inverse block fails when the matrix
     * is not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurc_whenPositionAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var result8 = new Matrix(size - pos, size - pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(wrong, pos, result8));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, size, result8));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurc(m, 0, result8));
    }

    /**
     * Checks that a new square root of the Schur complement of A and the inverse block are computed starting from
     * the origin.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartWithSqrtAndInverseBlock_returnsSquareRootOfSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.pos(), f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true, true, iA);

        // result is the sqrt root of the Schur complement of A
        assertSquareRootOfSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that a new Schur complement of A and the inverse block are computed starting from the origin.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartWithoutSqrtAndInverseBlock_returnsSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.pos(), f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true, false, iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that a new square root of the Schur complement of D and the inverse block are computed starting from
     * the end.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndWithSqrtAndInverseBlock_returnsSquareRootOfSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false, true, iA);

        // result is the sqrt root of the Schur complement of D
        assertSquareRootOfSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that a new Schur complement of D and the inverse block are computed starting from the end.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndWithoutSqrtAndInverseBlock_returnsSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false, false, iA);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that computing a new Schur complement with sqrt flag and inverse block fails when the matrix is not
     * square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenSqrtFlagAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var iA5 = new Matrix(size - pos, size - pos);
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(wrong, pos, true, true, iA5));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(m, size, true, true, iA5));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(m, 0, true, true, iA5));
    }

    /**
     * Checks that computing a new Schur complement with sqrt flag and inverse block fails when the matrix is
     * singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenSqrtFlagAndSingularMatrix_throwsRankDeficientMatrixException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var iA5 = new Matrix(size - pos, size - pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class,
                () -> Utils.schurcAndReturnNew(m2, pos, true, true, iA5));
    }

    /**
     * Checks that a new Schur complement of A and the inverse block are computed starting from the origin without
     * sqrt flag.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartAndInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.pos(), f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true, iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that a new Schur complement of D and the inverse block are computed starting from the end without
     * sqrt flag.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndAndInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.size() - f.pos(), f.size() - f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false, iA);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
        assertInverseBlock(f.d(), iA);
    }

    /**
     * Checks that computing a new Schur complement with from start flag and inverse block fails when the matrix is
     * not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenFromStartFlagAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var iA6 = new Matrix(size - pos, size - pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(wrong, pos, false, iA6));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, size, true, iA6));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, 0, false, iA6));
    }

    /**
     * Checks that computing a new Schur complement with from start flag and inverse block fails when the matrix is
     * singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenFromStartFlagAndSingularMatrix_throwsRankDeficientMatrixException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var iA6 = new Matrix(size - pos, size - pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.schurcAndReturnNew(m2, pos, true, iA6));
    }

    /**
     * Checks that a new Schur complement of A and the inverse block are computed for a given position.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenPositionAndInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var iA = new Matrix(f.pos(), f.pos());
        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), iA);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
        assertInverseBlock(f.a(), iA);
    }

    /**
     * Checks that computing a new Schur complement for a given position and inverse block fails when the matrix is
     * not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenPositionAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        final var iA7 = new Matrix(pos, pos);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(wrong, pos, iA7));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, size, iA7));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, 0, iA7));
    }

    /**
     * Checks that computing a new Schur complement for a given position and inverse block fails when the matrix
     * is singular.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenPositionAndSingularMatrix_throwsRankDeficientMatrixException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var size = f.size();
        final var pos = f.pos();

        final var iA7 = new Matrix(pos, pos);
        final var m2 = new Matrix(size, size);
        assertThrows(RankDeficientMatrixException.class, () -> Utils.schurcAndReturnNew(m2, pos, iA7));
    }

    /**
     * Checks that a new square root of the Schur complement of A is computed starting from the origin, without
     * inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartWithSqrtAndNoInverseBlock_returnsSquareRootOfSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true, true);

        // result is the sqrt root of the Schur complement of A
        assertSquareRootOfSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that a new Schur complement of A is computed starting from the origin, without sqrt flag nor inverse
     * block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartWithoutSqrtAndNoInverseBlock_returnsSchurComplementOfA()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true, false);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that a new square root of the Schur complement of D is computed starting from the end, without
     * inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndWithSqrtAndNoInverseBlock_returnsSquareRootOfSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false, true);

        // result is the sqrt root of the Schur complement of D
        assertSquareRootOfSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that a new Schur complement of D is computed starting from the end, without sqrt flag nor inverse
     * block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndWithoutSqrtAndNoInverseBlock_returnsSchurComplementOfD()
            throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false, false);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that computing a new Schur complement with sqrt flag and no inverse block fails when the matrix is
     * not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenSqrtFlagAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(wrong, pos, true, true));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(m, size, true, true));
        assertThrows(IllegalArgumentException.class,
                () -> Utils.schurcAndReturnNew(m, 0, true, true));
    }

    /**
     * Checks that a new Schur complement of A is computed starting from the origin, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromStartAndNoInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), true);

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that a new Schur complement of D is computed starting from the end, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenFromEndAndNoInverseBlock_returnsSchurComplementOfD() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos(), false);

        assertSchurComplement(result, f.schurComplementOfD(), f.pos());
    }

    /**
     * Checks that computing a new Schur complement with from start flag and no inverse block fails when the matrix
     * is not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenFromStartFlagAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(wrong, pos, false));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, size, true));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, 0, false));
    }

    /**
     * Checks that a new Schur complement of A is computed for a given position, without inverse block.
     *
     * @throws AlgebraException if matrices cannot be decomposed.
     */
    @Test
    void schurcAndReturnNew_whenPositionAndNoInverseBlock_returnsSchurComplementOfA() throws AlgebraException {
        final var f = createSchurFixture();

        final var result = Utils.schurcAndReturnNew(f.m(), f.pos());

        assertSchurComplement(result, f.schurComplementOfA(), f.size() - f.pos());
    }

    /**
     * Checks that computing a new Schur complement for a given position and no inverse block fails when the
     * matrix is not square, or when the position is not valid.
     *
     * @throws AlgebraException if matrices cannot be created.
     */
    @Test
    void schurcAndReturnNew_whenPositionAndNoInverseBlockAndInvalidArguments_throwsIllegalArgumentException()
            throws AlgebraException {
        final var f = createSchurFixture();
        final var m = f.m();
        final var size = f.size();
        final var pos = f.pos();

        final var wrong = new Matrix(size, size + 1);
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(wrong, pos));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, size));
        assertThrows(IllegalArgumentException.class, () -> Utils.schurcAndReturnNew(m, 0));
    }

    /**
     * Verifies that skewMatrix of an array resizes the result matrix when it has a wrong size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenArrayAndResultHasWrongSize_resizesResult() throws WrongSizeException {
        final var array = new double[]{1.0, 2.0, 3.0};
        final var result = new Matrix(1, 1);

        Utils.skewMatrix(array, result);

        assertEquals(VECTOR_SIZE, result.getRows());
        assertEquals(VECTOR_SIZE, result.getColumns());
    }

    /**
     * Verifies that skewMatrix of a column matrix resizes the result matrix when it has a wrong size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenColumnMatrixAndResultHasWrongSize_resizesResult() throws WrongSizeException {
        final var column = new Matrix(VECTOR_SIZE, 1);
        final var result = new Matrix(1, 1);

        Utils.skewMatrix(column, result);

        assertEquals(VECTOR_SIZE, result.getRows());
        assertEquals(VECTOR_SIZE, result.getColumns());
    }

    /**
     * Verifies that skewMatrix throws {@link WrongSizeException} when the array does not have 3 elements.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenArrayHasWrongLength_throwsWrongSizeException() throws WrongSizeException {
        final var array = new double[SHORT_SIZE];
        final var result = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        assertThrows(WrongSizeException.class, () -> Utils.skewMatrix(array, result));
    }

    /**
     * Verifies that skewMatrix of a row vector returns a square skew-symmetric matrix.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenRowVector_returnsSkewMatrix() throws WrongSizeException {
        final var row = new Matrix(1, VECTOR_SIZE);
        row.setElementAt(0, 1, 1.0);

        final var skew = Utils.skewMatrix(row);

        assertEquals(VECTOR_SIZE, skew.getRows());
        assertEquals(VECTOR_SIZE, skew.getColumns());
    }

    /**
     * Verifies that skewMatrix throws {@link WrongSizeException} when the matrix is not a vector.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenMatrixIsNotVector_throwsWrongSizeException() throws WrongSizeException {
        final var wrong = new Matrix(SHORT_SIZE, SHORT_SIZE);

        assertThrows(WrongSizeException.class, () -> Utils.skewMatrix(wrong));
    }

    /**
     * Verifies that skewMatrix with a result matrix throws {@link WrongSizeException} when the matrix is not a vector.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void skewMatrix_whenMatrixIsNotVectorAndResultProvided_throwsWrongSizeException() throws WrongSizeException {
        final var wrong = new Matrix(SHORT_SIZE, SHORT_SIZE);
        final var result = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        assertThrows(WrongSizeException.class, () -> Utils.skewMatrix(wrong, result));
    }

    /**
     * Verifies that crossProduct throws {@link WrongSizeException} when the arrays have different lengths.
     */
    @Test
    void crossProduct_whenArraysHaveDifferentLengths_throwsWrongSizeException() {
        final var v1 = new double[SHORT_SIZE];
        final var v2 = new double[VECTOR_SIZE];

        assertThrows(WrongSizeException.class, () -> Utils.crossProduct(v1, v2));
    }

    /**
     * Verifies that crossProduct computes the result and both Jacobians of the unit vectors.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void crossProduct_whenJacobiansProvided_computesJacobians() throws WrongSizeException {
        final var v1 = new double[]{1.0, 0.0, 0.0};
        final var v2 = new double[]{0.0, 1.0, 0.0};
        final var jacobian1 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        final var jacobian2 = new Matrix(VECTOR_SIZE, VECTOR_SIZE);

        final var result = Utils.crossProduct(v1, v2, jacobian1, jacobian2);

        assertEquals(1.0, result[2], ABSOLUTE_ERROR);
        assertEquals(1.0, jacobian1.getElementAt(1, 2), ABSOLUTE_ERROR);
        assertEquals(1.0, jacobian2.getElementAt(0, 2), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that isSymmetric throws {@link IllegalArgumentException} when the threshold is negative.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetric_whenNegativeThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var square = Matrix.identity(VECTOR_SIZE, VECTOR_SIZE);

        assertThrows(IllegalArgumentException.class, () -> Utils.isSymmetric(square, NEGATIVE_THRESHOLD));
    }

    /**
     * Verifies that isSymmetric returns false when the matrix is not square.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetric_whenNonSquareMatrix_returnsFalse() throws WrongSizeException {
        final var nonSquare = new Matrix(VECTOR_SIZE, SHORT_SIZE);

        assertFalse(Utils.isSymmetric(nonSquare, ROUND_ERROR));
    }

    /**
     * Verifies that isFinite returns true when all elements are finite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isFinite_whenAllElementsAreFinite_returnsTrue() throws WrongSizeException {
        final var m = Matrix.createWithUniformRandomValues(MAX_TOEPLITZ_SIZE, MAX_TOEPLITZ_SIZE, MIN_RANDOM_VALUE,
                MAX_RANDOM_VALUE);

        assertTrue(Utils.isFinite(m));
    }

    /**
     * Verifies that isFinite returns false when an element is NaN.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isFinite_whenElementIsNaN_returnsFalse() throws WrongSizeException {
        final var m = Matrix.identity(VECTOR_SIZE, VECTOR_SIZE);
        m.setElementAt(1, 2, Double.NaN);

        assertFalse(Utils.isFinite(m));
    }

    /**
     * Verifies that isFinite returns false when an element is positive infinity.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isFinite_whenElementIsPositiveInfinity_returnsFalse() throws WrongSizeException {
        final var m = Matrix.identity(VECTOR_SIZE, VECTOR_SIZE);
        m.setElementAt(1, 2, Double.POSITIVE_INFINITY);

        assertFalse(Utils.isFinite(m));
    }

    /**
     * Verifies that isFinite returns false when an element is negative infinity.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isFinite_whenElementIsNegativeInfinity_returnsFalse() throws WrongSizeException {
        final var m = Matrix.identity(VECTOR_SIZE, VECTOR_SIZE);
        m.setElementAt(1, 2, Double.NEGATIVE_INFINITY);

        assertFalse(Utils.isFinite(m));
    }

    /**
     * Verifies that the covariance checks accept identity matrices of several sizes as positive definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenIdentity_returnsTrue() throws WrongSizeException {
        for (final var size : new int[]{COV_SIZE_ONE, COV_SIZE_TWO, COV_SIZE_THREE, COV_SIZE_LARGE}) {
            assertCovarianceChecks(Matrix.identity(size, size), true, true);
        }
    }

    /**
     * Verifies that the covariance checks accept a diagonal matrix with diagonal elements of very different scales.
     */
    @Test
    void isSymmetricPositiveDefinite_whenDiagonalWithDifferentScales_returnsTrue() {
        final var m = Matrix.diagonal(new double[]{COV_LARGE_DIAGONAL, 1.0, COV_SMALL_DIAGONAL});

        assertCovarianceChecks(m, true, true);
    }

    /**
     * Verifies that the covariance checks accept full positive definite matrices, in agreement with the Cholesky
     * decomposer.
     *
     * @throws AlgebraException if a decomposition fails.
     */
    @Test
    void isSymmetricPositiveDefinite_whenFullPositiveDefiniteMatrix_returnsTrue() throws AlgebraException {
        for (final var size : new int[]{COV_SIZE_TWO, COV_SIZE_THREE, COV_SIZE_LARGE}) {
            final var m = createRandomPositiveDefinite(size);

            final var decomposer = new CholeskyDecomposer(m);
            decomposer.decompose();
            assertTrue(decomposer.isSPD());

            assertCovarianceChecks(m, true, true);
        }
    }

    /**
     * Verifies that a diagonal matrix with a zero variance is semi-definite but not definite.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenZeroVariance_returnsTrueAndDefiniteFalse() {
        final var m = Matrix.diagonal(new double[]{2.0, 0.0, 1.0});

        assertCovarianceChecks(m, false, true);
    }

    /**
     * Verifies that rank-deficient full matrices are semi-definite but not definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenRankDeficientMatrix_returnsTrueAndDefiniteFalse()
            throws WrongSizeException {
        assertCovarianceChecks(createRandomRankDeficient(COV_SIZE_THREE, COV_RANK_SMALL), false, true);
        assertCovarianceChecks(createRandomRankDeficient(COV_SIZE_LARGE, COV_RANK_LARGE), false, true);
    }

    /**
     * Verifies that the zero matrix is semi-definite but not definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenZeroMatrix_returnsTrueAndDefiniteFalse() throws WrongSizeException {
        assertCovarianceChecks(new Matrix(COV_SIZE_THREE, COV_SIZE_THREE), false, true);
    }

    /**
     * Verifies that an indefinite matrix whose 2x2 principal minors are non-negative is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenIndefiniteWithNonNegativeMinors_returnsFalse()
            throws WrongSizeException {
        assertCovarianceChecks(fromRows(INDEFINITE_NON_NEGATIVE_MINORS), false, false);
    }

    /**
     * Verifies that a matrix with a negative diagonal element is rejected.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenNegativeDiagonalElement_returnsFalse() {
        assertCovarianceChecks(Matrix.diagonal(new double[]{2.0, -ABSOLUTE_ERROR, 1.0}), false, false);
    }

    /**
     * Verifies that a matrix with a zero diagonal element and a non-zero off-diagonal element is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenZeroDiagonalWithOffDiagonal_returnsFalse()
            throws WrongSizeException {
        assertCovarianceChecks(fromRows(ZERO_DIAGONAL_NON_ZERO_OFF_DIAGONAL), false, false);
    }

    /**
     * Verifies that a 1x1 matrix with a negative value is rejected.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenNegativeOneByOne_returnsFalse() {
        assertCovarianceChecks(Matrix.diagonal(new double[]{-1.0}), false, false);
    }

    /**
     * Verifies that a 1x1 zero matrix is semi-definite but not definite.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenZeroOneByOne_returnsTrueAndDefiniteFalse() {
        assertCovarianceChecks(Matrix.diagonal(new double[]{0.0}), false, true);
    }

    /**
     * Verifies that a 1x1 matrix with a positive value is definite.
     */
    @Test
    void isSymmetricPositiveDefinite_whenPositiveOneByOne_returnsTrue() {
        assertCovarianceChecks(Matrix.diagonal(new double[]{2.0}), true, true);
    }

    /**
     * Verifies that a positive definite covariance mixing components of very different units (standard deviations
     * seven orders of magnitude apart) is accepted by all covariance checks.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenMixedUnitsCovariance_returnsTrue() throws WrongSizeException {
        final var m = mixedUnitsCovariance();

        assertCovarianceChecks(m, true, true);
    }

    /**
     * Verifies that an asymmetry between the small-variance components of a mixed-units covariance is rejected,
     * even if it is negligible with respect to the largest variance.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenAsymmetryBetweenSmallVariances_returnsFalse() throws WrongSizeException {
        final var m = mixedUnitsCovariance();
        final var smallCovariance = COV_SMALL_STD * COV_SMALL_STD;
        m.setElementAt(1, 2, m.getElementAt(1, 2) + COV_SMALL_ASYMMETRY * smallCovariance);

        assertCovarianceChecks(m, false, false);
    }

    /**
     * Verifies that a zero variance whose component is correlated with another one is rejected, because such a
     * matrix is not positive semi-definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenZeroVarianceWithCrossCovariance_returnsFalse() throws WrongSizeException {
        final var m = Matrix.diagonal(new double[]{1.0, 0.0});
        m.setElementAt(0, 1, COV_SMALL_DIAGONAL);
        m.setElementAt(1, 0, COV_SMALL_DIAGONAL);

        assertCovarianceChecks(m, false, false);
    }

    /**
     * Verifies that a zero variance whose component has a cross-covariance only in the lower triangle is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenZeroVarianceWithLowerCrossCovariance_returnsFalse() throws WrongSizeException {
        final var m = Matrix.diagonal(new double[]{1.0, 0.0});
        m.setElementAt(1, 0, COV_SMALL_DIAGONAL);

        assertCovarianceChecks(m, false, false);
    }

    /**
     * Verifies that a singular covariance with huge but finite elements is accepted as positive semi-definite,
     * without overflowing.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenHugeSingularMatrix_returnsTrueAndDefiniteFalse()
            throws WrongSizeException {
        final var m = new Matrix(COV_SIZE_TWO, COV_SIZE_TWO);
        m.initialize(COV_HUGE_VALUE);

        assertCovarianceChecks(m, false, true);
    }

    /**
     * Verifies that a positive definite covariance with huge but finite elements is accepted, without overflowing.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenHugePositiveDefiniteMatrix_returnsTrue() throws WrongSizeException {
        final var m = fromRows(POSITIVE_DEFINITE_2X2);
        m.multiplyByScalar(COV_HUGE_VALUE);

        assertCovarianceChecks(m, true, true);
    }

    /**
     * Verifies that an asymmetry inside the default relative threshold is tolerated, and outside it is rejected,
     * both for a matrix of unit scale and for a matrix scaled by a large factor.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenAsymmetryAroundDefaultThreshold_isRelativeToScale()
            throws WrongSizeException {
        for (final var scale : new double[]{1.0, COV_LARGE_SCALE}) {
            final var inside = perturbedPositiveDefinite(scale, Utils.DEFAULT_COVARIANCE_THRESHOLD / INSIDE_DIVISOR);
            final var outside = perturbedPositiveDefinite(scale, Utils.DEFAULT_COVARIANCE_THRESHOLD
                    * OUTSIDE_MULTIPLIER);

            assertTrue(Utils.isSymmetricPositiveDefinite(inside));
            assertTrue(Utils.isSymmetricPositiveSemiDefinite(inside));
            assertTrue(Utils.isValidCovariance(inside));
            assertFalse(Utils.isSymmetricPositiveDefinite(outside));
            assertFalse(Utils.isSymmetricPositiveSemiDefinite(outside));
            assertFalse(Utils.isValidCovariance(outside));
        }
    }

    /**
     * Verifies that an asymmetry inside an explicit relative threshold is tolerated, and outside it is rejected,
     * both for a matrix of unit scale and for a matrix scaled by a large factor.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenAsymmetryAroundExplicitThreshold_isRelativeToScale()
            throws WrongSizeException {
        for (final var scale : new double[]{1.0, COV_LARGE_SCALE}) {
            final var inside = perturbedPositiveDefinite(scale, COV_THRESHOLD / INSIDE_DIVISOR);
            final var outside = perturbedPositiveDefinite(scale, COV_THRESHOLD * OUTSIDE_MULTIPLIER);

            assertTrue(Utils.isSymmetricPositiveDefinite(inside, COV_THRESHOLD));
            assertTrue(Utils.isSymmetricPositiveSemiDefinite(inside, COV_THRESHOLD));
            assertTrue(Utils.isValidCovariance(inside, COV_THRESHOLD));
            assertFalse(Utils.isSymmetricPositiveDefinite(outside, COV_THRESHOLD));
            assertFalse(Utils.isSymmetricPositiveSemiDefinite(outside, COV_THRESHOLD));
            assertFalse(Utils.isValidCovariance(outside, COV_THRESHOLD));
        }
    }

    /**
     * Verifies that non-finite values on the diagonal are rejected without throwing exceptions.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenNonFiniteDiagonal_returnsFalse() throws WrongSizeException {
        for (final var value : NON_FINITE_VALUES) {
            final var m = fromRows(POSITIVE_DEFINITE_2X2);
            m.setElementAt(1, 1, value);

            assertCovarianceChecks(m, false, false);
        }
    }

    /**
     * Verifies that non-finite values off the diagonal are rejected without throwing exceptions.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenNonFiniteOffDiagonal_returnsFalse() throws WrongSizeException {
        for (final var value : NON_FINITE_VALUES) {
            final var m = fromRows(POSITIVE_DEFINITE_2X2);
            m.setElementAt(0, 1, value);

            assertCovarianceChecks(m, false, false);
        }
    }

    /**
     * Verifies that non-finite values in the lower triangle are rejected without throwing exceptions.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenNonFiniteLowerTriangle_returnsFalse() throws WrongSizeException {
        for (final var value : NON_FINITE_VALUES) {
            final var m = fromRows(POSITIVE_DEFINITE_2X2);
            m.setElementAt(1, 0, value);

            assertCovarianceChecks(m, false, false);
        }
    }

    /**
     * Verifies that matrices having more rows than columns are rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenMoreRowsThanColumns_returnsFalse() throws WrongSizeException {
        assertNonSquareRejected(new Matrix(COV_SIZE_THREE, COV_SIZE_TWO));
    }

    /**
     * Verifies that matrices having more columns than rows are rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenMoreColumnsThanRows_returnsFalse() throws WrongSizeException {
        assertNonSquareRejected(new Matrix(COV_SIZE_TWO, COV_SIZE_THREE));
    }

    /**
     * Verifies that isSymmetricPositiveDefinite rejects invalid thresholds.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenInvalidThreshold_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var m = Matrix.identity(COV_SIZE_THREE, COV_SIZE_THREE);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(m, NEGATIVE_THRESHOLD)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(m, Double.NaN)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(m, COV_SIZE_THREE, NEGATIVE_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(m, COV_SIZE_THREE, Double.NaN, workspace)));
    }

    /**
     * Verifies that isSymmetricPositiveSemiDefinite rejects invalid thresholds.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenInvalidThreshold_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var m = Matrix.identity(COV_SIZE_THREE, COV_SIZE_THREE);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(m, NEGATIVE_THRESHOLD)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(m, Double.NaN)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(m, COV_SIZE_THREE, NEGATIVE_THRESHOLD,
                                workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(m, COV_SIZE_THREE, Double.NaN, workspace)));
    }

    /**
     * Verifies that isValidCovariance rejects invalid thresholds.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenInvalidThreshold_throwsIllegalArgumentException() throws WrongSizeException {
        final var m = Matrix.identity(COV_SIZE_THREE, COV_SIZE_THREE);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(m, NEGATIVE_THRESHOLD)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(m, Double.NaN)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(m, COV_SIZE_THREE, NEGATIVE_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(m, COV_SIZE_THREE, Double.NaN, workspace)));
    }

    /**
     * Verifies that isSymmetricPositiveDefinite rejects invalid block sizes and workspaces.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveDefinite_whenInvalidBlock_throwsIllegalArgumentException() throws WrongSizeException {
        final var rowsMatrix = new Matrix(COV_SIZE_TWO, COV_SIZE_THREE);
        final var columnsMatrix = new Matrix(COV_SIZE_THREE, COV_SIZE_TWO);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];
        final var shortWorkspace = new double[COV_SIZE_TWO * COV_SIZE_TWO - 1];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(rowsMatrix, 0, COV_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(rowsMatrix, COV_SIZE_THREE, COV_THRESHOLD,
                                workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(columnsMatrix, COV_SIZE_THREE, COV_THRESHOLD,
                                workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveDefinite(rowsMatrix, COV_SIZE_TWO, COV_THRESHOLD,
                                shortWorkspace)));
    }

    /**
     * Verifies that isSymmetricPositiveSemiDefinite rejects invalid block sizes and workspaces.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isSymmetricPositiveSemiDefinite_whenInvalidBlock_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var rowsMatrix = new Matrix(COV_SIZE_TWO, COV_SIZE_THREE);
        final var columnsMatrix = new Matrix(COV_SIZE_THREE, COV_SIZE_TWO);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];
        final var shortWorkspace = new double[COV_SIZE_TWO * COV_SIZE_TWO - 1];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(rowsMatrix, 0, COV_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(rowsMatrix, COV_SIZE_THREE, COV_THRESHOLD,
                                workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(columnsMatrix, COV_SIZE_THREE, COV_THRESHOLD,
                                workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isSymmetricPositiveSemiDefinite(rowsMatrix, COV_SIZE_TWO, COV_THRESHOLD,
                                shortWorkspace)));
    }

    /**
     * Verifies that isValidCovariance rejects invalid block sizes and workspaces.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenInvalidBlock_throwsIllegalArgumentException() throws WrongSizeException {
        final var rowsMatrix = new Matrix(COV_SIZE_TWO, COV_SIZE_THREE);
        final var columnsMatrix = new Matrix(COV_SIZE_THREE, COV_SIZE_TWO);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];
        final var shortWorkspace = new double[COV_SIZE_TWO * COV_SIZE_TWO - 1];

        assertAll(
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(rowsMatrix, 0, COV_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(rowsMatrix, COV_SIZE_THREE, COV_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(columnsMatrix, COV_SIZE_THREE, COV_THRESHOLD, workspace)),
                () -> assertThrows(IllegalArgumentException.class,
                        () -> Utils.isValidCovariance(rowsMatrix, COV_SIZE_TWO, COV_THRESHOLD, shortWorkspace)));
    }

    /**
     * Verifies that only the requested leading block is checked: the 2x2 block is a valid covariance, but the
     * whole 3x3 matrix is not.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenLeadingBlockIsValidButWholeMatrixIsNot_checksOnlyBlock() throws WrongSizeException {
        final var m = fromRows(NEGATIVE_LAST_VARIANCE);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];

        assertTrue(Utils.isValidCovariance(m, COV_SIZE_TWO, COV_THRESHOLD, workspace));
        assertTrue(Utils.isSymmetricPositiveDefinite(m, COV_SIZE_TWO, COV_THRESHOLD, workspace));
        assertTrue(Utils.isSymmetricPositiveSemiDefinite(m, COV_SIZE_TWO, COV_THRESHOLD, workspace));
        assertFalse(Utils.isValidCovariance(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
        assertFalse(Utils.isSymmetricPositiveDefinite(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
        assertFalse(Utils.isSymmetricPositiveSemiDefinite(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
    }

    /**
     * Verifies that a non-square matrix having a valid leading square block is accepted when that block is
     * requested.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenNonSquareMatrixWithValidLeadingBlock_returnsTrue() throws WrongSizeException {
        final var m = fromRows(POSITIVE_DEFINITE_3X4);
        final var workspace = new double[COV_SIZE_THREE * COV_SIZE_THREE];

        assertTrue(Utils.isValidCovariance(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
        assertTrue(Utils.isSymmetricPositiveDefinite(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
        assertTrue(Utils.isSymmetricPositiveSemiDefinite(m, COV_SIZE_THREE, COV_THRESHOLD, workspace));
    }

    /**
     * Verifies that reusing the same workspace in consecutive calls gives the same results.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenWorkspaceIsReused_givesSameResults() throws WrongSizeException {
        final var valid = fromRows(POSITIVE_DEFINITE_2X2);
        final var invalid = fromRows(ZERO_DIAGONAL_NON_ZERO_OFF_DIAGONAL);
        final var workspace = new double[COV_SIZE_TWO * COV_SIZE_TWO];

        for (var i = 0; i < TIMES; i++) {
            assertTrue(Utils.isValidCovariance(valid, COV_SIZE_TWO, COV_THRESHOLD, workspace));
            assertFalse(Utils.isValidCovariance(invalid, COV_SIZE_TWO, COV_THRESHOLD, workspace));
        }
    }

    /**
     * Asserts the results of all covariance checks and of all their overloads for a square matrix.
     *
     * @param m                  matrix to be checked.
     * @param expectedDefinite   expected result of the positive definite check.
     * @param expectedSemiDefinite expected result of the positive semi-definite and covariance validity checks.
     */
    private static void assertCovarianceChecks(
            final Matrix m, final boolean expectedDefinite, final boolean expectedSemiDefinite) {
        final var size = m.getRows();
        final var workspace = new double[size * size];

        assertEquals(expectedDefinite, Utils.isSymmetricPositiveDefinite(m));
        assertEquals(expectedDefinite, Utils.isSymmetricPositiveDefinite(m, COV_THRESHOLD));
        assertEquals(expectedDefinite, Utils.isSymmetricPositiveDefinite(m, size, COV_THRESHOLD, workspace));

        assertEquals(expectedSemiDefinite, Utils.isSymmetricPositiveSemiDefinite(m));
        assertEquals(expectedSemiDefinite, Utils.isSymmetricPositiveSemiDefinite(m, COV_THRESHOLD));
        assertEquals(expectedSemiDefinite, Utils.isSymmetricPositiveSemiDefinite(m, size, COV_THRESHOLD, workspace));

        assertEquals(expectedSemiDefinite, Utils.isValidCovariance(m));
        assertEquals(expectedSemiDefinite, Utils.isValidCovariance(m, COV_THRESHOLD));
        assertEquals(expectedSemiDefinite, Utils.isValidCovariance(m, size, COV_THRESHOLD, workspace));
    }

    /**
     * Asserts that all covariance checks reject a non-square matrix.
     *
     * @param m non-square matrix.
     */
    private static void assertNonSquareRejected(final Matrix m) {
        assertFalse(Utils.isSymmetricPositiveDefinite(m));
        assertFalse(Utils.isSymmetricPositiveDefinite(m, COV_THRESHOLD));
        assertFalse(Utils.isSymmetricPositiveSemiDefinite(m));
        assertFalse(Utils.isSymmetricPositiveSemiDefinite(m, COV_THRESHOLD));
        assertFalse(Utils.isValidCovariance(m));
        assertFalse(Utils.isValidCovariance(m, COV_THRESHOLD));
    }

    /**
     * Creates a matrix from its rows.
     *
     * @param rows values of the matrix, one array per row.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix fromRows(final double[][] rows) throws WrongSizeException {
        final var result = new Matrix(rows.length, rows[0].length);
        for (var i = 0; i < rows.length; i++) {
            for (var j = 0; j < rows[i].length; j++) {
                result.setElementAt(i, j, rows[i][j]);
            }
        }
        return result;
    }

    /**
     * Creates a random symmetric positive definite matrix as A * A' + I.
     *
     * @param size number of rows and columns.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomPositiveDefinite(final int size) throws WrongSizeException {
        final var a = Matrix.createWithUniformRandomValues(size, size, -1.0, 1.0);
        final var result = a.multiplyAndReturnNew(a.transposeAndReturnNew());
        result.add(Matrix.identity(size, size));
        return result;
    }

    /**
     * Creates a random symmetric positive semi-definite matrix of the given rank as B * B'.
     *
     * @param size number of rows and columns.
     * @param rank rank of the matrix, lower than size.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomRankDeficient(final int size, final int rank) throws WrongSizeException {
        final var b = Matrix.createWithUniformRandomValues(size, rank, -1.0, 1.0);
        return b.multiplyAndReturnNew(b.transposeAndReturnNew());
    }

    /**
     * Creates a positive definite 3x3 covariance mixing units, by scaling a correlation matrix with standard
     * deviations of very different magnitude.
     *
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix mixedUnitsCovariance() throws WrongSizeException {
        final var std = new double[]{COV_LARGE_STD, COV_SMALL_STD, COV_SMALL_STD};
        final var result = fromRows(CORRELATION_3X3);
        for (var i = 0; i < std.length; i++) {
            for (var j = 0; j < std.length; j++) {
                result.setElementAt(i, j, result.getElementAt(i, j) * std[i] * std[j]);
            }
        }
        return result;
    }

    /**
     * Creates a symmetric positive definite 2x2 matrix scaled by a factor, whose element (0, 1) is perturbed by a
     * relative amount of {@code sqrt(a_00 * a_11)} (equal to both diagonal elements).
     *
     * @param scale    scale factor of the matrix.
     * @param relative perturbation relative to {@code sqrt(a_00 * a_11)}.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix perturbedPositiveDefinite(final double scale, final double relative)
            throws WrongSizeException {
        final var m = fromRows(POSITIVE_DEFINITE_2X2);
        m.multiplyByScalar(scale);
        final var largestDiagonal = m.getElementAt(0, 0);
        m.setElementAt(0, 1, m.getElementAt(0, 1) + relative * largestDiagonal);
        return m;
    }

    /**
     * Generates random sizes to solve linear systems of equations.
     *
     * @param randomColumnsB true to generate a random number of columns for the parameters matrix, false to use a
     *                       single column.
     * @return generated sizes.
     */
    private static SolveSizes randomSolveSizes(final boolean randomColumnsB) {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_COLUMNS + ROWS_OFFSET, MAX_COLUMNS + ROWS_OFFSET);
        final var columns = randomizer.nextInt(MIN_COLUMNS + COLUMNS_OFFSET, rows - 1);
        final var colsB = randomColumnsB ? randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS) : 1;
        return new SolveSizes(rows, columns, colsB);
    }

    /**
     * Generates random sizes to invert matrices, where the number of rows is always greater than the number of
     * columns.
     *
     * @return generated sizes.
     */
    private static SolveSizes randomInverseSizes() {
        final var randomizer = new UniformRandomizer();
        final var columns = randomizer.nextInt(MIN_COLUMNS + COLUMNS_OFFSET, MAX_COLUMNS + COLUMNS_OFFSET);
        final var rows = randomizer.nextInt(columns + 1, MAX_ROWS + INVERSE_ROWS_OFFSET);
        return new SolveSizes(rows, columns, 1);
    }

    /**
     * Asserts that two matrices are equal within a tolerance.
     *
     * @param expected  expected matrix.
     * @param actual    actual matrix.
     * @param tolerance maximum allowed difference between elements.
     */
    private static void assertMatricesEqual(final Matrix expected, final Matrix actual, final double tolerance) {
        assertTrue(expected.equals(actual, tolerance), "matrices are not equal within tolerance");
    }

    /**
     * Asserts that a matrix is the identity within a tolerance.
     *
     * @param actual    matrix to be checked.
     * @param size      size of the expected identity matrix.
     * @param tolerance maximum allowed difference between elements.
     * @throws WrongSizeException if the identity matrix cannot be created.
     */
    private static void assertIdentity(final Matrix actual, final int size, final double tolerance)
            throws WrongSizeException {
        assertMatricesEqual(Matrix.identity(size, size), actual, tolerance);
    }

    /**
     * Asserts, element by element, that the leading square block of a matrix is the identity within a tolerance.
     *
     * @param identity  matrix to be checked.
     * @param size      size of the block to be checked.
     * @param tolerance maximum allowed difference between elements.
     */
    private static void assertIdentityElements(final Matrix identity, final int size, final double tolerance) {
        for (var j = 0; j < size; j++) {
            for (var i = 0; i < size; i++) {
                if (i == j) {
                    assertEquals(1.0, identity.getElementAt(i, j), tolerance);
                } else {
                    assertEquals(0.0, identity.getElementAt(i, j), tolerance);
                }
            }
        }
    }

    /**
     * Asserts that a jacobian of a skew matrix has the expected elements.
     *
     * @param jacobian jacobian to be checked.
     */
    private static void assertSkewJacobian(final Matrix jacobian) {
        for (var j = 0; j < JACOBIAN_COLUMNS; j++) {
            for (var i = 0; i < JACOBIAN_ROWS; i++) {
                assertEquals(EXPECTED_SKEW_JACOBIAN[i][j], jacobian.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Creates a column matrix containing {@link #MATRIX_VECTOR}.
     *
     * @return a new column matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createColumnMatrix() throws WrongSizeException {
        final var m = new Matrix(VECTOR_SIZE, 1);
        for (var i = 0; i < VECTOR_SIZE; i++) {
            m.setElementAt(i, 0, MATRIX_VECTOR[i]);
        }
        return m;
    }

    /**
     * Creates the matrix whose columns are {@link #CROSS_MATRIX_COLUMNS}.
     *
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createCrossMatrix() throws WrongSizeException {
        final var m = new Matrix(VECTOR_SIZE, VECTOR_SIZE);
        for (var j = 0; j < VECTOR_SIZE; j++) {
            for (var i = 0; i < VECTOR_SIZE; i++) {
                m.setElementAt(i, j, CROSS_MATRIX_COLUMNS[j][i]);
            }
        }
        return m;
    }

    /**
     * Asserts that a matrix contains the columns of {@link #EXPECTED_CROSS_MATRIX_COLUMNS}.
     *
     * @param output matrix to be checked.
     */
    private static void assertCrossMatrix(final Matrix output) {
        for (var j = 0; j < VECTOR_SIZE; j++) {
            for (var i = 0; i < VECTOR_SIZE; i++) {
                assertEquals(EXPECTED_CROSS_MATRIX_COLUMNS[j][i], output.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Creates a random upper triangular matrix (zeros below the diagonal).
     *
     * @param size number of rows and columns.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomUpperTriangularMatrix(final int size) throws WrongSizeException {
        final var upper = Matrix.createWithUniformRandomValues(size, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        for (var j = 0; j < size; j++) {
            for (var i = j + 1; i < size; i++) {
                upper.setElementAt(i, j, 0.0);
            }
        }
        return upper;
    }

    /**
     * Creates a random lower triangular matrix (zeros above the diagonal).
     *
     * @param size number of rows and columns.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createRandomLowerTriangularMatrix(final int size) throws WrongSizeException {
        final var lower = Matrix.createWithUniformRandomValues(size, size, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        for (var j = 0; j < size; j++) {
            for (var i = j + 1; i < size; i++) {
                lower.setElementAt(j, i, 0.0);
            }
        }
        return lower;
    }

    /**
     * Creates a Toeplitz matrix having random values.
     *
     * @param rows    number of rows.
     * @param columns number of columns.
     * @return a new Toeplitz matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    private static Matrix createToeplitz(final int rows, final int columns) throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var r = new double[rows + columns - 1];
        randomizer.fill(r, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var result = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                result.setElementAt(i, j, r[columns - 1 + i - j]);
            }
        }
        return result;
    }

    /**
     * Asserts that provided matrix is exactly Toeplitz.
     *
     * @param m matrix to be checked.
     */
    private static void assertToeplitz(final Matrix m) {
        assertTrue(Utils.isToeplitz(m));
        assertTrue(Utils.isToeplitz(m, ABSOLUTE_ERROR));
        assertTrue(Utils.isToeplitz(m, 0.0));
    }

    /**
     * Asserts that a Toeplitz matrix is no longer detected as such when any of its elements is modified, except for
     * the top-right and bottom-left corners, which are the only elements in their diagonals.
     *
     * @param m Toeplitz matrix having at least 2 rows and columns. Its contents are preserved.
     */
    private static void assertPerturbationsDetected(final Matrix m) {
        final var rows = m.getRows();
        final var columns = m.getColumns();
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                final var expected = (i == 0 && j == columns - 1) || (i == rows - 1 && j == 0);
                final var value = m.getElementAt(i, j);

                m.setElementAt(i, j, value + NON_ZERO_VALUE);
                assertEquals(expected, Utils.isToeplitz(m));
                assertEquals(expected, Utils.isToeplitz(m, ABSOLUTE_ERROR));

                m.setElementAt(i, j, value);
            }
        }
    }

    /**
     * Creates random arrays to test dot products.
     *
     * @return a fixture containing two random arrays of the same length and their expected dot product.
     */
    private static DotProductFixture createDotProductFixture() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH + 1, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        var expectedResult = 0.0;
        for (var i = 0; i < length; i++) {
            expectedResult += input1[i] * input2[i];
        }

        return new DotProductFixture(length, input1, input2, expectedResult);
    }

    /**
     * Creates a random symmetric positive definite matrix and the blocks used to compute its Schur complements.
     * The matrix is well-conditioned, because expected Schur complements are computed using explicit inverses of its
     * blocks, which are not accurate otherwise.
     *
     * @return the created fixture.
     * @throws WrongSizeException if matrices cannot be created.
     */
    private static SchurFixture createSchurFixture() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var size = randomizer.nextInt(MIN_ROWS + 1, MAX_ROWS);
        final var pos = randomizer.nextInt(1, size);

        final var m = DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(
                DecomposerHelper.getLeftLowerTriangulatorFactor(size));

        // the condition number of L * L' grows exponentially with its size. Increasing the diagonal ensures that no
        // eigenvalue of the matrix, nor of its diagonal blocks, is smaller than size
        for (var i = 0; i < size; i++) {
            m.setElementAt(i, i, m.getElementAt(i, i) + size);
        }

        // as defined in https://en.wikipedia.org/wiki/Schur_complement
        final var a = m.getSubmatrix(0, 0, pos - 1, pos - 1);
        final var b = m.getSubmatrix(0, pos, pos - 1, size - 1);
        final var c = m.getSubmatrix(pos, 0, size - 1, pos - 1);
        final var d = m.getSubmatrix(pos, pos, size - 1, size - 1);

        assertMatricesEqual(b, c.transposeAndReturnNew(), ABSOLUTE_ERROR);

        return new SchurFixture(m, a, b, c, d, size, pos);
    }

    /**
     * Asserts that a matrix is the Schur complement it is expected to be.
     *
     * @param result   matrix to be checked.
     * @param expected expected Schur complement.
     * @param size     expected number of rows and columns of the result.
     */
    private static void assertSchurComplement(final Matrix result, final Matrix expected, final int size) {
        assertEquals(size, result.getRows());
        assertEquals(size, result.getColumns());
        assertMatricesEqual(expected, result, ABSOLUTE_ERROR);
    }

    /**
     * Asserts that a matrix is the square root (an upper triangular matrix) of the Schur complement it is
     * expected to be.
     *
     * @param result   matrix to be checked.
     * @param expected expected Schur complement.
     * @param size     expected number of rows and columns of the result.
     * @throws WrongSizeException if the transposed matrix cannot be multiplied.
     */
    private static void assertSquareRootOfSchurComplement(
            final Matrix result, final Matrix expected, final int size) throws WrongSizeException {
        assertEquals(size, result.getRows());
        assertEquals(size, result.getColumns());

        final var schurc = result.transposeAndReturnNew().multiplyAndReturnNew(result);
        assertMatricesEqual(expected, schurc, ABSOLUTE_ERROR);
    }

    /**
     * Asserts that a matrix is the inverse of the block it was computed from.
     *
     * @param block original block.
     * @param iA    computed inverse block.
     * @throws WrongSizeException if the identity matrix cannot be created.
     */
    private static void assertInverseBlock(final Matrix block, final Matrix iA) throws WrongSizeException {
        final var size = block.getRows();
        assertEquals(size, iA.getRows());
        assertEquals(size, iA.getColumns());
        assertIdentity(block.multiplyAndReturnNew(iA), size, ABSOLUTE_ERROR);
    }

    /**
     * Sizes of linear systems or matrices to be inverted.
     *
     * @param rows    number of rows of the system matrix.
     * @param columns number of columns of the system matrix.
     * @param colsB   number of columns of the parameters matrix.
     */
    private record SolveSizes(int rows, int columns, int colsB) {
    }

    /**
     * Random arrays used to test dot products.
     *
     * @param length         length of both arrays.
     * @param input1         first array.
     * @param input2         second array.
     * @param expectedResult expected dot product of both arrays.
     */
    private record DotProductFixture(int length, double[] input1, double[] input2, double expectedResult) {
    }

    /**
     * Symmetric positive definite matrix and the blocks it is partitioned in to compute Schur complements.
     *
     * @param m    whole matrix.
     * @param a    upper left block.
     * @param b    upper right block.
     * @param c    lower left block.
     * @param d    lower right block.
     * @param size size of the whole matrix.
     * @param pos  position delimiting the blocks.
     */
    private record SchurFixture(Matrix m, Matrix a, Matrix b, Matrix c, Matrix d, int size, int pos) {

        /**
         * Computes the Schur complement of A, which is D - C * A^-1 * B.
         *
         * @return the Schur complement of A.
         * @throws AlgebraException if A cannot be inverted.
         */
        Matrix schurComplementOfA() throws AlgebraException {
            return d.subtractAndReturnNew(c.multiplyAndReturnNew(Utils.inverse(a).multiplyAndReturnNew(b)));
        }

        /**
         * Computes the Schur complement of D, which is A - B * D^-1 * C.
         *
         * @return the Schur complement of D.
         * @throws AlgebraException if D cannot be inverted.
         */
        Matrix schurComplementOfD() throws AlgebraException {
            return a.subtractAndReturnNew(b.multiplyAndReturnNew(Utils.inverse(d).multiplyAndReturnNew(c)));
        }
    }
}
