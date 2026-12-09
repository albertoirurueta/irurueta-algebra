/*
 * Copyright (C) 2026 Alberto Irurueta Carro (alberto@irurueta.com)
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

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests {@link ToeplitzSolver}.
 */
class ToeplitzSolverTest {

    /**
     * Maximum difference allowed between expected and actual solutions.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Maximum size of random systems.
     */
    private static final int MAX_SIZE = 50;

    /**
     * Number of samples of the random signals used to compute autocorrelations.
     */
    private static final int SIGNAL_LENGTH = 1000;

    /**
     * Value used to fill solution arrays, to check that they are not modified.
     */
    private static final double FILL_VALUE = 12345.0;

    /**
     * Values of a general 3x3 Toeplitz matrix, with rows (4, 2, 3), (1, 4, 2) and (2, 1, 4).
     */
    private static final double[] GENERAL_R = {3.0, 2.0, 4.0, 1.0, 2.0};

    /**
     * Right-hand side for {@link #GENERAL_R}.
     */
    private static final double[] GENERAL_Y = {17.0, 15.0, 16.0};

    /**
     * Values of a symmetric 3x3 Toeplitz matrix, with rows (4, 2, 1), (2, 4, 2) and (1, 2, 4).
     */
    private static final double[] SYMMETRIC_R = {4.0, 2.0, 1.0};

    /**
     * Right-hand side for {@link #SYMMETRIC_R}.
     */
    private static final double[] SYMMETRIC_Y = {11.0, 16.0, 17.0};

    /**
     * Solution of both the general and the symmetric known systems.
     */
    private static final double[] KNOWN_X = {1.0, 2.0, 3.0};

    /**
     * A known general system is solved into the provided array without modifying inputs.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenKnownSystem_returnsExpectedSolution() throws AlgebraException {
        final var r = GENERAL_R.clone();
        final var y = GENERAL_Y.clone();
        final var x = new double[y.length];

        ToeplitzSolver.solve(r, y, x);

        assertArrayEquals(KNOWN_X, x, ABSOLUTE_ERROR);
        assertArrayEquals(KNOWN_X, ToeplitzSolver.solve(r, y), ABSOLUTE_ERROR);
        assertArrayEquals(GENERAL_R, r);
        assertArrayEquals(GENERAL_Y, y);
    }

    /**
     * A general system with a single equation is solved as a division.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenSingleEquation_returnsQuotient() throws AlgebraException {
        assertArrayEquals(new double[]{2.5}, ToeplitzSolver.solve(new double[]{4.0}, new double[]{10.0}));
    }

    /**
     * Random diagonally dominant systems have the same solution as the one found by {@link Utils}, no matter whether
     * the solution is stored in the right-hand side array or not, and inputs are not modified.
     *
     * @param n size of the system.
     * @throws AlgebraException if an unexpected error occurs.
     */
    @ParameterizedTest
    @MethodSource("sizes")
    void solve_whenRandomDiagonallyDominant_agreesWithUtils(final int n) throws AlgebraException {
        final var random = new Random(n);
        final var r = randomValues(random, 2 * n - 1);
        r[n - 1] = 0.0;
        r[n - 1] = 1.0 + Arrays.stream(r).map(Math::abs).sum();
        // scale the system so that the solution is not tiny for large sizes
        final var y = randomValues(random, n);
        for (var i = 0; i < n; i++) {
            y[i] *= r[n - 1];
        }
        final var expectedR = r.clone();
        final var expectedY = y.clone();

        final var x = ToeplitzSolver.solve(r, y);

        assertArrayEquals(Utils.solve(toMatrix(r), y), x, ABSOLUTE_ERROR);
        assertArrayEquals(expectedR, r);
        assertArrayEquals(expectedY, y);

        ToeplitzSolver.solve(r, y, y);
        assertArrayEquals(x, y);
    }

    /**
     * Values that are not a number propagate to the solution.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenNaN_propagatesToSolution() throws AlgebraException {
        final var r = GENERAL_R.clone();
        r[0] = Double.NaN;

        assertTrue(Double.isNaN(ToeplitzSolver.solve(r, GENERAL_Y)[0]));
    }

    /**
     * A zero on the main diagonal is a zero leading principal minor of size 1.
     */
    @Test
    void solve_whenZeroDiagonal_throwsSingularMatrixException() {
        assertGeneralSingular(new double[]{1.0, 0.0, 1.0}, new double[]{1.0, 2.0});
        assertGeneralSingular(new double[]{0.0}, new double[]{1.0});
    }

    /**
     * Singular matrices are reported.
     */
    @Test
    void solve_whenSingular_throwsSingularMatrixException() {
        assertGeneralSingular(new double[]{1.0, 1.0, 1.0}, new double[]{1.0, 2.0});
    }

    /**
     * A matrix that is not singular but has a zero leading principal minor is reported.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenNonSingularWithZeroLeadingMinor_throwsSingularMatrixException() throws AlgebraException {
        final var r = new double[]{2.0, 1.0, 1.0, 1.0, 3.0};
        final var y = new double[]{1.0, 2.0, 3.0};

        assertArrayEquals(new double[]{0.5, 2.5, -1.0}, Utils.solve(toMatrix(r), y), ABSOLUTE_ERROR);
        assertGeneralSingular(r, y);
    }

    /**
     * A zero leading principal minor that is not exactly zero because of rounding errors is reported, instead of
     * returning a wrong solution.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenZeroLeadingMinorIsRounded_throwsSingularMatrixException() throws AlgebraException {
        final var r = new double[]{1.3, 4.9, 0.7, 0.1, 2.0};
        final var y = new double[]{1.0, 2.0, 3.0};

        // the matrix is not singular
        assertEquals(45.87, Utils.det(toMatrix(r)), ABSOLUTE_ERROR);
        assertGeneralSingular(r, y);
    }

    /**
     * A small leading principal minor that is larger than rounding errors is not considered to be zero.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenSmallLeadingMinor_returnsExpectedSolution() throws AlgebraException {
        final var value = 1.0 - 1e-9;

        final var x = ToeplitzSolver.solve(new double[]{value, 1.0, value}, new double[]{1.0, value});

        assertArrayEquals(new double[]{1.0, 0.0}, x, ABSOLUTE_ERROR);
    }

    /**
     * Infinite values propagate to the solution as values that are not a number.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solve_whenInfinite_propagatesToSolution() throws AlgebraException {
        final var r = GENERAL_R.clone();
        r[1] = Double.POSITIVE_INFINITY;

        assertTrue(Double.isNaN(ToeplitzSolver.solve(r, GENERAL_Y)[0]));
    }

    /**
     * An empty right-hand side is rejected.
     */
    @Test
    void solve_whenEmptyRightHandSide_throwsWrongSizeException() {
        final var empty = new double[0];
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solve(empty, empty));
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solve(new double[1], empty, empty));
    }

    /**
     * Invalid number of values of the matrix is rejected without modifying the solution.
     *
     * @param length invalid number of values.
     */
    @ParameterizedTest
    @MethodSource("invalidGeneralLengths")
    void solve_whenInvalidMatrixLength_throwsWrongSizeException(final int length) {
        final var r = new double[length];
        final var x = filled(GENERAL_Y.length);

        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solve(r, GENERAL_Y));
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solve(r, GENERAL_Y, x));
        assertArrayEquals(filled(GENERAL_Y.length), x);
    }

    /**
     * Invalid length of the solution is rejected without modifying it.
     */
    @Test
    void solve_whenInvalidSolutionLength_throwsWrongSizeException() {
        for (final var length : new int[]{0, GENERAL_Y.length - 1, GENERAL_Y.length + 1}) {
            final var x = filled(length);
            assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solve(GENERAL_R, GENERAL_Y, x));
            assertArrayEquals(filled(length), x);
        }
    }

    /**
     * A known symmetric system is solved into the provided array without modifying inputs.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenKnownSystem_returnsExpectedSolution() throws AlgebraException {
        final var r = SYMMETRIC_R.clone();
        final var y = SYMMETRIC_Y.clone();
        final var x = new double[y.length];

        ToeplitzSolver.solveSymmetric(r, y, x);

        assertArrayEquals(KNOWN_X, x, ABSOLUTE_ERROR);
        assertArrayEquals(KNOWN_X, ToeplitzSolver.solveSymmetric(r, y), ABSOLUTE_ERROR);
        assertArrayEquals(SYMMETRIC_R, r);
        assertArrayEquals(SYMMETRIC_Y, y);
    }

    /**
     * A symmetric system with a single equation is solved as a division.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenSingleEquation_returnsQuotient() throws AlgebraException {
        assertArrayEquals(new double[]{2.5}, ToeplitzSolver.solveSymmetric(new double[]{4.0}, new double[]{10.0}));
    }

    /**
     * Systems obtained from the autocorrelation of random signals have the same solution as the ones found by
     * {@link Utils} and by the general solver, no matter whether the solution is stored in the right-hand side array or
     * not, and inputs are not modified.
     *
     * @param n size of the system.
     * @throws AlgebraException if an unexpected error occurs.
     */
    @ParameterizedTest
    @MethodSource("sizes")
    void solveSymmetric_whenRandomAutocorrelation_agreesWithUtilsAndGeneral(final int n) throws AlgebraException {
        final var random = new Random(n);
        final var r = biasedAutocorrelation(randomValues(random, SIGNAL_LENGTH), n);
        final var y = randomValues(random, n);
        final var expectedR = r.clone();
        final var expectedY = y.clone();
        final var expanded = expandSymmetric(r);

        final var x = ToeplitzSolver.solveSymmetric(r, y);

        assertArrayEquals(Utils.solve(toMatrix(expanded), y), x, ABSOLUTE_ERROR);
        assertArrayEquals(ToeplitzSolver.solve(expanded, y), x, ABSOLUTE_ERROR);
        assertArrayEquals(expectedR, r);
        assertArrayEquals(expectedY, y);

        ToeplitzSolver.solveSymmetric(r, y, y);
        assertArrayEquals(x, y);
    }

    /**
     * Values that are not a number propagate to the solution.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenNaN_propagatesToSolution() throws AlgebraException {
        final var r = SYMMETRIC_R.clone();
        r[r.length - 1] = Double.NaN;

        assertTrue(Double.isNaN(ToeplitzSolver.solveSymmetric(r, SYMMETRIC_Y)[0]));
    }

    /**
     * A zero on the main diagonal is a zero leading principal minor of size 1.
     */
    @Test
    void solveSymmetric_whenZeroDiagonal_throwsSingularMatrixException() {
        assertSymmetricSingular(new double[]{0.0, 1.0}, new double[]{1.0, 2.0});
        assertSymmetricSingular(new double[]{0.0}, new double[]{1.0});
    }

    /**
     * Singular matrices are reported.
     */
    @Test
    void solveSymmetric_whenSingular_throwsSingularMatrixException() {
        assertSymmetricSingular(new double[]{1.0, 1.0}, new double[]{1.0, 2.0});
    }

    /**
     * A matrix that is not singular but has a zero leading principal minor is reported.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenNonSingularWithZeroLeadingMinor_throwsSingularMatrixException() throws AlgebraException {
        final var r = new double[]{1.0, 1.0, 0.0};
        final var y = new double[]{1.0, 2.0, 3.0};

        assertEquals(-1.0, Utils.det(toMatrix(expandSymmetric(r))), ABSOLUTE_ERROR);
        assertSymmetricSingular(r, y);
    }

    /**
     * A zero leading principal minor that is not exactly zero because of rounding errors is reported, instead of
     * returning a wrong solution.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenZeroLeadingMinorIsRounded_throwsSingularMatrixException() throws AlgebraException {
        final var r = new double[]{0.9, 0.6, -0.1, 0.9};
        final var y = new double[]{1.0, 2.0, 3.0, 4.0};

        // the matrix is not singular
        assertEquals(-1.2005, Utils.det(toMatrix(expandSymmetric(r))), ABSOLUTE_ERROR);
        assertSymmetricSingular(r, y);
    }

    /**
     * A small leading principal minor that is larger than rounding errors is not considered to be zero.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenSmallLeadingMinor_returnsExpectedSolution() throws AlgebraException {
        final var value = 1.0 - 1e-9;

        final var x = ToeplitzSolver.solveSymmetric(new double[]{1.0, value}, new double[]{1.0, value});

        assertArrayEquals(new double[]{1.0, 0.0}, x, ABSOLUTE_ERROR);
    }

    /**
     * Infinite values propagate to the solution as values that are not a number.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveSymmetric_whenInfinite_propagatesToSolution() throws AlgebraException {
        final var r = SYMMETRIC_R.clone();
        r[1] = Double.POSITIVE_INFINITY;

        assertTrue(Double.isNaN(ToeplitzSolver.solveSymmetric(r, SYMMETRIC_Y)[0]));
    }

    /**
     * An empty right-hand side is rejected.
     */
    @Test
    void solveSymmetric_whenEmptyRightHandSide_throwsWrongSizeException() {
        final var empty = new double[0];
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solveSymmetric(empty, empty));
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solveSymmetric(new double[1], empty, empty));
    }

    /**
     * Invalid number of values of the matrix is rejected without modifying the solution.
     *
     * @param length invalid number of values.
     */
    @ParameterizedTest
    @MethodSource("invalidSymmetricLengths")
    void solveSymmetric_whenInvalidMatrixLength_throwsWrongSizeException(final int length) {
        final var r = new double[length];
        final var x = filled(SYMMETRIC_Y.length);

        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solveSymmetric(r, SYMMETRIC_Y));
        assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solveSymmetric(r, SYMMETRIC_Y, x));
        assertArrayEquals(filled(SYMMETRIC_Y.length), x);
    }

    /**
     * Invalid length of the solution is rejected without modifying it.
     */
    @Test
    void solveSymmetric_whenInvalidSolutionLength_throwsWrongSizeException() {
        for (final var length : new int[]{0, SYMMETRIC_Y.length - 1, SYMMETRIC_Y.length + 1}) {
            final var x = filled(length);
            assertThrows(WrongSizeException.class, () -> ToeplitzSolver.solveSymmetric(SYMMETRIC_R, SYMMETRIC_Y, x));
            assertArrayEquals(filled(length), x);
        }
    }

    /**
     * Provides sizes of random systems.
     *
     * @return sizes from 1 to {@link #MAX_SIZE}.
     */
    private static IntStream sizes() {
        return IntStream.rangeClosed(1, MAX_SIZE);
    }

    /**
     * Provides lengths of general Toeplitz matrix values that are not valid for {@link #GENERAL_Y}.
     *
     * @return invalid lengths.
     */
    private static IntStream invalidGeneralLengths() {
        return IntStream.of(0, GENERAL_Y.length, GENERAL_R.length - 1, GENERAL_R.length + 1);
    }

    /**
     * Provides lengths of symmetric Toeplitz matrix values that are not valid for {@link #SYMMETRIC_Y}.
     *
     * @return invalid lengths.
     */
    private static IntStream invalidSymmetricLengths() {
        return IntStream.of(0, SYMMETRIC_R.length - 1, SYMMETRIC_R.length + 1, GENERAL_R.length);
    }

    /**
     * Asserts that a general system cannot be solved because of a zero leading principal minor.
     *
     * @param r values of the general Toeplitz matrix.
     * @param y right-hand side.
     */
    private static void assertGeneralSingular(final double[] r, final double[] y) {
        assertThrows(SingularMatrixException.class, () -> ToeplitzSolver.solve(r, y));
    }

    /**
     * Asserts that a symmetric system cannot be solved because of a zero leading principal minor.
     *
     * @param r values of the symmetric Toeplitz matrix.
     * @param y right-hand side.
     */
    private static void assertSymmetricSingular(final double[] r, final double[] y) {
        assertThrows(SingularMatrixException.class, () -> ToeplitzSolver.solveSymmetric(r, y));
    }

    /**
     * Creates an array filled with {@link #FILL_VALUE}.
     *
     * @param length length of the array.
     * @return a new array.
     */
    private static double[] filled(final int length) {
        final var result = new double[length];
        Arrays.fill(result, FILL_VALUE);
        return result;
    }

    /**
     * Creates an array of uniform random values between -1 and 1.
     *
     * @param random source of randomness.
     * @param length length of the array.
     * @return a new array.
     */
    private static double[] randomValues(final Random random, final int length) {
        return random.doubles(length, -1.0, 1.0).toArray();
    }

    /**
     * Computes the biased autocorrelation of a signal, whose Toeplitz matrix is always positive definite (for signals
     * other than zero).
     *
     * @param signal signal samples.
     * @param n      number of lags to compute.
     * @return autocorrelation for lags from 0 to n - 1.
     */
    private static double[] biasedAutocorrelation(final double[] signal, final int n) {
        final var result = new double[n];
        for (var lag = 0; lag < n; lag++) {
            for (var t = lag; t < signal.length; t++) {
                result[lag] += signal[t] * signal[t - lag];
            }
            result[lag] /= signal.length;
        }
        return result;
    }

    /**
     * Converts values of a symmetric Toeplitz matrix into the ones of a general Toeplitz matrix.
     *
     * @param r values of the symmetric Toeplitz matrix.
     * @return values of the equivalent general Toeplitz matrix.
     */
    private static double[] expandSymmetric(final double[] r) {
        final var n = r.length;
        final var result = new double[2 * n - 1];
        for (var i = 0; i < result.length; i++) {
            result[i] = r[Math.abs(i - n + 1)];
        }
        return result;
    }

    /**
     * Expands values of a general Toeplitz matrix into a matrix.
     *
     * @param r values of the general Toeplitz matrix.
     * @return a new matrix.
     * @throws WrongSizeException never happens, since size is always valid.
     */
    private static Matrix toMatrix(final double[] r) throws WrongSizeException {
        final var n = (r.length + 1) / 2;
        final var result = new Matrix(n, n);
        for (var i = 0; i < n; i++) {
            for (var j = 0; j < n; j++) {
                result.setElementAt(i, j, r[n - 1 + i - j]);
            }
        }
        return result;
    }
}
