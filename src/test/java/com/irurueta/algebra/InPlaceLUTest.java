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

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for {@link InPlaceLU}.
 */
class InPlaceLUTest {

    /**
     * Relative error allowed when comparing determinants.
     */
    private static final double REL = 1e-6;

    /**
     * Absolute error allowed when comparing solutions.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Tight absolute error allowed for exactly representable results.
     */
    private static final double TIGHT_ERROR = 1e-12;

    /**
     * Minimum value of random matrices.
     */
    private static final double MIN_VALUE = -1.0;

    /**
     * Maximum value of random matrices.
     */
    private static final double MAX_VALUE = 1.0;

    /**
     * Largest size of the random matrices.
     */
    private static final int MAX_SIZE = 10;

    /**
     * Capacity of the buffers reused by several systems of different sizes.
     */
    private static final int CAPACITY = 10;

    /**
     * Sizes of the systems solved with reused buffers.
     */
    private static final int[] REUSED_SIZES = {3, 7, 1, 10};

    /**
     * Value used to fill the matrix buffer, to check that unused positions are not modified.
     */
    private static final double MATRIX_FILL = 12345.0;

    /**
     * Value used to fill the pivot buffer, to check that unused positions are not modified.
     */
    private static final int PIVOT_FILL = 777;

    /**
     * Value used to fill the right-hand side buffer, to check that unused positions are not modified.
     */
    private static final double RHS_FILL = 999.0;

    /**
     * Number of iterations of the first (warm-up) allocation loop.
     */
    private static final int WARM_UP_ITERATIONS = 20000;

    /**
     * Number of iterations of the measured allocation loop.
     */
    private static final int MEASURED_ITERATIONS = 10000;

    /**
     * Maximum number of bytes that can be allocated by the measured loop.
     */
    private static final int MAX_ALLOCATED_BYTES = 4096;

    /**
     * Size of the system used to measure allocations.
     */
    private static final int ALLOCATION_SIZE = 4;

    /**
     * Size of the systems used for the edge cases.
     */
    private static final int SIZE_3 = 3;

    /**
     * Size of the systems used for the 2x2 edge cases.
     */
    private static final int SIZE_2 = 2;

    /**
     * Tolerance below which a nearly singular matrix is considered singular.
     */
    private static final double SINGULAR_TOLERANCE = 1e-6;

    /**
     * Value of the small diagonal element of a nearly singular matrix.
     */
    private static final double NEAR_SINGULAR_VALUE = 1e-10;

    /**
     * Magnitude of large diagonal elements, which would overflow if multiplied naively.
     */
    private static final double LARGE_VALUE = 1e200;

    /**
     * Magnitude of small diagonal elements, which would underflow if multiplied naively.
     */
    private static final double SMALL_VALUE = 1e-200;

    /**
     * Matrix size that is larger than any supported size.
     */
    private static final int HUGE_SIZE = 100000;

    /**
     * Singular matrix (column-major) with a zero row.
     */
    private static final double[] ZERO_ROW = {1, 0, 3, 2, 0, 4, 3, 0, 5};

    /**
     * Singular matrix (column-major) with duplicated rows.
     */
    private static final double[] DUPLICATED_ROWS = {1, 1, 2, 2, 2, 4, 3, 3, 7};

    /**
     * Identity matrix of size 3.
     */
    private static final double[] IDENTITY = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    /**
     * Diagonal matrix of size 3 with determinant 24.
     */
    private static final double[] DIAGONAL = {2, 0, 0, 0, 3, 0, 0, 0, 4};

    /**
     * Determinant of {@link #DIAGONAL}.
     */
    private static final double DIAGONAL_DET = 24.0;

    /**
     * Permutation matrix of size 2, whose determinant is -1.
     */
    private static final double[] SWAP = {0, 1, 1, 0};

    /**
     * Matrix of size 2.
     */
    private static final double[] MATRIX_2X2 = {1, 2, 3, 4};

    /**
     * {@link #MATRIX_2X2} with its rows swapped.
     */
    private static final double[] MATRIX_2X2_SWAPPED = {2, 1, 4, 3};

    /**
     * Diagonal matrix of size 3 with two positive and one negative large elements.
     */
    private static final double[] LARGE_DIAGONAL = {LARGE_VALUE, 0, 0, 0, -LARGE_VALUE, 0, 0, 0, LARGE_VALUE};

    /**
     * Diagonal matrix of size 2 with small elements.
     */
    private static final double[] SMALL_DIAGONAL = {SMALL_VALUE, 0, 0, SMALL_VALUE};

    /**
     * Diagonal matrix (column-major) used to check pivot validation.
     */
    private static final double[] PIVOT_LU = {2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0};

    /**
     * Right-hand side used to check pivot validation.
     */
    private static final double[] PIVOT_B = {1.0, 2.0, 3.0};

    /**
     * Determinants computed in place agree with the ones computed by {@link Utils}.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void detInPlace_whenRandomMatrices_agreesWithUtils() throws AlgebraException {
        for (var n = 1; n <= MAX_SIZE; n++) {
            final var m = Matrix.createWithUniformRandomValues(n, n, MIN_VALUE, MAX_VALUE);
            final var expectedDet = Utils.det(m);

            assertClose(expectedDet, InPlaceLU.detInPlace(copyBuffer(m), n));
            assertClose(expectedDet, InPlaceLU.detInPlace(copyBuffer(m), n, new int[n]));
        }
    }

    /**
     * Systems solved in place have the same solution as the ones solved by {@link Utils}, both when solving
     * directly and when reusing a previous decomposition.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveInPlace_whenRandomMatrices_agreesWithUtils() throws AlgebraException {
        for (var n = 1; n <= MAX_SIZE; n++) {
            final var m = Matrix.createWithUniformRandomValues(n, n, MIN_VALUE, MAX_VALUE);

            final var b1 = new double[n];
            final var b2 = new double[n];
            final var rnd = new Random(n);
            for (var i = 0; i < n; i++) {
                b1[i] = rnd.nextDouble();
                b2[i] = rnd.nextDouble();
            }
            final var x1 = Utils.solve(m, b1);
            final var x2 = Utils.solve(m, b2);

            final var a = copyBuffer(m);
            final var pivot = new int[n];
            final var bb = b1.clone();
            InPlaceLU.solveInPlace(a, n, pivot, bb);
            assertArrayEquals(x1, bb, ABSOLUTE_ERROR);

            final var a2 = copyBuffer(m);
            final var sign = InPlaceLU.decompose(a2, n, pivot);
            assertTrue(sign == 1 || sign == -1);
            final var y1 = b1.clone();
            final var y2 = b2.clone();
            InPlaceLU.luSolveInPlace(a2, n, pivot, y1);
            InPlaceLU.luSolveInPlace(a2, n, pivot, y2);
            assertArrayEquals(x1, y1, ABSOLUTE_ERROR);
            assertArrayEquals(x2, y2, ABSOLUTE_ERROR);
        }
    }

    /**
     * A system of size 1 is solved as a division and its determinant is its only element.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveInPlace_whenSingleEquation_returnsQuotient() throws AlgebraException {
        assertEquals(5.0, InPlaceLU.detInPlace(new double[]{5.0}, 1), 0.0);
        assertEquals(-1, InPlaceLU.signOfDeterminant(new double[]{-5.0}, 1, 0.0));
        final var x = new double[]{10.0};
        InPlaceLU.solveInPlace(new double[]{5.0}, 1, new int[1], x);
        assertEquals(2.0, x[0], 0.0);
    }

    /**
     * A matrix with a zero row has a zero determinant and cannot be used to solve a system.
     */
    @Test
    void solveInPlace_whenZeroRow_throwsSingularMatrixException() {
        assertEquals(0.0, InPlaceLU.detInPlace(ZERO_ROW.clone(), SIZE_3), 0.0);
        assertEquals(0.0, InPlaceLU.detInPlace(ZERO_ROW.clone(), SIZE_3, new int[SIZE_3]), 0.0);
        assertEquals(0, InPlaceLU.signOfDeterminant(ZERO_ROW.clone(), SIZE_3, 0.0));
        assertThrows(SingularMatrixException.class,
                () -> InPlaceLU.solveInPlace(ZERO_ROW.clone(), SIZE_3, new int[SIZE_3], new double[SIZE_3]));
    }

    /**
     * A matrix with duplicated rows has a zero determinant.
     */
    @Test
    void detInPlace_whenDuplicatedRows_returnsZero() {
        assertEquals(0.0, InPlaceLU.detInPlace(DUPLICATED_ROWS.clone(), SIZE_3), 0.0);
    }

    /**
     * The determinants of identity and diagonal matrices are the product of their diagonals.
     */
    @Test
    void detInPlace_whenIdentityAndDiagonal_returnsProductOfDiagonal() {
        assertEquals(1.0, InPlaceLU.detInPlace(IDENTITY.clone(), SIZE_3), 0.0);
        assertEquals(DIAGONAL_DET, InPlaceLU.detInPlace(DIAGONAL.clone(), SIZE_3), TIGHT_ERROR);
    }

    /**
     * Row swaps flip the sign of the determinant.
     */
    @Test
    void detInPlace_whenRowsSwapped_flipsSign() {
        assertEquals(-1.0, InPlaceLU.detInPlace(SWAP.clone(), SIZE_2), 0.0);
        assertEquals(-1, InPlaceLU.signOfDeterminant(SWAP.clone(), SIZE_2, 0.0));
        assertEquals(-InPlaceLU.detInPlace(MATRIX_2X2.clone(), SIZE_2),
                InPlaceLU.detInPlace(MATRIX_2X2_SWAPPED.clone(), SIZE_2), TIGHT_ERROR);
    }

    /**
     * A nearly singular matrix has a non-zero sign unless a tolerance larger than its smallest pivot is used.
     */
    @Test
    void signOfDeterminant_whenNearSingular_dependsOnTolerance() {
        final var near = new double[]{1, 0, 0, NEAR_SINGULAR_VALUE};
        assertEquals(1, InPlaceLU.signOfDeterminant(near.clone(), SIZE_2, 0.0));
        assertEquals(0, InPlaceLU.signOfDeterminant(near.clone(), SIZE_2, SINGULAR_TOLERANCE));
    }

    /**
     * Large and small diagonals do not overflow or underflow when computing the sign of the determinant.
     */
    @Test
    void signOfDeterminant_whenLargeAndSmallDiagonal_returnsExpectedSign() {
        assertEquals(-1, InPlaceLU.signOfDeterminant(LARGE_DIAGONAL.clone(), SIZE_3, 0.0));
        assertEquals(1, InPlaceLU.signOfDeterminant(SMALL_DIAGONAL.clone(), SIZE_2, 0.0));
    }

    /**
     * Buffers larger than needed can be reused for systems of different sizes, without modifying unused positions.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void solveInPlace_whenBuffersAreReused_doesNotModifyUnusedPositions() throws AlgebraException {
        final var a = new double[CAPACITY * CAPACITY];
        final var pivot = new int[CAPACITY];
        final var b = new double[CAPACITY];
        for (final var n : REUSED_SIZES) {
            final var m = Matrix.createWithUniformRandomValues(n, n, MIN_VALUE, MAX_VALUE);
            final var rhs = new double[n];
            for (var i = 0; i < n; i++) {
                rhs[i] = i + 1;
            }
            final var expected = Utils.solve(m, rhs);
            final var expectedDet = Utils.det(m);

            Arrays.fill(a, MATRIX_FILL);
            Arrays.fill(pivot, PIVOT_FILL);
            Arrays.fill(b, RHS_FILL);
            System.arraycopy(m.getBuffer(), 0, a, 0, n * n);
            System.arraycopy(rhs, 0, b, 0, n);
            InPlaceLU.solveInPlace(a, n, pivot, b);
            for (var i = 0; i < n; i++) {
                assertEquals(expected[i], b[i], ABSOLUTE_ERROR);
            }
            for (var i = n * n; i < a.length; i++) {
                assertEquals(MATRIX_FILL, a[i], 0.0);
            }
            for (var i = n; i < CAPACITY; i++) {
                assertEquals(PIVOT_FILL, pivot[i]);
                assertEquals(RHS_FILL, b[i], 0.0);
            }

            Arrays.fill(a, MATRIX_FILL);
            System.arraycopy(m.getBuffer(), 0, a, 0, n * n);
            assertClose(expectedDet, InPlaceLU.detInPlace(a, n, pivot));
        }
    }

    /**
     * In place operations allocate (almost) no memory once warmed up.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void detInPlace_whenRepeated_doesNotAllocateMemory() throws AlgebraException {
        final var bean = ManagementFactory.getThreadMXBean();
        Assumptions.assumeTrue(bean instanceof com.sun.management.ThreadMXBean);
        final var tb = (com.sun.management.ThreadMXBean) bean;
        Assumptions.assumeTrue(tb.isThreadAllocatedMemorySupported() && tb.isThreadAllocatedMemoryEnabled());

        final var n = ALLOCATION_SIZE;
        final var src = Matrix.createWithUniformRandomValues(n, n, MIN_VALUE, MAX_VALUE).getBuffer().clone();
        final var a = new double[n * n];
        final var pivot = new int[n];
        final var b = new double[n];
        final var id = Thread.currentThread().threadId();

        var sink = 0.0;
        for (var warm = 0; warm < 2; warm++) {
            final var iterations = warm == 0 ? WARM_UP_ITERATIONS : MEASURED_ITERATIONS;
            final var before = tb.getThreadAllocatedBytes(id);
            for (var it = 0; it < iterations; it++) {
                System.arraycopy(src, 0, a, 0, a.length);
                sink += InPlaceLU.detInPlace(a, n);
                System.arraycopy(src, 0, a, 0, a.length);
                sink += InPlaceLU.detInPlace(a, n, pivot);
                System.arraycopy(src, 0, a, 0, a.length);
                sink += InPlaceLU.signOfDeterminant(a, n, 0.0);
                System.arraycopy(src, 0, a, 0, a.length);
                sink += InPlaceLU.decompose(a, n, pivot);
                System.arraycopy(src, 0, a, 0, a.length);
                Arrays.fill(b, 1.0);
                InPlaceLU.solveInPlace(a, n, pivot, b);
                sink += b[0];
            }
            final var allocated = tb.getThreadAllocatedBytes(id) - before;
            if (warm == 1) {
                assertTrue(allocated < MAX_ALLOCATED_BYTES, "allocated bytes: " + allocated);
            }
        }
        assertTrue(!Double.isNaN(sink));
    }

    /**
     * Invalid sizes, buffers and tolerances are rejected.
     */
    @Test
    void decompose_whenInvalidArguments_throwsIllegalArgumentException() {
        final var a = new double[4];
        final var p = new int[2];
        final var b = new double[2];
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(a, 0, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(new double[3], 2, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(a, 2, new int[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, 0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(new double[3], 2));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, 2, new int[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, HUGE_SIZE, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 2, -1.0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 2, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(a, 2, p, new double[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(a, 2, new int[1], b));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.solveInPlace(a, 2, p, new double[1]));
    }

    /**
     * Matrices containing NaN or infinite values have an undefined sign, which is reported as zero.
     */
    @Test
    void signOfDeterminant_whenNaN_returnsZero() {
        final var a = new double[]{1.0, 0.0, 0.0, Double.NaN};
        assertEquals(0, InPlaceLU.signOfDeterminant(a, 2, 0.0));

        final var b = new double[]{Double.NaN, 1.0, 2.0, 3.0};
        assertEquals(0, InPlaceLU.signOfDeterminant(b, 2, 0.0));

        final var c = new double[]{Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, 1.0, 2.0};
        assertEquals(0, InPlaceLU.signOfDeterminant(c, 2, 0.0));
    }

    /**
     * Pivots with repeated or out of range entries are rejected and left unchanged.
     */
    @Test
    void luSolveInPlace_whenInvalidPivot_throwsIllegalArgumentExceptionAndKeepsPivot() {
        final var lu = PIVOT_LU;
        final var b = PIVOT_B.clone();

        // repeated entry
        final var repeated = new int[]{1, 1, 0};
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(lu, 3, repeated, b));
        assertArrayEquals(new int[]{1, 1, 0}, repeated);

        // out of range entries
        final var tooLarge = new int[]{0, 3, 1};
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(lu, 3, tooLarge, b));
        assertArrayEquals(new int[]{0, 3, 1}, tooLarge);

        final var negative = new int[]{2, -1, 0};
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(lu, 3, negative, b));
        assertArrayEquals(new int[]{2, -1, 0}, negative);
    }

    /**
     * A valid permutation is used to solve the system and is left unchanged.
     *
     * @throws AlgebraException if an unexpected error occurs.
     */
    @Test
    void luSolveInPlace_whenValidPivot_solvesAndKeepsPivot() throws AlgebraException {
        final var valid = new int[]{2, 0, 1};
        final var x = PIVOT_B.clone();
        InPlaceLU.luSolveInPlace(PIVOT_LU, 3, valid, x);
        assertArrayEquals(new int[]{2, 0, 1}, valid);
        assertArrayEquals(new double[]{1.5, 1.0 / 3.0, 0.5}, x, TIGHT_ERROR);
    }

    /**
     * Asserts that two values are equal up to a relative error.
     *
     * @param expected expected value.
     * @param actual   actual value.
     */
    private static void assertClose(final double expected, final double actual) {
        assertEquals(expected, actual, REL * Math.max(1.0, Math.abs(expected)));
    }

    /**
     * Copies the buffer of a matrix.
     *
     * @param m matrix to be copied.
     * @return copy of the buffer.
     */
    private static double[] copyBuffer(final Matrix m) {
        return Arrays.copyOf(m.getBuffer(), m.getBuffer().length);
    }
}
