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

class InPlaceLUTest {

    private static final double REL = 1e-6;

    private static void assertClose(final double expected, final double actual) {
        assertEquals(expected, actual, REL * Math.max(1.0, Math.abs(expected)));
    }

    private static double[] copyBuffer(final Matrix m) {
        return Arrays.copyOf(m.getBuffer(), m.getBuffer().length);
    }

    @Test
    void testAgreementWithUtils() throws AlgebraException {
        for (var n = 1; n <= 10; n++) {
            final var m = Matrix.createWithUniformRandomValues(n, n, -1.0, 1.0);
            final var expectedDet = Utils.det(m);

            assertClose(expectedDet, InPlaceLU.detInPlace(copyBuffer(m), n));
            assertClose(expectedDet, InPlaceLU.detInPlace(copyBuffer(m), n, new int[n]));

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
            assertArrayEquals(x1, bb, 1e-6);

            final var a2 = copyBuffer(m);
            final var sign = InPlaceLU.decompose(a2, n, pivot);
            assertTrue(sign == 1 || sign == -1);
            final var y1 = b1.clone();
            final var y2 = b2.clone();
            InPlaceLU.luSolveInPlace(a2, n, pivot, y1);
            InPlaceLU.luSolveInPlace(a2, n, pivot, y2);
            assertArrayEquals(x1, y1, 1e-6);
            assertArrayEquals(x2, y2, 1e-6);
        }
    }

    @Test
    void testEdgeCases() throws AlgebraException {
        assertEquals(5.0, InPlaceLU.detInPlace(new double[]{5.0}, 1), 0.0);
        assertEquals(-1, InPlaceLU.signOfDeterminant(new double[]{-5.0}, 1, 0.0));
        final var x = new double[]{10.0};
        InPlaceLU.solveInPlace(new double[]{5.0}, 1, new int[1], x);
        assertEquals(2.0, x[0], 0.0);

        // zero row
        final var singular = new double[]{1, 0, 3, 2, 0, 4, 3, 0, 5};
        assertEquals(0.0, InPlaceLU.detInPlace(singular.clone(), 3), 0.0);
        assertEquals(0.0, InPlaceLU.detInPlace(singular.clone(), 3, new int[3]), 0.0);
        assertEquals(0, InPlaceLU.signOfDeterminant(singular.clone(), 3, 0.0));
        assertThrows(SingularMatrixException.class,
                () -> InPlaceLU.solveInPlace(singular.clone(), 3, new int[3], new double[3]));

        // duplicated rows
        final var dup = new double[]{1, 1, 2, 2, 2, 4, 3, 3, 7};
        assertEquals(0.0, InPlaceLU.detInPlace(dup.clone(), 3), 0.0);

        // identity and diagonal
        final var id = new double[]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        assertEquals(1.0, InPlaceLU.detInPlace(id.clone(), 3), 0.0);
        final var diag = new double[]{2, 0, 0, 0, 3, 0, 0, 0, 4};
        assertEquals(24.0, InPlaceLU.detInPlace(diag.clone(), 3), 1e-12);

        // row swaps flip sign: [[0,1],[1,0]] column-major
        final var swap = new double[]{0, 1, 1, 0};
        assertEquals(-1.0, InPlaceLU.detInPlace(swap.clone(), 2), 0.0);
        assertEquals(-1, InPlaceLU.signOfDeterminant(swap.clone(), 2, 0.0));
        final var m = new double[]{1, 2, 3, 4};
        final var swapped = new double[]{2, 1, 4, 3};
        assertEquals(-InPlaceLU.detInPlace(m.clone(), 2), InPlaceLU.detInPlace(swapped, 2), 1e-12);

        // near singular
        final var near = new double[]{1, 0, 0, 1e-10};
        assertEquals(1, InPlaceLU.signOfDeterminant(near.clone(), 2, 0.0));
        assertEquals(0, InPlaceLU.signOfDeterminant(near.clone(), 2, 1e-6));

        // large / small diagonal, no overflow
        final var big = new double[]{1e200, 0, 0, 0, -1e200, 0, 0, 0, 1e200};
        assertEquals(-1, InPlaceLU.signOfDeterminant(big, 3, 0.0));
        final var tiny = new double[]{1e-200, 0, 0, 1e-200};
        assertEquals(1, InPlaceLU.signOfDeterminant(tiny, 2, 0.0));
    }

    @Test
    void testBufferReuse() throws AlgebraException {
        final var cap = 10;
        final var a = new double[cap * cap];
        final var pivot = new int[cap];
        final var b = new double[cap];
        for (final var n : new int[]{3, 7, 1, 10}) {
            final var m = Matrix.createWithUniformRandomValues(n, n, -1.0, 1.0);
            final var rhs = new double[n];
            for (var i = 0; i < n; i++) {
                rhs[i] = i + 1;
            }
            final var expected = Utils.solve(m, rhs);
            final var expectedDet = Utils.det(m);

            Arrays.fill(a, 12345.0);
            Arrays.fill(pivot, 777);
            Arrays.fill(b, 999.0);
            System.arraycopy(m.getBuffer(), 0, a, 0, n * n);
            System.arraycopy(rhs, 0, b, 0, n);
            InPlaceLU.solveInPlace(a, n, pivot, b);
            for (var i = 0; i < n; i++) {
                assertEquals(expected[i], b[i], 1e-6);
            }
            for (var i = n * n; i < a.length; i++) {
                assertEquals(12345.0, a[i], 0.0);
            }
            for (var i = n; i < cap; i++) {
                assertEquals(777, pivot[i]);
                assertEquals(999.0, b[i], 0.0);
            }

            Arrays.fill(a, 12345.0);
            System.arraycopy(m.getBuffer(), 0, a, 0, n * n);
            assertClose(expectedDet, InPlaceLU.detInPlace(a, n, pivot));
        }
    }

    @Test
    void testNoAllocation() throws AlgebraException {
        final var bean = ManagementFactory.getThreadMXBean();
        Assumptions.assumeTrue(bean instanceof com.sun.management.ThreadMXBean);
        final var tb = (com.sun.management.ThreadMXBean) bean;
        Assumptions.assumeTrue(tb.isThreadAllocatedMemorySupported() && tb.isThreadAllocatedMemoryEnabled());

        final var n = 4;
        final var src = Matrix.createWithUniformRandomValues(n, n, -1.0, 1.0).getBuffer().clone();
        final var a = new double[n * n];
        final var pivot = new int[n];
        final var b = new double[n];
        final var id = Thread.currentThread().threadId();

        var sink = 0.0;
        for (var warm = 0; warm < 2; warm++) {
            final var iterations = warm == 0 ? 20000 : 10000;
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
                assertTrue(allocated < 4096, "allocated bytes: " + allocated);
            }
        }
        assertTrue(!Double.isNaN(sink));
    }

    @Test
    void testInvalidArguments() {
        final var a = new double[4];
        final var p = new int[2];
        final var b = new double[2];
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(a, 0, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(new double[3], 2, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.decompose(a, 2, new int[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, 0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(new double[3], 2));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, 2, new int[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.detInPlace(a, 100000, p));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 2, -1.0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 2, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.signOfDeterminant(a, 0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(a, 2, p, new double[1]));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.luSolveInPlace(a, 2, new int[1], b));
        assertThrows(IllegalArgumentException.class, () -> InPlaceLU.solveInPlace(a, 2, p, new double[1]));
    }

    @Test
    void testSignOfDeterminantWithNaNReturnsZero() {
        final var a = new double[]{1.0, 0.0, 0.0, Double.NaN};
        assertEquals(0, InPlaceLU.signOfDeterminant(a, 2, 0.0));

        final var b = new double[]{Double.NaN, 1.0, 2.0, 3.0};
        assertEquals(0, InPlaceLU.signOfDeterminant(b, 2, 0.0));

        final var c = new double[]{Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, 1.0, 2.0};
        assertEquals(0, InPlaceLU.signOfDeterminant(c, 2, 0.0));
    }

    @Test
    void testLuSolveInPlaceRejectsInvalidPivotAndRestoresIt() throws AlgebraException {
        final var lu = new double[]{2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0};
        final var b = new double[]{1.0, 2.0, 3.0};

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

        // valid permutation still works and pivot is left unchanged
        final var valid = new int[]{2, 0, 1};
        final var x = new double[]{1.0, 2.0, 3.0};
        InPlaceLU.luSolveInPlace(lu, 3, valid, x);
        assertArrayEquals(new int[]{2, 0, 1}, valid);
        assertArrayEquals(new double[]{1.5, 1.0 / 3.0, 0.5}, x, 1e-12);
    }
}
