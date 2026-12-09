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
import org.junit.jupiter.params.provider.ValueSource;

import java.math.BigDecimal;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Tests for {@link RobustPredicates}.
 */
class RobustPredicatesTest {

    /**
     * Seed of the random generators, so that every run checks the same inputs.
     */
    private static final long SEED = 123456789L;

    /**
     * Number of random cases checked per size.
     */
    private static final int TIMES = 200;

    /**
     * Number of random cases checked for the largest sizes, which are slower to verify.
     */
    private static final int LARGE_TIMES = 10;

    /**
     * Bound of the random integers used to build exactly singular matrices.
     */
    private static final int INT_BOUND = 100;

    /**
     * Number of fractional bits of the dyadic random values, so that sums of two of them are exact.
     */
    private static final int DYADIC_BITS = 20;

    /**
     * Power-of-two scale (about {@code 1e200}) giving huge entries, outside the range accepted by the filter.
     * Being a power of two, scaling by it is exact and preserves singularity.
     */
    private static final double HUGE = 0x1.0p665;

    /**
     * Power-of-two scale (about {@code 1e-200}) giving tiny entries, outside the range accepted by the filter.
     */
    private static final double TINY = 0x1.0p-665;

    /**
     * Diagonal value used to build diagonally dominant matrices.
     */
    private static final double DOMINANT_DIAGONAL = 100.0;

    /**
     * Size of the classic singular matrix.
     */
    private static final int CLASSIC_SIZE = 3;

    /**
     * Classic exactly singular matrix {@code [[1, 2, 3], [4, 5, 6], [7, 8, 9]]}, row-major, whose LU determinant
     * is not zero.
     */
    private static final double[] CLASSIC_SINGULAR = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};

    /**
     * Three exactly collinear 2D points (row-major) for which plain double evaluation of the orientation
     * determinant is not zero.
     */
    private static final double[] COLLINEAR_POINTS = {
            748.4189453125, 102.8837890625,
            748.4253528118134, 102.89015530049801,
            748.4381678104401, 102.90288777649403
    };

    /**
     * X coordinate of the center of a circle through four exactly cocircular points.
     */
    private static final double COCIRCULAR_X = 11971.7724609375;

    /**
     * Y coordinate of the center of a circle through four exactly cocircular points.
     */
    private static final double COCIRCULAR_Y = 10461.80078125;

    /**
     * Power-of-two scale of the cocircular points, which lie at distance {@code 5 * COCIRCULAR_SCALE} from the
     * center.
     */
    private static final double COCIRCULAR_SCALE = 0.03125;

    /**
     * Quarter coordinate used for points strictly inside known circles.
     */
    private static final double QUARTER = 0.25;

    /**
     * Three dimensions.
     */
    private static final int THREE_D = 3;

    /**
     * Size larger than the maximum supported one.
     */
    private static final int TOO_LARGE_SIZE = RobustPredicates.MAX_SIZE + 1;

    /**
     * Size smaller than the minimum supported one.
     */
    private static final int TOO_SMALL_SIZE = RobustPredicates.MIN_SIZE - 1;

    /**
     * Checks that exactly singular matrices built from integer row combinations give an exact zero.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {3, 4, 5, 6, 7, 8})
    void detSign_whenSingularIntegerMatrix_returnsZero(final int n) {
        final var random = new Random(SEED + n);
        for (var t = 0; t < TIMES; t++) {
            final var m = new double[n * n];
            for (var i = 0; i < (n - 1) * n; i++) {
                m[i] = random.nextInt(2 * INT_BOUND + 1) - INT_BOUND;
            }
            final var c0 = random.nextInt(2 * INT_BOUND + 1) - INT_BOUND;
            final var c1 = random.nextInt(2 * INT_BOUND + 1) - INT_BOUND;
            for (var j = 0; j < n; j++) {
                m[(n - 1) * n + j] = c0 * m[j] + c1 * m[n + j];
            }

            assertEquals(0, RobustPredicates.detSign(m, n));
        }
    }

    /**
     * Checks that exactly singular matrices with non-integer entries (last row equal to the sum of the first two)
     * give an exact zero.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 6, 7, 8})
    void detSign_whenSingularDyadicMatrix_returnsZero(final int n) {
        final var random = new Random(SEED - n);
        for (var t = 0; t < TIMES; t++) {
            final var m = singularDyadicMatrix(random, n);

            assertEquals(0, RobustPredicates.detSign(m, n));
        }
    }

    /**
     * Checks that a classic singular matrix gives an exact zero while the LU determinant is not zero.
     *
     * @throws AlgebraException never.
     */
    @Test
    void detSign_whenClassicSingularMatrix_returnsZeroUnlikeLu() throws AlgebraException {
        final var matrix = new Matrix(CLASSIC_SIZE, CLASSIC_SIZE);
        matrix.fromArray(CLASSIC_SINGULAR, false);

        assertNotEquals(0.0, Utils.det(matrix));
        assertEquals(0, RobustPredicates.detSign(CLASSIC_SINGULAR, CLASSIC_SIZE));
    }

    /**
     * Checks that random matrices give the same sign as an independent exact reference.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 6, 7, 8})
    void detSign_whenRandomMatrix_matchesExactReference(final int n) {
        final var random = new Random(SEED * n);
        for (var t = 0; t < TIMES; t++) {
            final var m = randomMatrix(random, n);

            assertEquals(referenceSign(m, n), RobustPredicates.detSign(m, n));
        }
    }

    /**
     * Checks that nearly singular matrices (a singular matrix with one entry perturbed by one ulp) give the same
     * non-zero sign as an independent exact reference.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 6, 7, 8})
    void detSign_whenNearlySingularMatrix_matchesExactReference(final int n) {
        final var random = new Random(SEED + 2L * n);
        for (var t = 0; t < TIMES; t++) {
            final var m = singularDyadicMatrix(random, n);
            final var index = random.nextInt(n * n);
            m[index] = random.nextBoolean() ? Math.nextUp(m[index]) : Math.nextDown(m[index]);
            final var expected = referenceSign(m, n);

            assertEquals(expected, RobustPredicates.detSign(m, n));
        }
    }

    /**
     * Checks the largest sizes against the exact reference, for random, singular and nearly singular matrices.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {9, 10})
    void detSign_whenLargestSizes_matchesExactReference(final int n) {
        final var random = new Random(SEED + n);
        for (var t = 0; t < LARGE_TIMES; t++) {
            final var m = randomMatrix(random, n);
            final var singular = singularDyadicMatrix(random, n);
            final var nearlySingular = singular.clone();
            nearlySingular[0] = Math.nextUp(nearlySingular[0]);

            assertEquals(referenceSign(m, n), RobustPredicates.detSign(m, n));
            assertEquals(0, RobustPredicates.detSign(singular, n));
            assertEquals(referenceSign(nearlySingular, n), RobustPredicates.detSign(nearlySingular, n));
        }
    }

    /**
     * Checks that swapping two rows or two columns flips the sign.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 5, 8})
    void detSign_whenRowsOrColumnsSwapped_flipsSign(final int n) {
        final var random = new Random(SEED + 3L * n);
        for (var t = 0; t < TIMES; t++) {
            final var m = randomMatrix(random, n);
            final var rowSwapped = m.clone();
            final var columnSwapped = m.clone();
            for (var j = 0; j < n; j++) {
                rowSwapped[j] = m[n + j];
                rowSwapped[n + j] = m[j];
                columnSwapped[j * n] = m[j * n + 1];
                columnSwapped[j * n + 1] = m[j * n];
            }
            final var sign = RobustPredicates.detSign(m, n);

            assertEquals(-sign, RobustPredicates.detSign(rowSwapped, n));
            assertEquals(-sign, RobustPredicates.detSign(columnSwapped, n));
        }
    }

    /**
     * Checks that the input array is never modified, on both the filtered and the exact paths.
     */
    @Test
    void detSign_whenCalled_doesNotModifyInput() {
        final var n = 4;
        final var random = new Random(SEED);
        final var m = randomMatrix(random, n);
        final var singular = singularDyadicMatrix(random, n);
        final var mCopy = m.clone();
        final var singularCopy = singular.clone();

        RobustPredicates.detSign(m, n);
        RobustPredicates.detSign(singular, n, new double[RobustPredicates.requiredWorkSize(n)]);

        assertArrayEquals(mCopy, m);
        assertArrayEquals(singularCopy, singular);
    }

    /**
     * Checks that the overload with an explicit work array gives the same result as the default one, including
     * with a longer work array and a longer matrix array.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 4, 6, 10})
    void detSign_whenWorkProvided_equalsDefaultOverload(final int n) {
        final var random = new Random(SEED + 4L * n);
        final var work = new double[RobustPredicates.requiredWorkSize(RobustPredicates.MAX_SIZE)];
        for (var t = 0; t < LARGE_TIMES; t++) {
            final var m = Arrays.copyOf(randomMatrix(random, n), n * n + 1);
            final var singular = singularDyadicMatrix(random, n);

            assertEquals(RobustPredicates.detSign(m, n), RobustPredicates.detSign(m, n, work));
            assertEquals(RobustPredicates.detSign(singular, n), RobustPredicates.detSign(singular, n, work));
        }
    }

    /**
     * Checks that the floating-point filter certifies the sign of well-conditioned matrices.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 5, 8, 10})
    void filterSign_whenWellConditioned_isCertain(final int n) {
        final var work = new double[RobustPredicates.requiredWorkSize(n)];
        final var identity = new double[n * n];
        final var dominant = randomMatrix(new Random(SEED + n), n);
        for (var i = 0; i < n; i++) {
            identity[i * n + i] = 1.0;
            dominant[i * n + i] = -DOMINANT_DIAGONAL;
        }
        final var expectedDominantSign = n % 2 == 0 ? 1 : -1;

        assertEquals(1, RobustPredicates.filterSign(identity, n, work));
        assertEquals(expectedDominantSign, RobustPredicates.filterSign(dominant, n, work));
    }

    /**
     * Checks that the floating-point filter declines exactly singular matrices.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 5, 8})
    void filterSign_whenExactlySingular_isUncertain(final int n) {
        final var work = new double[RobustPredicates.requiredWorkSize(RobustPredicates.MAX_SIZE)];
        final var singular = singularDyadicMatrix(new Random(SEED + n), n);

        assertEquals(RobustPredicates.UNCERTAIN, RobustPredicates.filterSign(singular, n, work));
        assertEquals(RobustPredicates.UNCERTAIN, RobustPredicates.filterSign(CLASSIC_SINGULAR, CLASSIC_SIZE, work));
    }

    /**
     * Checks that matrices with huge or tiny entries are routed to the exact path and still give the exact sign.
     *
     * @param n matrix size.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 6})
    void detSign_whenHugeOrTinyEntries_usesExactPathAndIsCorrect(final int n) {
        final var random = new Random(SEED + 5L * n);
        final var work = new double[RobustPredicates.requiredWorkSize(n)];
        for (var t = 0; t < LARGE_TIMES; t++) {
            final var huge = randomMatrix(random, n);
            final var tiny = randomMatrix(random, n);
            final var singularHuge = singularDyadicMatrix(random, n);
            for (var i = 0; i < n * n; i++) {
                huge[i] *= HUGE;
                tiny[i] *= TINY;
                singularHuge[i] *= HUGE;
            }

            assertEquals(RobustPredicates.UNCERTAIN, RobustPredicates.filterSign(huge, n, work));
            assertEquals(RobustPredicates.UNCERTAIN, RobustPredicates.filterSign(tiny, n, work));
            assertEquals(referenceSign(huge, n), RobustPredicates.detSign(huge, n));
            assertEquals(referenceSign(tiny, n), RobustPredicates.detSign(tiny, n));
            assertEquals(0, RobustPredicates.detSign(singularHuge, n));
        }
    }

    /**
     * Checks that the required work size is {@code 2 * 2^n}.
     */
    @Test
    void requiredWorkSize_whenValidSize_returnsTwiceTwoToTheN() {
        final var min = RobustPredicates.MIN_SIZE;
        final var max = RobustPredicates.MAX_SIZE;

        assertEquals(2 * (1 << min), RobustPredicates.requiredWorkSize(min));
        assertEquals(2 * (1 << max), RobustPredicates.requiredWorkSize(max));
    }

    /**
     * Checks that an out-of-range size is rejected by {@link RobustPredicates#requiredWorkSize(int)}.
     *
     * @param n invalid size.
     */
    @ParameterizedTest
    @ValueSource(ints = {TOO_SMALL_SIZE, TOO_LARGE_SIZE})
    void requiredWorkSize_whenInvalidSize_throwsIllegalArgumentException(final int n) {
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.requiredWorkSize(n));
    }

    /**
     * Checks that a {@code null} matrix is rejected.
     */
    @Test
    void detSign_whenMatrixIsNull_throwsIllegalArgumentException() {
        final var work = new double[RobustPredicates.requiredWorkSize(CLASSIC_SIZE)];

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.detSign(null, CLASSIC_SIZE));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.detSign(null, CLASSIC_SIZE, work));
    }

    /**
     * Checks that out-of-range sizes are rejected.
     *
     * @param n invalid size.
     */
    @ParameterizedTest
    @ValueSource(ints = {TOO_SMALL_SIZE, TOO_LARGE_SIZE})
    void detSign_whenSizeOutOfRange_throwsIllegalArgumentException(final int n) {
        final var m = new double[TOO_LARGE_SIZE * TOO_LARGE_SIZE];

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.detSign(m, n));
    }

    /**
     * Checks that a matrix array shorter than {@code n * n} is rejected.
     */
    @Test
    void detSign_whenMatrixTooShort_throwsIllegalArgumentException() {
        final var m = new double[CLASSIC_SIZE * CLASSIC_SIZE - 1];

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.detSign(m, CLASSIC_SIZE));
    }

    /**
     * Checks that non-finite entries are rejected.
     *
     * @param value non-finite value.
     */
    @ParameterizedTest
    @ValueSource(doubles = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY})
    void detSign_whenEntryNotFinite_throwsIllegalArgumentException(final double value) {
        final var m = CLASSIC_SINGULAR.clone();
        m[CLASSIC_SIZE] = value;

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.detSign(m, CLASSIC_SIZE));
    }

    /**
     * Checks that a {@code null} or too short work array is rejected.
     */
    @Test
    void detSign_whenWorkInvalid_throwsIllegalArgumentException() {
        final var shortWork = new double[RobustPredicates.requiredWorkSize(CLASSIC_SIZE) - 1];

        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.detSign(CLASSIC_SINGULAR, CLASSIC_SIZE, null));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.detSign(CLASSIC_SINGULAR, CLASSIC_SIZE, shortWork));
    }

    /**
     * Checks that exactly collinear points give zero where plain double evaluation of the same determinant does
     * not.
     *
     * @throws AlgebraException never.
     */
    @Test
    void orientSign_whenCollinearPoints_returnsZeroUnlikePlainDouble() throws AlgebraException {
        final var n = COLLINEAR_POINTS.length / 2;
        final var matrix = new Matrix(n, n);
        final var values = new double[n * n];
        for (var i = 0; i < n; i++) {
            values[i * n] = COLLINEAR_POINTS[2 * i];
            values[i * n + 1] = COLLINEAR_POINTS[2 * i + 1];
            values[i * n + 2] = 1.0;
        }
        matrix.fromArray(values, false);

        assertNotEquals(0.0, Utils.det(matrix));
        assertEquals(0, RobustPredicates.orientSign(COLLINEAR_POINTS, 2));
    }

    /**
     * Checks that affinely dependent points (the last one on the line through the first two) give zero.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3, 4, 6, 9})
    void orientSign_whenAffinelyDependentPoints_returnsZero(final int d) {
        final var random = new Random(SEED + 6L * d);
        for (var t = 0; t < TIMES; t++) {
            final var points = dyadicPoints(random, d + 1, d);
            for (var j = 0; j < d; j++) {
                points[d * d + j] = d == 1 ? points[j] : 2.0 * points[d + j] - points[j];
            }

            assertEquals(0, RobustPredicates.orientSign(points, d));
        }
    }

    /**
     * Checks known orientations in 2D and 3D.
     */
    @Test
    void orientSign_whenKnownOrientation_returnsExpectedSign() {
        final double[] counterclockwise = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
        final double[] clockwise = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0};
        final double[] tetrahedron = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        final double[] increasing = {1.0, 2.0};

        assertEquals(1, RobustPredicates.orientSign(counterclockwise, 2));
        assertEquals(-1, RobustPredicates.orientSign(clockwise, 2));
        assertEquals(-1, RobustPredicates.orientSign(tetrahedron, THREE_D));
        assertEquals(-1, RobustPredicates.orientSign(increasing, 1));
    }

    /**
     * Checks that random and nearly degenerate point sets give the sign of {@code det[p_i - p_d]} computed
     * exactly.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 6})
    void orientSign_whenRandomOrNearlyDegenerate_matchesExactDifferencedDeterminant(final int d) {
        final var random = new Random(SEED + 7L * d);
        for (var t = 0; t < TIMES; t++) {
            final var points = randomMatrix(random, d + 1);
            final var nearlyDegenerate = dyadicPoints(random, d + 1, d);
            for (var j = 0; j < d; j++) {
                nearlyDegenerate[d * d + j] = 2.0 * nearlyDegenerate[d + j] - nearlyDegenerate[j];
            }
            nearlyDegenerate[d * d] = Math.nextUp(nearlyDegenerate[d * d]);

            assertEquals(referenceOrientSign(points, d), RobustPredicates.orientSign(points, d));
            assertEquals(referenceOrientSign(nearlyDegenerate, d), RobustPredicates.orientSign(nearlyDegenerate, d));
        }
    }

    /**
     * Checks that the points array is never modified by the geometric helpers.
     */
    @Test
    void orientSignAndInSphereSign_whenCalled_doNotModifyInputs() {
        final var random = new Random(SEED);
        final var points = dyadicPoints(random, THREE_D + 1, THREE_D);
        final var query = dyadicPoints(random, 1, THREE_D);
        final var pointsCopy = points.clone();
        final var queryCopy = query.clone();

        RobustPredicates.orientSign(points, THREE_D);
        RobustPredicates.inSphereSign(points, query, THREE_D);

        assertArrayEquals(pointsCopy, points);
        assertArrayEquals(queryCopy, query);
    }

    /**
     * Checks known inside, outside and on-circle cases in 2D.
     */
    @Test
    void inSphereSign_whenKnown2dCases_returnsExpectedSign() {
        final double[] counterclockwise = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
        final double[] clockwise = {0.0, 0.0, 0.0, 1.0, 1.0, 0.0};
        final double[] inside = {QUARTER, QUARTER};
        final double[] outside = {2.0, 2.0};
        final double[] on = {1.0, 1.0};

        assertEquals(1, RobustPredicates.inSphereSign(counterclockwise, inside, 2));
        assertEquals(-1, RobustPredicates.inSphereSign(counterclockwise, outside, 2));
        assertEquals(0, RobustPredicates.inSphereSign(counterclockwise, on, 2));
        assertEquals(-1, RobustPredicates.inSphereSign(clockwise, inside, 2));
        assertEquals(1, RobustPredicates.inSphereSign(clockwise, outside, 2));
    }

    /**
     * Checks known inside, outside and on-sphere cases in 3D, relative to the orientation of the points.
     */
    @Test
    void inSphereSign_whenKnown3dCases_returnsSignRelativeToOrientation() {
        final double[] points = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0};
        final double[] inside = {0.0, 0.0, 0.0};
        final double[] outside = {2.0, 0.0, 0.0};
        final double[] on = {0.0, -1.0, 0.0};
        final var orientation = RobustPredicates.orientSign(points, THREE_D);

        assertNotEquals(0, orientation);
        assertEquals(orientation, RobustPredicates.inSphereSign(points, inside, THREE_D));
        assertEquals(-orientation, RobustPredicates.inSphereSign(points, outside, THREE_D));
        assertEquals(0, RobustPredicates.inSphereSign(points, on, THREE_D));
    }

    /**
     * Checks that exactly cocircular points give zero where plain double evaluation of the same determinant
     * does not.
     *
     * @throws AlgebraException never.
     */
    @Test
    void inSphereSign_whenCocircularPoints_returnsZeroUnlikePlainDouble() throws AlgebraException {
        final double[] points = {
                COCIRCULAR_X + 3.0 * COCIRCULAR_SCALE, COCIRCULAR_Y + 4.0 * COCIRCULAR_SCALE,
                COCIRCULAR_X + 5.0 * COCIRCULAR_SCALE, COCIRCULAR_Y,
                COCIRCULAR_X - 4.0 * COCIRCULAR_SCALE, COCIRCULAR_Y + 3.0 * COCIRCULAR_SCALE
        };
        final double[] query = {COCIRCULAR_X, COCIRCULAR_Y - 5.0 * COCIRCULAR_SCALE};
        final var n = 4;
        final var values = new double[n * n];
        for (var i = 0; i < n; i++) {
            final var x = i < n - 1 ? points[2 * i] : query[0];
            final var y = i < n - 1 ? points[2 * i + 1] : query[1];
            values[i * n] = x;
            values[i * n + 1] = y;
            values[i * n + 2] = x * x + y * y;
            values[i * n + THREE_D] = 1.0;
        }
        final var matrix = new Matrix(n, n);
        matrix.fromArray(values, false);

        assertNotEquals(0.0, Utils.det(matrix));
        assertEquals(0, RobustPredicates.inSphereSign(points, query, 2));
    }

    /**
     * Checks that exactly cospherical points (translated and scaled unit vectors) give zero, and that perturbing
     * the query by one ulp gives the exact non-zero sign.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {2, 3, 4, 5, 6, 8})
    void inSphereSign_whenCosphericalOrNearlyCospherical_matchesExactReference(final int d) {
        final var random = new Random(SEED + 8L * d);
        for (var t = 0; t < LARGE_TIMES; t++) {
            final var center = dyadicPoints(random, 1, d);
            final var scale = Math.scalb(1.0, random.nextInt(2 * DYADIC_BITS) - DYADIC_BITS);
            final var points = new double[(d + 1) * d];
            final var query = center.clone();
            for (var i = 0; i < d; i++) {
                System.arraycopy(center, 0, points, i * d, d);
                points[i * d + i] += scale;
            }
            System.arraycopy(center, 0, points, d * d, d);
            points[d * d] -= scale;
            query[1] -= scale;
            final var perturbed = query.clone();
            perturbed[0] = Math.nextUp(perturbed[0]);

            assertEquals(0, RobustPredicates.inSphereSign(points, query, d));
            assertEquals(referenceInSphereSign(points, perturbed, d),
                    RobustPredicates.inSphereSign(points, perturbed, d));
        }
    }

    /**
     * Checks that random configurations give the sign of the lifted differenced determinant
     * {@code det[p_i - q, |p_i - q|^2]} computed exactly.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3, 4, 5, 6})
    void inSphereSign_whenRandom_matchesExactLiftedDeterminant(final int d) {
        final var random = new Random(SEED + 9L * d);
        for (var t = 0; t < TIMES; t++) {
            final var points = randomMatrix(random, d + 1);
            final var query = randomMatrix(random, d);

            assertEquals(referenceInSphereSign(points, query, d), RobustPredicates.inSphereSign(points, query, d));
        }
    }

    /**
     * Checks that huge coordinates, whose squared norms overflow, still give the exact sign.
     */
    @Test
    void inSphereSign_whenHugeCoordinates_usesExactPathAndIsCorrect() {
        final double[] points = {0.0, 0.0, HUGE, 0.0, 0.0, HUGE};
        final double[] inside = {QUARTER * HUGE, QUARTER * HUGE};
        final double[] on = {HUGE, HUGE};

        assertEquals(1, RobustPredicates.inSphereSign(points, inside, 2));
        assertEquals(0, RobustPredicates.inSphereSign(points, on, 2));
    }

    /**
     * Checks argument validation of {@link RobustPredicates#orientSign(double[], int)}.
     */
    @Test
    void orientSign_whenInvalidArguments_throwsIllegalArgumentException() {
        final var valid = new double[RobustPredicates.MAX_SIZE * RobustPredicates.MAX_SIZE];
        final double[] shortPoints = {0.0, 0.0, 1.0, 0.0, 0.0};
        final double[] notFinite = {0.0, 0.0, 1.0, 0.0, 0.0, Double.NaN};

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(null, 2));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(valid, 0));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.orientSign(valid, RobustPredicates.MAX_SIZE));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(shortPoints, 2));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(notFinite, 2));
    }

    /**
     * Checks argument validation of {@link RobustPredicates#inSphereSign(double[], double[], int)}.
     */
    @Test
    void inSphereSign_whenInvalidArguments_throwsIllegalArgumentException() {
        final var valid = new double[RobustPredicates.MAX_SIZE * RobustPredicates.MAX_SIZE];
        final double[] points = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
        final double[] query = {QUARTER, QUARTER};
        final double[] shortQuery = {QUARTER};
        final double[] shortPoints = {0.0, 0.0, 1.0, 0.0, 0.0};
        final double[] notFinitePoints = {0.0, 0.0, 1.0, 0.0, 0.0, Double.POSITIVE_INFINITY};
        final double[] notFiniteQuery = {QUARTER, Double.NaN};
        final var tooLarge = RobustPredicates.MAX_SIZE - 1;

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(null, query, 2));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(points, null, 2));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(valid, valid, 0));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(valid, valid, tooLarge));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(shortPoints, query, 2));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(points, shortQuery, 2));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.inSphereSign(notFinitePoints, query, 2));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.inSphereSign(points, notFiniteQuery, 2));
    }

    /**
     * Checks the work sizes required by the geometric helpers with a caller-provided work array.
     */
    @Test
    void requiredOrientAndInSphereWorkSize_whenValid_returnsMatrixPlusFilterSpace() {
        for (var d = 1; d < RobustPredicates.MAX_SIZE; d++) {
            final var n = d + 1;
            assertEquals(RobustPredicates.requiredWorkSize(n) + n * n, RobustPredicates.requiredOrientWorkSize(d));
        }
        for (var d = 1; d < RobustPredicates.MAX_SIZE - 1; d++) {
            final var n = d + 2;
            assertEquals(RobustPredicates.requiredWorkSize(n) + n * n,
                    RobustPredicates.requiredInSphereWorkSize(d));
        }
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.requiredOrientWorkSize(0));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.requiredOrientWorkSize(RobustPredicates.MAX_SIZE));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.requiredInSphereWorkSize(0));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.requiredInSphereWorkSize(RobustPredicates.MAX_SIZE - 1));
    }

    /**
     * Checks that the orientation overload with a caller-provided (dirty) work array gives the same sign as the
     * default overload, on both the filtered and the exact path, for every supported dimension.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3, 4, 5, 6, 7, 8, 9})
    void orientSign_whenWorkProvided_matchesDefaultOverload(final int d) {
        final var random = new Random(SEED + 11L * d);
        final var work = new double[RobustPredicates.requiredOrientWorkSize(d)];
        for (var t = 0; t < TIMES; t++) {
            Arrays.fill(work, Double.NaN);
            final var points = randomMatrix(random, d + 1);
            final var degenerate = dyadicPoints(random, d + 1, d);
            System.arraycopy(degenerate, 0, degenerate, d * d, d);

            assertEquals(RobustPredicates.orientSign(points, d), RobustPredicates.orientSign(points, d, work));
            assertEquals(0, RobustPredicates.orientSign(degenerate, d, work));
        }
    }

    /**
     * Checks that the in-sphere overload with a caller-provided (dirty) work array gives the same sign as the
     * default overload, on both the filtered and the exact path, for every supported dimension.
     *
     * @param d number of dimensions.
     */
    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3, 4, 5, 6, 7, 8})
    void inSphereSign_whenWorkProvided_matchesDefaultOverload(final int d) {
        final var random = new Random(SEED + 13L * d);
        final var work = new double[RobustPredicates.requiredInSphereWorkSize(d)];
        for (var t = 0; t < TIMES; t++) {
            Arrays.fill(work, Double.NaN);
            final var points = randomMatrix(random, d + 1);
            final var query = randomMatrix(random, d);
            final var onPoint = Arrays.copyOf(points, d);

            assertEquals(RobustPredicates.inSphereSign(points, query, d),
                    RobustPredicates.inSphereSign(points, query, d, work));
            assertEquals(0, RobustPredicates.inSphereSign(points, onPoint, d, work));
        }
        final double[] points = {0.0, 0.0, HUGE, 0.0, 0.0, HUGE};
        final double[] inside = {QUARTER * HUGE, QUARTER * HUGE};
        assertEquals(1, RobustPredicates.inSphereSign(points, inside, 2,
                new double[RobustPredicates.requiredInSphereWorkSize(2)]));
    }

    /**
     * Checks argument validation of the geometric helpers with a caller-provided work array.
     */
    @Test
    void orientSignAndInSphereSign_whenWorkInvalid_throwsIllegalArgumentException() {
        final double[] points = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0};
        final double[] query = {QUARTER, QUARTER};
        final var shortOrientWork = new double[RobustPredicates.requiredOrientWorkSize(2) - 1];
        final var shortInSphereWork = new double[RobustPredicates.requiredInSphereWorkSize(2) - 1];
        final var orientWork = new double[RobustPredicates.requiredOrientWorkSize(2)];

        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(points, 2, null));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(points, 2, shortOrientWork));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.orientSign(null, 2, orientWork));
        assertThrows(IllegalArgumentException.class, () -> RobustPredicates.inSphereSign(points, query, 2, null));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.inSphereSign(points, query, 2, shortInSphereWork));
        assertThrows(IllegalArgumentException.class,
                () -> RobustPredicates.inSphereSign(points, null, 2, shortInSphereWork));
    }

    /**
     * Creates a random matrix with entries uniformly distributed in {@code [-1, 1)}.
     *
     * @param random random generator.
     * @param n      matrix size.
     * @return row-major matrix.
     */
    private static double[] randomMatrix(final Random random, final int n) {
        final var m = new double[n * n];
        for (var i = 0; i < m.length; i++) {
            m[i] = 2.0 * random.nextDouble() - 1.0;
        }
        return m;
    }

    /**
     * Creates random dyadic coordinates in {@code [-1, 1)}, so that sums and doubles of them are exact.
     *
     * @param random random generator.
     * @param count  number of points.
     * @param d      number of dimensions.
     * @return row-major coordinates.
     */
    private static double[] dyadicPoints(final Random random, final int count, final int d) {
        final var points = new double[count * d];
        final var scale = Math.scalb(1.0, -DYADIC_BITS);
        for (var i = 0; i < points.length; i++) {
            points[i] = (random.nextInt(2 << DYADIC_BITS) - (1 << DYADIC_BITS)) * scale;
        }
        return points;
    }

    /**
     * Creates an exactly singular matrix with dyadic entries in {@code [-1, 1)}, whose last row is the exact sum
     * of its first two rows.
     *
     * @param random random generator.
     * @param n      matrix size.
     * @return row-major singular matrix.
     */
    private static double[] singularDyadicMatrix(final Random random, final int n) {
        final var m = new double[n * n];
        final var scale = Math.scalb(1.0, -DYADIC_BITS);
        for (var i = 0; i < (n - 1) * n; i++) {
            m[i] = (random.nextInt(2 << DYADIC_BITS) - (1 << DYADIC_BITS)) * scale;
        }
        final var last = (n - 1) * n;
        for (var j = 0; j < n; j++) {
            m[last + j] += m[j];
            m[last + j] += n > 2 ? m[n + j] : 0.0;
        }
        return m;
    }

    /**
     * Computes the exact sign of a determinant with fraction-free Gaussian elimination (Bareiss algorithm) in
     * {@link BigDecimal} arithmetic, independently of the implementation under test. Every division of the
     * algorithm is exact, since its results are minors of the matrix.
     *
     * @param m row-major matrix.
     * @param n matrix size.
     * @return exact sign of the determinant.
     */
    private static int referenceSign(final double[] m, final int n) {
        final var a = new BigDecimal[n][n];
        for (var i = 0; i < n; i++) {
            for (var j = 0; j < n; j++) {
                a[i][j] = new BigDecimal(m[i * n + j]);
            }
        }
        return referenceSign(a);
    }

    /**
     * Computes the exact sign of {@code det[p_i - p_d]} ({@code i = 0 .. d - 1}), the differenced orientation
     * determinant, in {@link BigDecimal} arithmetic.
     *
     * @param points row-major coordinates of {@code d + 1} points.
     * @param d      number of dimensions.
     * @return exact orientation sign.
     */
    private static int referenceOrientSign(final double[] points, final int d) {
        final var a = new BigDecimal[d][d];
        for (var i = 0; i < d; i++) {
            for (var j = 0; j < d; j++) {
                a[i][j] = new BigDecimal(points[i * d + j]).subtract(new BigDecimal(points[d * d + j]));
            }
        }
        return referenceSign(a);
    }

    /**
     * Computes the exact sign of the lifted differenced determinant {@code det[p_i - q, |p_i - q|^2]} in
     * {@link BigDecimal} arithmetic.
     *
     * @param points row-major coordinates of {@code d + 1} points.
     * @param query  coordinates of the query point.
     * @param d      number of dimensions.
     * @return exact in-sphere sign.
     */
    private static int referenceInSphereSign(final double[] points, final double[] query, final int d) {
        final var n = d + 1;
        final var a = new BigDecimal[n][n];
        for (var i = 0; i < n; i++) {
            var squaredNorm = BigDecimal.ZERO;
            for (var j = 0; j < d; j++) {
                final var diff = new BigDecimal(points[i * d + j]).subtract(new BigDecimal(query[j]));
                a[i][j] = diff;
                squaredNorm = squaredNorm.add(diff.multiply(diff));
            }
            a[i][d] = squaredNorm;
        }
        return referenceSign(a);
    }

    /**
     * Computes the exact sign of the determinant of a matrix of exact values with fraction-free Gaussian
     * elimination (Bareiss algorithm). The matrix is modified.
     *
     * @param a square matrix, modified in place.
     * @return exact sign of the determinant.
     */
    private static int referenceSign(final BigDecimal[][] a) {
        final var n = a.length;
        var sign = 1;
        var previous = BigDecimal.ONE;
        for (var k = 0; k < n - 1; k++) {
            if (a[k][k].signum() == 0) {
                var pivot = k + 1;
                while (pivot < n && a[pivot][k].signum() == 0) {
                    pivot++;
                }
                if (pivot == n) {
                    return 0;
                }
                final var tmp = a[k];
                a[k] = a[pivot];
                a[pivot] = tmp;
                sign = -sign;
            }
            for (var i = k + 1; i < n; i++) {
                for (var j = k + 1; j < n; j++) {
                    a[i][j] = a[i][j].multiply(a[k][k]).subtract(a[i][k].multiply(a[k][j])).divide(previous);
                }
            }
            previous = a[k][k];
        }
        return sign * a[n - 1][n - 1].signum();
    }
}
