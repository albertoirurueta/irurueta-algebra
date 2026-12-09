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

import java.math.BigDecimal;

/**
 * Robust predicates returning the <b>exact</b> sign ({@code -1}, {@code 0} or {@code +1}) of the determinant of
 * small square matrices (size {@code n} from 2 to {@link #MAX_SIZE}), as needed by computational geometry
 * (orientation and in-sphere tests).
 * <p>
 * <b>Matrix layout.</b> Matrices are passed as a flat {@code double[]} in row-major order, i.e. entry
 * {@code (i, j)} is {@code m[i * n + j]}. The array is owned by the caller and is never modified. Because the
 * determinant of a matrix and of its transpose are equal, a column-major array (such as the internal buffer of
 * {@link Matrix}) passed with the same {@code n} yields the same sign.
 * <p>
 * <b>Floating-point filter.</b> The determinant is first evaluated in plain {@code double} arithmetic by Laplace
 * expansion computed through dynamic programming over column subsets: row {@code k} (0-based) is expanded over
 * every subset of {@code k + 1} columns, reusing the minors of the previous row. The same recurrence computes,
 * alongside the determinant {@code D}, the permanent {@code P} of the matrix of absolute values. Expanding row
 * {@code k} (0-based) adds one multiplication and at most {@code k} additions to the dependency chain, i.e. at
 * most {@code k + 1} rounding errors per level and {@code 1 + 2 + ... + n} in total, so by the
 * standard rounding error analysis (Higham, <i>Accuracy and Stability of Numerical Algorithms</i>, 2nd ed.,
 * Lemma 3.1) the computed determinant {@code D'} satisfies
 * <pre>
 *     |D' - D| &lt;= gamma(m) * P,   m = n (n + 1) / 2,   gamma(m) = m u / (1 - m u),   u = 2^-53.
 * </pre>
 * This is the "permanent" style of bound used by Shewchuk (<i>Adaptive Precision Floating-Point Arithmetic and
 * Fast Robust Geometric Predicates</i>, Discrete &amp; Computational Geometry 18, 1997). The sign of {@code D'} is
 * certain, and returned, when {@code |D'|} exceeds the bound multiplied by a safety factor of 2 (which also
 * absorbs the rounding of {@code P} itself). To keep the bound rigorous, the filter declines (and the exact path
 * runs) whenever any non-zero entry has a magnitude outside {@code [2^-100, 2^100]}: within that range no
 * intermediate product of at most {@link #MAX_SIZE} entries can overflow, and the absolute error of any possible
 * underflow is negligible against the bound. The filter also declines if {@code P} is not finite.
 * <p>
 * <b>Exact fallback.</b> When the filter is uncertain (determinant zero or extremely small compared to the
 * entries, or entries outside the range above), the same dynamic programming runs on {@link BigDecimal} values
 * built with {@link BigDecimal#BigDecimal(double)} (the exact binary value of every entry) without any
 * {@link java.math.MathContext}, so every product and sum is exact and so is the returned sign.
 * <p>
 * <b>Cost.</b> The filter costs {@code O(n 2^n)} floating-point operations (about 10 000 for {@code n = 10}) and
 * needs {@link #requiredWorkSize(int)} doubles of scratch space. Methods without an explicit work array use a
 * per-thread cached buffer created on the first call of each thread (about 17 KB), so the filtered path is
 * allocation-free afterwards. Every method also has an overload taking a caller-provided work array (sized by
 * {@link #requiredWorkSize(int)}, {@link #requiredOrientWorkSize(int)} or {@link #requiredInSphereWorkSize(int)}):
 * prefer it on short-lived threads, notably Java 21 virtual threads (each new thread would otherwise create its
 * own cached buffer), or in containers where a {@link ThreadLocal} holding a library class is undesirable. The
 * exact path allocates and is orders of magnitude slower; it is expected to run rarely (degenerate or nearly
 * degenerate inputs).
 * <p>
 * <b>Thread safety.</b> All methods are static and thread-safe: the cached scratch buffers are per thread, and a
 * caller-provided work array must not be shared between concurrent calls.
 */
public final class RobustPredicates {

    /**
     * Maximum supported matrix size {@code n}.
     */
    public static final int MAX_SIZE = 10;

    /**
     * Minimum supported matrix size {@code n}.
     */
    public static final int MIN_SIZE = 2;

    /**
     * Value returned by the floating-point filter when it cannot certify the sign of the determinant.
     */
    static final int UNCERTAIN = Integer.MIN_VALUE;

    /**
     * Unit roundoff of IEEE 754 double precision ({@code 2^-53}).
     */
    private static final double UNIT_ROUNDOFF = 0x1.0p-53;

    /**
     * Safety factor applied to the forward error bound of the filter.
     */
    private static final double SAFETY_FACTOR = 2.0;

    /**
     * Smallest magnitude of a non-zero entry accepted by the filter. Smaller entries route to the exact path,
     * since products of several of them could underflow.
     */
    private static final double MIN_FILTER_MAGNITUDE = 0x1.0p-100;

    /**
     * Largest magnitude of an entry accepted by the filter. Larger entries route to the exact path, since
     * products of several of them could overflow.
     */
    private static final double MAX_FILTER_MAGNITUDE = 0x1.0p100;

    /**
     * Per-thread cached scratch buffers, making the filtered path allocation-free after the first call of each
     * thread.
     */
    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    /**
     * Constructor. Prevents instantiation of this utility class.
     */
    private RobustPredicates() {
    }

    /**
     * Gets the minimum length of the work array needed by {@link #detSign(double[], int, double[])} for a matrix
     * of size {@code n}, which is {@code 2 * 2^n}.
     *
     * @param n matrix size, between {@link #MIN_SIZE} and {@link #MAX_SIZE}.
     * @return minimum work array length.
     * @throws IllegalArgumentException if {@code n} is out of range.
     */
    public static int requiredWorkSize(final int n) {
        checkSize(n);
        return 2 << n;
    }

    /**
     * Gets the minimum length of the work array needed by {@link #orientSign(double[], int, double[])} for
     * {@code d} dimensions: the {@code (d + 1) x (d + 1)} matrix plus {@link #requiredWorkSize(int)} values for
     * size {@code d + 1}.
     *
     * @param d number of dimensions, between 1 and {@code MAX_SIZE - 1}.
     * @return minimum work array length.
     * @throws IllegalArgumentException if {@code d} is out of range.
     */
    public static int requiredOrientWorkSize(final int d) {
        checkOrientDimension(d);
        final var n = d + 1;
        return requiredWorkSize(n) + n * n;
    }

    /**
     * Gets the minimum length of the work array needed by
     * {@link #inSphereSign(double[], double[], int, double[])} for {@code d} dimensions: the
     * {@code (d + 2) x (d + 2)} matrix plus {@link #requiredWorkSize(int)} values for size {@code d + 2}.
     *
     * @param d number of dimensions, between 1 and {@code MAX_SIZE - 2}.
     * @return minimum work array length.
     * @throws IllegalArgumentException if {@code d} is out of range.
     */
    public static int requiredInSphereWorkSize(final int d) {
        checkInSphereDimension(d);
        final var n = d + 2;
        return requiredWorkSize(n) + n * n;
    }

    /**
     * Computes the exact sign of the determinant of a square matrix using a per-thread cached work buffer.
     * <p>
     * Allocation-free when the floating-point filter is certain (after the first call of each thread); otherwise
     * an exact {@link BigDecimal} evaluation runs. See the class documentation for the error bound and cost.
     *
     * @param m matrix entries in row-major order ({@code m[i * n + j]}); only the first {@code n * n} values are
     *          read and the array is never modified.
     * @param n matrix size, between {@link #MIN_SIZE} and {@link #MAX_SIZE}.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact sign of the determinant.
     * @throws IllegalArgumentException if {@code m} is {@code null}, {@code n} is out of range, {@code m} has less
     *                                  than {@code n * n} values, or any of those values is NaN or infinite.
     */
    public static int detSign(final double[] m, final int n) {
        checkMatrix(m, n);
        return detSignInternal(m, n, SCRATCH.get().work);
    }

    /**
     * Computes the exact sign of the determinant of a square matrix using a caller-provided work array.
     * <p>
     * Allocation-free when the floating-point filter is certain; otherwise an exact {@link BigDecimal}
     * evaluation runs. See the class documentation for the error bound and cost.
     *
     * @param m    matrix entries in row-major order ({@code m[i * n + j]}); only the first {@code n * n} values
     *             are read and the array is never modified.
     * @param n    matrix size, between {@link #MIN_SIZE} and {@link #MAX_SIZE}.
     * @param work scratch array of at least {@link #requiredWorkSize(int)} values; its content is overwritten.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact sign of the determinant.
     * @throws IllegalArgumentException if {@code m} or {@code work} is {@code null}, {@code n} is out of range,
     *                                  {@code m} has less than {@code n * n} values, any of those values is NaN
     *                                  or infinite, or {@code work} is too short.
     */
    public static int detSign(final double[] m, final int n, final double[] work) {
        checkMatrix(m, n);
        checkWork(work, requiredWorkSize(n));
        return detSignInternal(m, n, work);
    }

    /**
     * Computes the exact orientation sign of {@code d + 1} points in {@code d} dimensions.
     * <p>
     * The result is the sign of the {@code (d + 1) x (d + 1)} determinant whose row {@code i} is
     * {@code [p_i, 1]}. Subtracting the last row from the others and expanding along the column of ones shows
     * it equals the sign of the {@code d x d} determinant {@code det[p_i - p_d]} ({@code i = 0 .. d - 1}).
     * For {@code d = 2} it is positive when the three points are counterclockwise. In general the raw
     * determinant sign is returned so that callers can apply their own orientation convention (swapping any two
     * points flips it). Zero means the points are exactly affinely dependent (coincident for {@code d = 1},
     * collinear for {@code d = 2}, coplanar for {@code d = 3}).
     * <p>
     * The matrix entries are the raw coordinates, so no input rounding takes place; the evaluation follows
     * {@link #detSign(double[], int)} (filter with the documented error bound, exact fallback) using the
     * per-thread cached buffers, so the filtered path is allocation-free.
     *
     * @param points coordinates of the {@code d + 1} points, flat and row-major (point {@code i} coordinate
     *               {@code j} is {@code points[i * d + j]}); only the first {@code (d + 1) * d} values are read
     *               and the array is never modified.
     * @param d      number of dimensions, between 1 and {@code MAX_SIZE - 1}.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact orientation sign.
     * @throws IllegalArgumentException if {@code points} is {@code null}, {@code d} is out of range,
     *                                  {@code points} is too short or contains a NaN or infinite coordinate.
     */
    public static int orientSign(final double[] points, final int d) {
        checkOrientArgs(points, d);
        final var scratch = SCRATCH.get();
        return orientSignInternal(points, d, scratch.matrix, 0, scratch.work);
    }

    /**
     * Computes the exact orientation sign of {@code d + 1} points in {@code d} dimensions using a caller-provided
     * work array, which holds both the matrix and the filter scratch space. Same result and semantics as
     * {@link #orientSign(double[], int)}, without any per-thread cached buffer: the filtered path never
     * allocates.
     *
     * @param points coordinates of the {@code d + 1} points, flat and row-major (point {@code i} coordinate
     *               {@code j} is {@code points[i * d + j]}); only the first {@code (d + 1) * d} values are read
     *               and the array is never modified.
     * @param d      number of dimensions, between 1 and {@code MAX_SIZE - 1}.
     * @param work   scratch array of at least {@link #requiredOrientWorkSize(int)} values; its content is
     *               overwritten.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact orientation sign.
     * @throws IllegalArgumentException if {@code points} or {@code work} is {@code null}, {@code d} is out of
     *                                  range, {@code points} is too short or contains a NaN or infinite
     *                                  coordinate, or {@code work} is too short.
     */
    public static int orientSign(final double[] points, final int d, final double[] work) {
        checkOrientArgs(points, d);
        checkWork(work, requiredOrientWorkSize(d));
        return orientSignInternal(points, d, work, requiredWorkSize(d + 1), work);
    }

    /**
     * Computes the exact in-sphere sign of a query point with respect to the sphere through {@code d + 1} points
     * in {@code d} dimensions.
     * <p>
     * The result is the sign of the {@code (d + 2) x (d + 2)} determinant whose row {@code i} is
     * {@code [p_i, |p_i|^2, 1]} for the {@code d + 1} points and whose last row is {@code [q, |q|^2, 1]}.
     * Subtracting the last row from the others, then subtracting {@code 2 q_j} times column {@code j} from the
     * lifted column and expanding along the column of ones, shows it equals the sign of the lifted
     * {@code (d + 1) x (d + 1)} determinant {@code det[p_i - q, |p_i - q|^2]}.
     * <p>
     * Sign convention: the result equals {@code orientSign(points, d)} when {@code q} is strictly inside the
     * sphere, its opposite when {@code q} is strictly outside, and {@code 0} when {@code q} lies exactly on it
     * (or the points are degenerate and {@code q} lies on their common affine hull's lifted image). In
     * particular, for positively oriented points a positive result means "inside".
     * <p>
     * The squared norms are rounded in {@code double}, which is accounted for by widening the filter bound by
     * {@code gamma(d + 1)} relative to the permanent; when the filter is uncertain the exact path rebuilds every
     * entry from the coordinates in {@link BigDecimal}, squares included, so the result is always exact. The
     * filtered path uses the per-thread cached buffers and is allocation-free.
     * <p>
     * <b>Coordinate range.</b> The filter only accepts matrix entries whose magnitude is zero or within
     * {@code [2^-100, 2^100]} (see the class documentation), and this applies to the lifted entries
     * {@code |p_i|^2} too. Hence if any coordinate has magnitude of about {@code 2^50} (~1.1e15) or more, or a
     * point (or the query) is non-zero but has squared norm below {@code 2^-100} (every coordinate below about
     * {@code 2^-50}, ~8.9e-16), the filter always declines and the much slower exact path runs, even for well
     * conditioned inputs. The result is still exact; for speed, translate (e.g. to the centroid) and/or scale
     * the points by a power of two first, which changes neither the sign nor the exactness of exactly
     * representable inputs.
     *
     * @param points coordinates of the {@code d + 1} points, flat and row-major (point {@code i} coordinate
     *               {@code j} is {@code points[i * d + j]}); only the first {@code (d + 1) * d} values are read
     *               and the array is never modified.
     * @param query  coordinates of the query point; only the first {@code d} values are read and the array is
     *               never modified.
     * @param d      number of dimensions, between 1 and {@code MAX_SIZE - 2}.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact in-sphere sign.
     * @throws IllegalArgumentException if {@code points} or {@code query} is {@code null}, {@code d} is out of
     *                                  range, either array is too short, or any coordinate is NaN or infinite.
     */
    public static int inSphereSign(final double[] points, final double[] query, final int d) {
        checkInSphereArgs(points, query, d);
        final var scratch = SCRATCH.get();
        return inSphereSignInternal(points, query, d, scratch.matrix, 0, scratch.work);
    }

    /**
     * Computes the exact in-sphere sign of a query point using a caller-provided work array, which holds both
     * the matrix and the filter scratch space. Same result and semantics as
     * {@link #inSphereSign(double[], double[], int)}, without any per-thread cached buffer: the filtered path
     * never allocates.
     *
     * @param points coordinates of the {@code d + 1} points, flat and row-major (point {@code i} coordinate
     *               {@code j} is {@code points[i * d + j]}); only the first {@code (d + 1) * d} values are read
     *               and the array is never modified.
     * @param query  coordinates of the query point; only the first {@code d} values are read and the array is
     *               never modified.
     * @param d      number of dimensions, between 1 and {@code MAX_SIZE - 2}.
     * @param work   scratch array of at least {@link #requiredInSphereWorkSize(int)} values; its content is
     *               overwritten.
     * @return {@code -1}, {@code 0} or {@code +1}, the exact in-sphere sign.
     * @throws IllegalArgumentException if {@code points}, {@code query} or {@code work} is {@code null}, {@code d}
     *                                  is out of range, {@code points} or {@code query} is too short or contains
     *                                  a NaN or infinite coordinate, or {@code work} is too short.
     */
    public static int inSphereSign(final double[] points, final double[] query, final int d, final double[] work) {
        checkInSphereArgs(points, query, d);
        checkWork(work, requiredInSphereWorkSize(d));
        return inSphereSignInternal(points, query, d, work, requiredWorkSize(d + 2), work);
    }

    /**
     * Runs only the floating-point filter on a valid matrix, without exact fallback. Intended for tests that
     * check which path is taken.
     *
     * @param m    matrix entries in row-major order.
     * @param n    matrix size, between {@link #MIN_SIZE} and {@link #MAX_SIZE}.
     * @param work scratch array of at least {@link #requiredWorkSize(int)} values.
     * @return {@code -1}, {@code 0} or {@code +1} when the filter is certain, {@link #UNCERTAIN} otherwise.
     */
    static int filterSign(final double[] m, final int n, final double[] work) {
        return filter(m, 0, n, work, 0.0);
    }

    /**
     * Computes the sign of a validated matrix: filter first, exact evaluation if the filter is uncertain.
     *
     * @param m    matrix entries in row-major order.
     * @param n    matrix size.
     * @param work scratch array of at least {@link #requiredWorkSize(int)} values.
     * @return exact sign of the determinant.
     */
    private static int detSignInternal(final double[] m, final int n, final double[] work) {
        final var sign = filter(m, 0, n, work, 0.0);
        if (sign != UNCERTAIN) {
            return sign;
        }
        return exact(toBigDecimal(m, 0, n), n);
    }

    /**
     * Builds the orientation matrix {@code [p_i, 1]} into {@code matrix} (starting at {@code matrixOffset}) and
     * computes its exact determinant sign.
     *
     * @param points       validated point coordinates.
     * @param d            validated number of dimensions.
     * @param matrix       array receiving the {@code (d + 1) x (d + 1)} matrix.
     * @param matrixOffset position of the matrix within {@code matrix}.
     * @param work         filter scratch array (its first {@code requiredWorkSize(d + 1)} values are used).
     * @return exact orientation sign.
     */
    private static int orientSignInternal(final double[] points, final int d, final double[] matrix,
                                          final int matrixOffset, final double[] work) {
        final var n = d + 1;
        for (var i = 0; i < n; i++) {
            final var rowOffset = matrixOffset + i * n;
            System.arraycopy(points, i * d, matrix, rowOffset, d);
            matrix[rowOffset + d] = 1.0;
        }
        final var sign = filter(matrix, matrixOffset, n, work, 0.0);
        if (sign != UNCERTAIN) {
            return sign;
        }
        return exact(toBigDecimal(matrix, matrixOffset, n), n);
    }

    /**
     * Builds the lifted matrix {@code [p_i, |p_i|^2, 1]} (last row the query) into {@code matrix} (starting at
     * {@code matrixOffset}) and computes its exact determinant sign.
     *
     * @param points       validated point coordinates.
     * @param query        validated query coordinates.
     * @param d            validated number of dimensions.
     * @param matrix       array receiving the {@code (d + 2) x (d + 2)} matrix.
     * @param matrixOffset position of the matrix within {@code matrix}.
     * @param work         filter scratch array (its first {@code requiredWorkSize(d + 2)} values are used).
     * @return exact in-sphere sign.
     */
    private static int inSphereSignInternal(final double[] points, final double[] query, final int d,
                                            final double[] matrix, final int matrixOffset,
                                            final double[] work) {
        final var n = d + 2;
        for (var i = 0; i < n; i++) {
            final var source = i <= d ? points : query;
            final var offset = i <= d ? i * d : 0;
            final var rowOffset = matrixOffset + i * n;
            var squaredNorm = 0.0;
            for (var j = 0; j < d; j++) {
                final var value = source[offset + j];
                matrix[rowOffset + j] = value;
                squaredNorm += value * value;
            }
            matrix[rowOffset + d] = squaredNorm;
            matrix[rowOffset + d + 1] = 1.0;
        }

        final var sign = filter(matrix, matrixOffset, n, work, gamma(d + 1));
        if (sign != UNCERTAIN) {
            return sign;
        }
        return exact(liftedEntries(points, query, d), n);
    }

    /**
     * Floating-point filter. Evaluates the determinant {@code D} and the permanent of absolute values {@code P}
     * by dynamic programming over column subsets, storing {@code D} of subset {@code mask} in
     * {@code work[mask]} and {@code P} in {@code work[2^n + mask]}, and certifies the sign of {@code D} when
     * {@code |D| > 2 * (gamma(n (n + 1) / 2) + extraRelErr) * P}.
     *
     * @param m           array holding the matrix entries in row-major order (assumed finite).
     * @param mOffset     position of entry {@code (0, 0)} within {@code m}.
     * @param n           matrix size.
     * @param work        scratch array of at least {@code 2 * 2^n} values.
     * @param extraRelErr additional relative error, with respect to {@code P}, already present in the entries
     *                    (e.g. from rounded computed entries); zero for exact entries.
     * @return {@code -1}, {@code 0} or {@code +1} when certain, {@link #UNCERTAIN} otherwise.
     */
    private static int filter(final double[] m, final int mOffset, final int n, final double[] work,
                              final double extraRelErr) {
        final var count = n * n;
        for (var i = mOffset; i < mOffset + count; i++) {
            final var abs = Math.abs(m[i]);
            if (abs != 0.0 && (abs < MIN_FILTER_MAGNITUDE || !(abs <= MAX_FILTER_MAGNITUDE))) {
                return UNCERTAIN;
            }
        }

        final var size = 1 << n;
        work[0] = 1.0;
        work[size] = 1.0;
        for (var mask = 1; mask < size; mask++) {
            final var row = Integer.bitCount(mask) - 1;
            final var rowOffset = mOffset + row * n;
            var det = 0.0;
            var perm = 0.0;
            var pos = row;
            var bits = mask;
            while (bits != 0) {
                final var j = Integer.numberOfTrailingZeros(bits);
                bits &= bits - 1;
                final var a = m[rowOffset + j];
                final var sub = mask ^ (1 << j);
                final var term = a * work[sub];
                if ((pos & 1) == 0) {
                    det += term;
                } else {
                    det -= term;
                }
                perm += Math.abs(a) * work[size + sub];
                pos++;
            }
            work[mask] = det;
            work[size + mask] = perm;
        }

        final var det = work[size - 1];
        final var perm = work[2 * size - 1];
        if (!Double.isFinite(perm)) {
            return UNCERTAIN;
        }
        final var bound = SAFETY_FACTOR * (gamma(n * (n + 1) / 2) + extraRelErr) * perm;
        if (Math.abs(det) > bound) {
            return det > 0.0 ? 1 : -1;
        }
        return UNCERTAIN;
    }

    /**
     * Exact evaluation of the determinant sign using the same subset dynamic programming as the filter, in
     * {@link BigDecimal} arithmetic without rounding.
     *
     * @param entries exact matrix entries in row-major order.
     * @param n       matrix size.
     * @return exact sign of the determinant.
     */
    private static int exact(final BigDecimal[] entries, final int n) {
        final var size = 1 << n;
        final var values = new BigDecimal[size];
        values[0] = BigDecimal.ONE;
        for (var mask = 1; mask < size; mask++) {
            final var row = Integer.bitCount(mask) - 1;
            final var rowOffset = row * n;
            var det = BigDecimal.ZERO;
            var pos = row;
            var bits = mask;
            while (bits != 0) {
                final var j = Integer.numberOfTrailingZeros(bits);
                bits &= bits - 1;
                final var a = entries[rowOffset + j];
                if (a.signum() != 0) {
                    final var term = a.multiply(values[mask ^ (1 << j)]);
                    det = (pos & 1) == 0 ? det.add(term) : det.subtract(term);
                }
                pos++;
            }
            values[mask] = det;
        }
        return values[size - 1].signum();
    }

    /**
     * Converts the first {@code n * n} entries of a matrix into exact {@link BigDecimal} values.
     *
     * @param m       array holding the matrix entries (assumed finite).
     * @param mOffset position of entry {@code (0, 0)} within {@code m}.
     * @param n       matrix size.
     * @return exact entries.
     */
    @SuppressWarnings("PMD.AvoidDecimalLiteralsInBigDecimalConstructor")
    private static BigDecimal[] toBigDecimal(final double[] m, final int mOffset, final int n) {
        final var count = n * n;
        final var entries = new BigDecimal[count];
        for (var i = 0; i < count; i++) {
            // the double constructor is intended: it yields the exact binary value, unlike BigDecimal.valueOf
            entries[i] = new BigDecimal(m[mOffset + i]);
        }
        return entries;
    }

    /**
     * Builds the exact entries of the in-sphere matrix (rows {@code [p_i, |p_i|^2, 1]} and {@code [q, |q|^2, 1]})
     * from the coordinates, with squared norms computed exactly.
     *
     * @param points coordinates of the {@code d + 1} points, row-major (assumed finite).
     * @param query  coordinates of the query point (assumed finite).
     * @param d      number of dimensions.
     * @return exact row-major entries of the {@code (d + 2) x (d + 2)} matrix.
     */
    @SuppressWarnings("PMD.AvoidDecimalLiteralsInBigDecimalConstructor")
    private static BigDecimal[] liftedEntries(final double[] points, final double[] query, final int d) {
        final var n = d + 2;
        final var entries = new BigDecimal[n * n];
        for (var i = 0; i < n; i++) {
            final var source = i <= d ? points : query;
            final var offset = i <= d ? i * d : 0;
            var squaredNorm = BigDecimal.ZERO;
            for (var j = 0; j < d; j++) {
                // the double constructor is intended: it yields the exact binary value, unlike BigDecimal.valueOf
                final var value = new BigDecimal(source[offset + j]);
                entries[i * n + j] = value;
                squaredNorm = squaredNorm.add(value.multiply(value));
            }
            entries[i * n + d] = squaredNorm;
            entries[i * n + d + 1] = BigDecimal.ONE;
        }
        return entries;
    }

    /**
     * Computes {@code gamma(k) = k u / (1 - k u)}, the classic bound on the relative error accumulated by
     * {@code k} rounded floating-point operations.
     *
     * @param k number of rounded operations.
     * @return error bound.
     */
    private static double gamma(final int k) {
        final var ku = k * UNIT_ROUNDOFF;
        return ku / (1.0 - ku);
    }

    /**
     * Checks the number of dimensions of an orientation test.
     *
     * @param d number of dimensions.
     * @throws IllegalArgumentException if {@code d} is not between 1 and {@code MAX_SIZE - 1}.
     */
    private static void checkOrientDimension(final int d) {
        if (d < 1 || d > MAX_SIZE - 1) {
            throw new IllegalArgumentException("orientation dimension must be between 1 and MAX_SIZE - 1");
        }
    }

    /**
     * Checks the number of dimensions of an in-sphere test.
     *
     * @param d number of dimensions.
     * @throws IllegalArgumentException if {@code d} is not between 1 and {@code MAX_SIZE - 2}.
     */
    private static void checkInSphereDimension(final int d) {
        if (d < 1 || d > MAX_SIZE - 2) {
            throw new IllegalArgumentException("in-sphere dimension must be between 1 and MAX_SIZE - 2");
        }
    }

    /**
     * Validates the arguments of an orientation test.
     *
     * @param points point coordinates.
     * @param d      number of dimensions.
     * @throws IllegalArgumentException if {@code points} is {@code null}, {@code d} is out of range, or
     *                                  {@code points} is too short or contains a NaN or infinite coordinate.
     */
    private static void checkOrientArgs(final double[] points, final int d) {
        if (points == null) {
            throw new IllegalArgumentException("points must not be null");
        }
        checkOrientDimension(d);
        final var pointValues = (d + 1) * d;
        if (points.length < pointValues) {
            throw new IllegalArgumentException("points must have at least (d + 1) * d values");
        }
        checkFinite(points, pointValues);
    }

    /**
     * Validates the arguments of an in-sphere test.
     *
     * @param points point coordinates.
     * @param query  query coordinates.
     * @param d      number of dimensions.
     * @throws IllegalArgumentException if {@code points} or {@code query} is {@code null}, {@code d} is out of
     *                                  range, or either array is too short or contains a NaN or infinite value.
     */
    private static void checkInSphereArgs(final double[] points, final double[] query, final int d) {
        if (points == null || query == null) {
            throw new IllegalArgumentException("points and query must not be null");
        }
        checkInSphereDimension(d);
        final var pointValues = (d + 1) * d;
        if (points.length < pointValues || query.length < d) {
            throw new IllegalArgumentException("points must have (d + 1) * d values and query d values");
        }
        checkFinite(points, pointValues);
        checkFinite(query, d);
    }

    /**
     * Checks that a caller-provided work array is long enough.
     *
     * @param work         work array.
     * @param requiredSize minimum length.
     * @throws IllegalArgumentException if {@code work} is {@code null} or shorter than {@code requiredSize}.
     */
    private static void checkWork(final double[] work, final int requiredSize) {
        if (work == null || work.length < requiredSize) {
            throw new IllegalArgumentException("work array must have at least " + requiredSize + " values");
        }
    }

    /**
     * Validates a matrix size.
     *
     * @param n matrix size.
     * @throws IllegalArgumentException if {@code n} is not between {@link #MIN_SIZE} and {@link #MAX_SIZE}.
     */
    private static void checkSize(final int n) {
        if (n < MIN_SIZE || n > MAX_SIZE) {
            throw new IllegalArgumentException("matrix size must be between " + MIN_SIZE + " and " + MAX_SIZE);
        }
    }

    /**
     * Validates a matrix array and its size.
     *
     * @param m matrix entries.
     * @param n matrix size.
     * @throws IllegalArgumentException if {@code m} is {@code null}, {@code n} is out of range, {@code m} is too
     *                                  short or contains a non-finite value among its first {@code n * n}.
     */
    private static void checkMatrix(final double[] m, final int n) {
        if (m == null) {
            throw new IllegalArgumentException("matrix must not be null");
        }
        checkSize(n);
        if (m.length < n * n) {
            throw new IllegalArgumentException("matrix must have at least n * n values");
        }
        checkFinite(m, n * n);
    }

    /**
     * Validates that the first {@code count} values of an array are finite.
     *
     * @param values values to check.
     * @param count  number of values to check.
     * @throws IllegalArgumentException if any of them is NaN or infinite.
     */
    private static void checkFinite(final double[] values, final int count) {
        for (var i = 0; i < count; i++) {
            if (!Double.isFinite(values[i])) {
                throw new IllegalArgumentException("values must be finite");
            }
        }
    }

    /**
     * Per-thread scratch buffers sized for the largest supported matrix.
     */
    private static final class Scratch {

        /**
         * Buffer used to build matrices from point coordinates.
         */
        private final double[] matrix = new double[MAX_SIZE * MAX_SIZE];

        /**
         * Work buffer for the floating-point filter.
         */
        private final double[] work = new double[2 << MAX_SIZE];
    }
}
