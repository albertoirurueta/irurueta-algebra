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

/**
 * Allocation-free LU based determinant and linear system solver operating directly on caller-provided
 * {@code double[]} workspaces.
 * <p>
 * This class is intended for hot paths (e.g. geometric predicates) where small determinants and linear systems must
 * be computed millions of times without generating garbage. It uses the same Doolittle LU algorithm with partial
 * pivoting as {@link LUDecomposer}, so results agree with {@link Utils#det(Matrix)} and
 * {@link Utils#solve(Matrix, double[], double[])} up to rounding.
 * <p>
 * Storage order: matrices are stored in <b>column-major</b> order, so element (i, j) of an n x n matrix is located at
 * {@code a[i + j * n]}. This is the same order used by {@link Matrix#getBuffer()}.
 * <p>
 * Capacity rule: buffers may be larger than needed. Only the first {@code n * n} entries of matrix buffers and the
 * first {@code n} entries of pivot and right-hand side buffers are read or written, so the same workspaces can be
 * reused for any size {@code n <= capacity}.
 * <p>
 * Overwritten buffers: all methods overwrite the matrix buffer with its LU factors (L is unit lower triangular and
 * stored below the diagonal, U is upper triangular and stored on and above the diagonal). Solve methods also
 * overwrite the right-hand side buffer with the solution.
 * <p>
 * Singular matrices: determinant methods return {@code 0.0} (or sign {@code 0}) and never throw for singularity,
 * whereas solve methods throw {@link SingularMatrixException}. After such a failure the contents of the matrix and
 * right-hand side buffers are unspecified.
 * <p>
 * Allocation: no method allocates on any non-exceptional path. Exceptions are only allocated on failing paths.
 * <p>
 * Thread safety: methods are stateless, but they are not safe when several threads share the same buffers. This
 * includes the pivot buffer passed to {@link #luSolveInPlace(double[], int, int[], double[])}, which is used as
 * scratch space during the call (and restored on return), so a decomposed {@code lu}/{@code pivot} pair must not be
 * used by concurrent solves.
 */
public final class InPlaceLU {

    /**
     * Error message used when matrix size is not positive.
     */
    private static final String INVALID_SIZE = "n must be at least 1";

    /**
     * Error message used when matrix buffer is too small.
     */
    private static final String MATRIX_TOO_SHORT = "matrix buffer length must be at least n * n";

    /**
     * Error message used when pivot buffer is too small.
     */
    private static final String PIVOT_TOO_SHORT = "pivot buffer length must be at least n";

    /**
     * Error message used when right-hand side buffer is too small.
     */
    private static final String RHS_TOO_SHORT = "right-hand side buffer length must be at least n";

    /**
     * Error message used when pivot buffer does not contain a valid permutation.
     */
    private static final String INVALID_PIVOT = "pivot buffer must contain the permutation computed by decompose";

    /**
     * Error message used when tolerance is negative or NaN.
     */
    private static final String INVALID_TOLERANCE = "relative tolerance must be greater or equal than zero";

    /**
     * Constructor to prevent instantiation of this utility class.
     */
    private InPlaceLU() {
    }

    /**
     * Computes the LU decomposition with partial pivoting of an n x n column-major matrix, in place.
     * On return, {@code a} contains L (unit lower triangular, below the diagonal) and U (upper triangular, including
     * the diagonal), and {@code pivot[0..n-1]} contains the row permutation (original row index placed at each
     * row). A zero pivot does not abort the factorization.
     *
     * @param a     column-major matrix buffer (element (i, j) at {@code a[i + j * n]}), length at least n * n.
     *              Overwritten with L and U.
     * @param n     matrix size (rows and columns).
     * @param pivot buffer where row permutation is stored, length at least n.
     * @return permutation sign, either +1 or -1.
     * @throws IllegalArgumentException if n is lower than 1 or any buffer is too short.
     */
    public static int decompose(final double[] a, final int n, final int[] pivot) {
        checkMatrix(a, n);
        checkPivot(pivot, n);
        return factor(a, n, pivot);
    }

    /**
     * Computes the determinant of an n x n column-major matrix in place, using the provided pivot workspace.
     * Matrix buffer is overwritten with its LU factors.
     *
     * @param a     column-major matrix buffer, length at least n * n. Overwritten.
     * @param n     matrix size.
     * @param pivot buffer used as workspace for the permutation, length at least n.
     * @return determinant, exactly 0.0 if the matrix is singular (a zero pivot was found).
     * @throws IllegalArgumentException if n is lower than 1 or any buffer is too short.
     */
    public static double detInPlace(final double[] a, final int n, final int[] pivot) {
        checkMatrix(a, n);
        checkPivot(pivot, n);
        return determinant(a, n, factor(a, n, pivot));
    }

    /**
     * Computes the determinant of an n x n column-major matrix in place. Only the sign of the row swaps is tracked,
     * so no workspace other than the matrix buffer is needed. Matrix buffer is overwritten with its LU factors.
     *
     * @param a column-major matrix buffer, length at least n * n. Overwritten.
     * @param n matrix size.
     * @return determinant, exactly 0.0 if the matrix is singular (a zero pivot was found).
     * @throws IllegalArgumentException if n is lower than 1 or the buffer is too short.
     */
    public static double detInPlace(final double[] a, final int n) {
        checkMatrix(a, n);
        return determinant(a, n, factor(a, n, null));
    }

    /**
     * Computes the sign of the determinant of an n x n column-major matrix in place.
     * The sign is computed from the signs of the diagonal of U (not from the product), so it cannot overflow or
     * underflow. Matrix buffer is overwritten with its LU factors.
     *
     * @param a                 column-major matrix buffer, length at least n * n. Overwritten.
     * @param n                 matrix size.
     * @param relativeTolerance the matrix is considered singular (sign 0) when
     *                          {@code min|u_ii| <= relativeTolerance * max|u_ii|}. A value of 0.0 only detects
     *                          exact zero pivots. Must be greater or equal than zero and not NaN.
     * @return -1, 0 or +1. Also returns 0 when the factorization yields NaN diagonal elements (e.g. the matrix
     * contains NaN or infinite values), since the sign is then undefined.
     * @throws IllegalArgumentException if n is lower than 1, the buffer is too short or the tolerance is negative
     *                                  or NaN.
     */
    public static int signOfDeterminant(final double[] a, final int n, final double relativeTolerance) {
        checkMatrix(a, n);
        if (!(relativeTolerance >= 0.0)) {
            throw new IllegalArgumentException(INVALID_TOLERANCE);
        }

        var sign = factor(a, n, null);
        var min = Double.POSITIVE_INFINITY;
        var max = 0.0;
        for (var i = 0; i < n; i++) {
            final var d = a[i + i * n];
            final var abs = Math.abs(d);
            min = Math.min(min, abs);
            max = Math.max(max, abs);
            if (d < 0.0) {
                sign = -sign;
            }
        }
        // negated comparison so that NaN values (undefined sign) are reported as 0
        return !(min > relativeTolerance * max) ? 0 : sign;
    }

    /**
     * Solves A * x = b from an already decomposed matrix (see {@link #decompose(double[], int, int[])}),
     * overwriting b with x. It can be called repeatedly for several right-hand sides.
     *
     * @param lu    LU factors in column-major order, length at least n * n. Not modified.
     * @param n     matrix size.
     * @param pivot permutation computed by decompose, length at least n. It must be exactly the permutation of
     *              {@code 0..n-1} produced by {@link #decompose(double[], int, int[])}. It is used as scratch space
     *              during the call and restored on return, hence it must not be shared with concurrent calls.
     * @param b     right-hand side, length at least n. Overwritten with the solution.
     * @throws SingularMatrixException  if U has a zero diagonal element. Contents of b are then unspecified.
     * @throws IllegalArgumentException if n is lower than 1, any buffer is too short or pivot is not a valid
     *                                  permutation of {@code 0..n-1} (pivot is then restored, but contents of b
     *                                  are unspecified).
     */
    public static void luSolveInPlace(final double[] lu, final int n, final int[] pivot, final double[] b)
            throws SingularMatrixException {
        checkMatrix(lu, n);
        checkPivot(pivot, n);
        checkRhs(b, n);

        for (var i = 0; i < n; i++) {
            if (lu[i + i * n] == 0.0) {
                throw new SingularMatrixException();
            }
        }

        permute(pivot, n, b);

        // forward substitution with unit lower triangular L
        for (var k = 0; k < n; k++) {
            final var bk = b[k];
            for (var i = k + 1; i < n; i++) {
                b[i] -= bk * lu[i + k * n];
            }
        }
        // back substitution with U
        for (var k = n - 1; k >= 0; k--) {
            b[k] /= lu[k + k * n];
            final var bk = b[k];
            for (var i = 0; i < k; i++) {
                b[i] -= bk * lu[i + k * n];
            }
        }
    }

    /**
     * Solves A * x = b for an n x n column-major matrix in place: decomposes a and then solves.
     * Both a and b are overwritten; b holds x on success.
     *
     * @param a     column-major matrix buffer, length at least n * n. Overwritten with its LU factors.
     * @param n     matrix size.
     * @param pivot workspace for the row permutation, length at least n.
     * @param b     right-hand side, length at least n. Overwritten with the solution.
     * @throws SingularMatrixException  if the matrix is singular. Contents of a and b are then unspecified.
     * @throws IllegalArgumentException if n is lower than 1 or any buffer is too short.
     */
    public static void solveInPlace(final double[] a, final int n, final int[] pivot, final double[] b)
            throws SingularMatrixException {
        checkMatrix(a, n);
        checkPivot(pivot, n);
        checkRhs(b, n);
        factor(a, n, pivot);
        luSolveInPlace(a, n, pivot, b);
    }

    /**
     * Applies permutation in place so that b'[i] = b[pivot[i]], following cycles. Visited entries of pivot are
     * temporarily stored complemented and restored before returning, also when pivot is found not to be a valid
     * permutation.
     *
     * @param pivot row permutation.
     * @param n     size.
     * @param b     vector to be permuted.
     * @throws IllegalArgumentException if pivot is not a valid permutation of {@code 0..n-1}.
     */
    private static void permute(final int[] pivot, final int n, final double[] b) {
        for (var i = 0; i < n; i++) {
            if (pivot[i] < 0 || pivot[i] >= n) {
                throw new IllegalArgumentException(INVALID_PIVOT);
            }
        }
        for (var start = 0; start < n; start++) {
            if (pivot[start] < 0) {
                continue;
            }
            final var tmp = b[start];
            var j = start;
            while (true) {
                final var k = pivot[j];
                if (k < 0) {
                    // already visited entry reached again (repeated value): not a permutation
                    restorePivot(pivot, n);
                    throw new IllegalArgumentException(INVALID_PIVOT);
                }
                pivot[j] = ~k;
                if (k == start) {
                    b[j] = tmp;
                    break;
                }
                b[j] = b[k];
                j = k;
            }
        }
        restorePivot(pivot, n);
    }

    /**
     * Restores pivot entries that were complemented while permuting.
     *
     * @param pivot row permutation.
     * @param n     size.
     */
    private static void restorePivot(final int[] pivot, final int n) {
        for (var i = 0; i < n; i++) {
            if (pivot[i] < 0) {
                pivot[i] = ~pivot[i];
            }
        }
    }

    /**
     * Computes the determinant from factored matrix.
     *
     * @param a    LU factors.
     * @param n    size.
     * @param sign permutation sign.
     * @return determinant.
     */
    private static double determinant(final double[] a, final int n, final int sign) {
        var det = (double) sign;
        for (var i = 0; i < n; i++) {
            final var d = a[i + i * n];
            if (d == 0.0) {
                return 0.0;
            }
            det *= d;
        }
        return det;
    }

    /**
     * Doolittle LU factorization with partial pivoting on a column-major buffer.
     *
     * @param a     matrix buffer.
     * @param n     size.
     * @param pivot permutation buffer, or null to track only the permutation sign.
     * @return permutation sign.
     */
    private static int factor(final double[] a, final int n, final int[] pivot) {
        if (pivot != null) {
            for (var i = 0; i < n; i++) {
                pivot[i] = i;
            }
        }
        var sign = 1;
        for (var k = 0; k < n; k++) {
            final var kn = k * n;
            var p = k;
            for (var i = k + 1; i < n; i++) {
                if (Math.abs(a[i + kn]) > Math.abs(a[p + kn])) {
                    p = i;
                }
            }
            if (p != k) {
                for (var j = 0; j < n; j++) {
                    final var jn = j * n;
                    final var t = a[p + jn];
                    a[p + jn] = a[k + jn];
                    a[k + jn] = t;
                }
                if (pivot != null) {
                    final var t = pivot[p];
                    pivot[p] = pivot[k];
                    pivot[k] = t;
                }
                sign = -sign;
            }
            final var akk = a[k + kn];
            if (akk != 0.0) {
                for (var i = k + 1; i < n; i++) {
                    a[i + kn] /= akk;
                }
                for (var j = k + 1; j < n; j++) {
                    final var jn = j * n;
                    final var akj = a[k + jn];
                    for (var i = k + 1; i < n; i++) {
                        a[i + jn] -= a[i + kn] * akj;
                    }
                }
            }
        }
        return sign;
    }

    /**
     * Checks matrix size and buffer.
     *
     * @param a matrix buffer.
     * @param n size.
     */
    private static void checkMatrix(final double[] a, final int n) {
        if (n < 1) {
            throw new IllegalArgumentException(INVALID_SIZE);
        }
        if (a.length < (long) n * n) {
            throw new IllegalArgumentException(MATRIX_TOO_SHORT);
        }
    }

    /**
     * Checks pivot buffer.
     *
     * @param pivot pivot buffer.
     * @param n     size.
     */
    private static void checkPivot(final int[] pivot, final int n) {
        if (pivot.length < n) {
            throw new IllegalArgumentException(PIVOT_TOO_SHORT);
        }
    }

    /**
     * Checks right-hand side buffer.
     *
     * @param b right-hand side buffer.
     * @param n size.
     */
    private static void checkRhs(final double[] b, final int n) {
        if (b.length < n) {
            throw new IllegalArgumentException(RHS_TOO_SHORT);
        }
    }
}
