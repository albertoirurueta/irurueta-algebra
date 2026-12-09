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
 * Solves linear systems of equations A * x = y where A is a square Toeplitz matrix, that is, a matrix having constant
 * values along each of its diagonals, so that each element only depends on the difference between its row and column:
 * {@code A[i][j] = R[i - j]}.
 * <p>
 * Systems are solved using the Levinson recursion, which solves systems of increasing size 1, 2, ..., N. At each size,
 * the solution and two auxiliary vectors are obtained from the ones of the previous size. The auxiliary vectors are the
 * solutions of the systems whose right-hand sides are the next column and the next row of the Toeplitz matrix.
 * <p>
 * Cost: solving a system of N equations requires {@code O(N^2)} time and {@code O(N)} additional memory, whereas
 * {@link Utils#solve(Matrix, double[], double[])} requires {@code O(N^3)} time and {@code O(N^2)} memory for the
 * expanded matrix.
 * <p>
 * Storage order: matrices are never expanded, only their distinct values are provided:
 * <ul>
 *     <li>For general matrices, {@code 2 * N - 1} values are needed, from the top-right corner of A to its bottom-left
 *     corner, so that {@code r[N - 1 + i - j] = A[i][j]}. This is, the first row of A reversed, followed by its first
 *     column without the repeated top-left element.</li>
 *     <li>For symmetric matrices, only the N values of the first column (or row) of A are needed, so that
 *     {@code r[|i - j|] = A[i][j]}.</li>
 * </ul>
 * <p>
 * Aliasing: the array where the solution is stored can be the same one containing the right-hand side, which is then
 * overwritten. However, it cannot be the array containing the values of the matrix, otherwise the result is
 * unspecified. All other input arrays are not modified. When the right-hand side array is used to store the solution,
 * its values are lost if a {@link SingularMatrixException} is thrown, so a different array must be provided if the
 * system is going to be solved by other means in that case.
 * <p>
 * Limitations: since pivoting would destroy the Toeplitz structure, all the leading principal minors of A (the
 * determinants of its top-left submatrices) must be non-zero, even if A is not singular. Positive definite matrices,
 * such as the autocorrelation matrices found in Wiener filters, and strictly diagonally dominant matrices always
 * fulfill this requirement. Matrices that do not fulfill it but are not singular can be solved using
 * {@link Utils#solve(Matrix, double[], double[])}.
 * <p>
 * Numerical stability: the recursion is accurate for well-conditioned positive definite or strictly diagonally dominant
 * matrices. For other matrices accuracy can be poor if any leading principal minor is close to zero, even if A itself
 * is well-conditioned. Leading principal minors are considered to be zero when they cannot be told apart from rounding
 * errors, and then a {@link SingularMatrixException} is thrown instead of returning a meaningless solution.
 * <p>
 * Values that are {@code NaN} or infinite are not detected, and propagate to the solution.
 * <p>
 * Thread safety: methods are stateless, but the array where the solution is stored must not be shared among threads.
 */
public final class ToeplitzSolver {

    /**
     * Tolerance per accumulated term used to determine whether a denominator of the recursion is zero, relative to
     * the magnitude of the terms being accumulated. It is a few times larger than the rounding error of a term.
     */
    private static final double RELATIVE_TOLERANCE = 16.0 * Math.ulp(1.0);

    /**
     * Error message used when there are no equations to be solved.
     */
    private static final String EMPTY_SYSTEM = "right-hand side must contain at least 1 value";

    /**
     * Error message used when the number of values of a general Toeplitz matrix is not valid.
     */
    private static final String INVALID_GENERAL_LENGTH =
            "a general Toeplitz matrix must contain 2 * N - 1 values, where N is the right-hand side length";

    /**
     * Error message used when the number of values of a symmetric Toeplitz matrix is not valid.
     */
    private static final String INVALID_SYMMETRIC_LENGTH =
            "a symmetric Toeplitz matrix must contain as many values as the right-hand side";

    /**
     * Error message used when the length of the solution is not valid.
     */
    private static final String INVALID_SOLUTION_LENGTH = "solution and right-hand side must have the same length";

    /**
     * Error message used when a leading principal minor is zero.
     */
    private static final String ZERO_LEADING_MINOR =
            "a leading principal minor is zero or almost zero. Levinson recursion cannot be used, although matrix is "
                    + "not necessarily singular";

    /**
     * Constructor to prevent instantiation of this utility class.
     */
    private ToeplitzSolver() {
    }

    /**
     * Solves A * x = y, where A is a general (not necessarily symmetric) square Toeplitz matrix.
     *
     * @param r values of the Toeplitz matrix, where {@code r[N - 1 + i - j] = A[i][j]}. Its length must be exactly
     *          {@code 2 * N - 1}, being N the length of y. Not modified.
     * @param y right-hand side. It must contain at least 1 value. Not modified, unless it is the same array as x.
     * @param x array where the solution is stored. It must have the same length as y, and it can be the same array as
     *          y, but not the same array as r. If it is y, its original values are also lost when a
     *          SingularMatrixException is thrown.
     * @throws WrongSizeException      if y is empty or the length of r or x is not valid. Then, x is not modified.
     * @throws SingularMatrixException if any leading principal minor of A is zero up to rounding errors, which does
     *                                 not necessarily mean that A is singular. Contents of x are then unspecified.
     */
    public static void solve(final double[] r, final double[] y, final double[] x)
            throws WrongSizeException, SingularMatrixException {
        final var n = y.length;
        checkSizes(n, x.length);
        if (r.length != 2L * n - 1L) {
            throw new WrongSizeException(INVALID_GENERAL_LENGTH);
        }

        // position of the main diagonal value
        final var c = n - 1;
        checkDiagonal(r[c]);
        x[0] = y[0] / r[c];
        if (n == 1) {
            return;
        }

        // g and h are the auxiliary vectors obtained from the rows and columns of A, respectively
        final var g = new double[c];
        final var h = new double[c];
        g[0] = r[c - 1] / r[c];
        h[0] = r[c + 1] / r[c];

        for (var s = 1; s < n; s++) {
            // extend the solution from size s to size s + 1
            var d = -r[c];
            var scale = Math.abs(d);
            var xs = -y[s];
            for (var j = 0; j < s; j++) {
                final var term = r[c + s - j] * g[s - 1 - j];
                d += term;
                scale += Math.abs(term);
                xs += r[c + s - j] * x[j];
            }
            checkMinor(d, scale, s + 1);
            xs /= d;
            extendSolution(x, g, s, xs);

            if (s < c) {
                // extend auxiliary vectors from size s to size s + 1
                var gs = -r[c - s - 1];
                var hs = -r[c + s + 1];
                for (var j = 0; j < s; j++) {
                    gs += r[c + j - s] * g[j];
                    hs += r[c + s - j] * h[j];
                }
                extendAuxiliary(g, h, s, gs / d, hs / d);
            }
        }
    }

    /**
     * Solves A * x = y, where A is a general (not necessarily symmetric) square Toeplitz matrix.
     *
     * @param r values of the Toeplitz matrix, where {@code r[N - 1 + i - j] = A[i][j]}. Its length must be exactly
     *          {@code 2 * N - 1}, being N the length of y. Not modified.
     * @param y right-hand side. It must contain at least 1 value. Not modified.
     * @return a new array containing the solution.
     * @throws WrongSizeException      if y is empty or the length of r is not valid.
     * @throws SingularMatrixException if any leading principal minor of A is zero up to rounding errors, which does
     *                                 not necessarily mean that A is singular.
     */
    public static double[] solve(final double[] r, final double[] y)
            throws WrongSizeException, SingularMatrixException {
        final var x = new double[y.length];
        solve(r, y, x);
        return x;
    }

    /**
     * Solves A * x = y, where A is a symmetric Toeplitz matrix. This method requires fewer operations and half of the
     * additional memory of {@link #solve(double[], double[], double[])}.
     *
     * @param r values of the first column of the Toeplitz matrix, where {@code r[|i - j|] = A[i][j]}. It must have the
     *          same length as y. Not modified.
     * @param y right-hand side. It must contain at least 1 value. Not modified, unless it is the same array as x.
     * @param x array where the solution is stored. It must have the same length as y, and it can be the same array as
     *          y, but not the same array as r. If it is y, its original values are also lost when a
     *          SingularMatrixException is thrown.
     * @throws WrongSizeException      if y is empty or the length of r or x is not valid. Then, x is not modified.
     * @throws SingularMatrixException if any leading principal minor of A is zero up to rounding errors, which does
     *                                 not necessarily mean that A is singular. Contents of x are then unspecified.
     */
    public static void solveSymmetric(final double[] r, final double[] y, final double[] x)
            throws WrongSizeException, SingularMatrixException {
        final var n = y.length;
        checkSizes(n, x.length);
        if (r.length != n) {
            throw new WrongSizeException(INVALID_SYMMETRIC_LENGTH);
        }

        checkDiagonal(r[0]);
        x[0] = y[0] / r[0];
        if (n == 1) {
            return;
        }

        // because of symmetry, both auxiliary vectors are equal
        final var g = new double[n - 1];
        g[0] = r[1] / r[0];

        for (var s = 1; s < n; s++) {
            // extend the solution from size s to size s + 1
            var d = -r[0];
            var scale = Math.abs(d);
            var xs = -y[s];
            for (var j = 0; j < s; j++) {
                final var term = r[s - j] * g[s - 1 - j];
                d += term;
                scale += Math.abs(term);
                xs += r[s - j] * x[j];
            }
            checkMinor(d, scale, s + 1);
            xs /= d;
            extendSolution(x, g, s, xs);

            if (s < n - 1) {
                // extend auxiliary vector from size s to size s + 1
                var gs = -r[s + 1];
                for (var j = 0; j < s; j++) {
                    gs += r[s - j] * g[j];
                }
                extendAuxiliary(g, s, gs / d);
            }
        }
    }

    /**
     * Solves A * x = y, where A is a symmetric Toeplitz matrix.
     *
     * @param r values of the first column of the Toeplitz matrix, where {@code r[|i - j|] = A[i][j]}. It must have the
     *          same length as y. Not modified.
     * @param y right-hand side. It must contain at least 1 value. Not modified.
     * @return a new array containing the solution.
     * @throws WrongSizeException      if y is empty or the length of r is not valid.
     * @throws SingularMatrixException if any leading principal minor of A is zero up to rounding errors, which does
     *                                 not necessarily mean that A is singular.
     */
    public static double[] solveSymmetric(final double[] r, final double[] y)
            throws WrongSizeException, SingularMatrixException {
        final var x = new double[y.length];
        solveSymmetric(r, y, x);
        return x;
    }

    /**
     * Extends the solution of the system of size s to the one of size s + 1.
     *
     * @param x  solution to be extended.
     * @param g  auxiliary vector of size s obtained from the rows of the matrix.
     * @param s  current size.
     * @param xs value to be set at position s of the solution.
     */
    private static void extendSolution(final double[] x, final double[] g, final int s, final double xs) {
        for (var j = 0; j < s; j++) {
            x[j] -= xs * g[s - 1 - j];
        }
        x[s] = xs;
    }

    /**
     * Extends both auxiliary vectors from size s to size s + 1, in place. Since each element is updated using the
     * previous value of the opposite element of the other vector, opposite elements are updated simultaneously. For odd
     * sizes, the middle element is its own opposite, and is set twice to the same value.
     *
     * @param g  auxiliary vector obtained from the rows of the matrix.
     * @param h  auxiliary vector obtained from the columns of the matrix.
     * @param s  current size.
     * @param gs value to be set at position s of g.
     * @param hs value to be set at position s of h.
     */
    private static void extendAuxiliary(
            final double[] g, final double[] h, final int s, final double gs, final double hs) {
        for (var j = 0; 2 * j < s; j++) {
            final var k = s - 1 - j;
            final var gj = g[j];
            final var gk = g[k];
            final var hj = h[j];
            final var hk = h[k];
            g[j] = gj - gs * hk;
            g[k] = gk - gs * hj;
            h[j] = hj - hs * gk;
            h[k] = hk - hs * gj;
        }
        g[s] = gs;
        h[s] = hs;
    }

    /**
     * Extends the only auxiliary vector needed for symmetric matrices from size s to size s + 1, in place. Opposite
     * elements are updated simultaneously. For odd sizes, the middle element is its own opposite, and is set twice to
     * the same value.
     *
     * @param g  auxiliary vector.
     * @param s  current size.
     * @param gs value to be set at position s of g.
     */
    private static void extendAuxiliary(final double[] g, final int s, final double gs) {
        for (var j = 0; 2 * j < s; j++) {
            final var k = s - 1 - j;
            final var gj = g[j];
            final var gk = g[k];
            g[j] = gj - gs * gk;
            g[k] = gk - gs * gj;
        }
        g[s] = gs;
    }

    /**
     * Checks lengths of the right-hand side and the solution.
     *
     * @param n              length of the right-hand side.
     * @param solutionLength length of the solution.
     * @throws WrongSizeException if right-hand side is empty or lengths are different.
     */
    private static void checkSizes(final int n, final int solutionLength) throws WrongSizeException {
        if (n < 1) {
            throw new WrongSizeException(EMPTY_SYSTEM);
        }
        if (solutionLength != n) {
            throw new WrongSizeException(INVALID_SOLUTION_LENGTH);
        }
    }

    /**
     * Checks the value on the main diagonal, which is the leading principal minor of size 1.
     *
     * @param value value to be checked.
     * @throws SingularMatrixException if value is zero.
     */
    private static void checkDiagonal(final double value) throws SingularMatrixException {
        if (value == 0.0) {
            throw new SingularMatrixException(ZERO_LEADING_MINOR);
        }
    }

    /**
     * Checks a denominator of the recursion, which is zero when a leading principal minor of the matrix is zero.
     * Because of rounding errors, the computed denominator is usually not exactly zero in that case, so it is compared
     * with the magnitude of the terms that were accumulated to obtain it.
     *
     * @param denominator denominator to be checked.
     * @param scale       sum of absolute values of the accumulated terms. Always larger than zero, since it includes
     *                    the value on the main diagonal.
     * @param terms       number of accumulated terms.
     * @throws SingularMatrixException if denominator is zero up to rounding errors.
     */
    private static void checkMinor(final double denominator, final double scale, final int terms)
            throws SingularMatrixException {
        // the ratio is NaN for NaN or infinite values, which are then propagated to the solution
        if (Math.abs(denominator) / scale <= RELATIVE_TOLERANCE * terms) {
            throw new SingularMatrixException(ZERO_LEADING_MINOR);
        }
    }
}
