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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Helper methods generating random matrices used to test decomposers.
 */
public class DecomposerHelper {

    /**
     * Minimum value of random matrix elements.
     */
    private static final int MIN_VALUE = 1;

    /**
     * Maximum value of random matrix elements.
     */
    private static final int MAX_VALUE = 100;

    /**
     * Minimum value of random elements of symmetric positive definite matrices.
     */
    private static final int MIN_SPD_VALUE = 1;

    /**
     * Maximum value of random elements of symmetric positive definite matrices.
     */
    private static final int MAX_SPD_VALUE = 4;

    /**
     * Minimum number of rows and columns for which linear dependence between rows is checked.
     */
    private static final int MIN_SIZE_TO_CHECK_DEPENDENCE = 2;

    /**
     * Error used to determine whether rows are linearly dependent.
     */
    private static final double ERROR = 1e-8;

    /**
     * Error, relative to the scale of the system, tolerated when checking least squares solutions.
     */
    private static final double LEAST_SQUARES_ERROR = 1e-9;

    /**
     * Generates a random lower triangular matrix having positive diagonal elements, which is the Cholesky factor
     * of a symmetric positive definite matrix.
     *
     * @param rows number of rows and columns of the matrix.
     * @return generated lower triangular matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    public static Matrix getLeftLowerTriangulatorFactor(final int rows) throws WrongSizeException {

        // Symmetric positive definite matrices are square symmetric matrices
        // having all their eigenvalues positive or zero.
        // Cholesky decomposition is unique for symmetric positive definite
        // matrices allowing factorization of A into: A = L * L'
        // where L is a lower triangular matrix and the elements in the diagonal
        // of L are the square root of the eigenvalues, as can be seen from eigen
        // decomposition expression of a symmetric matrix: A = Q * D * Q', where
        // Q is an orthogonal matrix and D is a diagonal matrix containing
        // eigenvalues.
        final var randomizer = new UniformRandomizer();

        // Create random lower triangular matrix ensuring that elements in the
        // diagonal (eigenvalues), are positive to ensure positive definiteness
        final var l = new Matrix(rows, rows);

        for (var j = 0; j < rows; j++) {
            for (var i = 0; i < rows; i++) {
                if (i < j) {
                    l.setElementAt(i, j, 0.0);
                } else if (i == j) {
                    l.setElementAt(i, j, Math.abs(randomizer.nextDouble(MIN_SPD_VALUE, MAX_SPD_VALUE)));
                } else {
                    l.setElementAt(i, j, randomizer.nextDouble(MIN_SPD_VALUE, MAX_SPD_VALUE));
                }
            }
        }
        return l;
    }

    /**
     * Generates a symmetric positive definite matrix from its Cholesky factor.
     *
     * @param l lower triangular factor.
     * @return generated symmetric positive definite matrix (L * L').
     * @throws WrongSizeException if provided matrix is not valid.
     */
    public static Matrix getSymmetricPositiveDefiniteMatrixInstance(final Matrix l) throws WrongSizeException {
        return l.multiplyAndReturnNew(l.transposeAndReturnNew());
    }

    /**
     * Generates a random matrix having two identical rows, which makes it singular.
     *
     * @param rows    number of rows of the matrix (must be at least 2).
     * @param columns number of columns of the matrix.
     * @return generated singular matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    public static Matrix getSingularMatrixInstance(final int rows, final int columns) throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var m = new Matrix(rows, columns);
        final var length = rows * columns;
        final var row1 = randomizer.nextInt(0, rows);
        var row2 = randomizer.nextInt(0, rows);
        while (row2 == row1) {
            row2 = randomizer.nextInt(0, rows);
        }

        // Initialize matrix with 2 ld rows
        for (var i = 0; i < length; i++) {
            m.setElementAtIndex(i, randomizer.nextDouble(MIN_VALUE, MAX_VALUE), false);
        }

        for (var j = 0; j < m.getColumns(); j++) {
            m.setElementAt(row2, j, m.getElementAt(row1, j));
        }

        return m;
    }

    /**
     * Generates a random symmetric matrix.
     *
     * @param rows number of rows and columns of the matrix.
     * @return generated symmetric matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    public static Matrix getSymmetricMatrix(final int rows) throws WrongSizeException {

        // generate random matrix of size rows x rows (the number of columns can
        // be anything indeed)
        final var m = Matrix.createWithUniformRandomValues(rows, rows, MIN_VALUE, MAX_VALUE);

        // create a symmetric matrix by multiplying it with its transpose
        m.multiply(m.transposeAndReturnNew());
        return m;
    }

    /**
     * Generates a random matrix whose rows are linearly independent.
     *
     * @param rows    number of rows of the matrix.
     * @param columns number of columns of the matrix.
     * @return generated non-singular matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    static Matrix getNonSingularMatrixInstance(final int rows, final int columns) throws WrongSizeException {
        final var randomizer = new UniformRandomizer();

        final var m = new Matrix(rows, columns);
        if (rows < MIN_SIZE_TO_CHECK_DEPENDENCE || columns < MIN_SIZE_TO_CHECK_DEPENDENCE) {
            for (var i = 0; i < m.getRows(); i++) {
                for (var j = 0; j < m.getColumns(); j++) {
                    m.setElementAt(i, j, randomizer.nextDouble(MIN_VALUE, MAX_VALUE));
                }
            }
        } else {
            final var rowA = new double[m.getColumns()];
            final var rowB = new double[m.getColumns()];

            for (var i = 0; i < m.getRows(); i++) {
                var ld = false;
                do {
                    for (var j = 0; j < m.getColumns(); j++) {
                        // Assign random values
                        m.setElementAt(i, j, randomizer.nextDouble(MIN_VALUE, MAX_VALUE));
                    }

                    if (i > 0) {
                        // Check that current row is not proportional to previous
                        // This is useful for matrices of size (2, 2)
                        ld = true;
                        for (var j2 = 0; j2 < m.getColumns(); j2++) {
                            if (Math.abs(m.getElementAt(i, 0) * m.getElementAt(i - 1, j2)
                                    - m.getElementAt(i - 1, 0) * m.getElementAt(i, j2)) > ERROR) {
                                ld = false;
                                break;
                            }
                        }
                    }
                    // Check that current row is not LD with any two previous
                    // ones
                    for (var i2 = 0; i2 < i - 1; i2++) {
                        for (var j2 = 0; j2 < m.getColumns(); j2++) {
                            rowA[j2] = m.getElementAt(i2 + 1, 0) * m.getElementAt(i2, j2)
                                    - m.getElementAt(i2, 0) * m.getElementAt(i2 + 1, j2);
                            rowB[j2] = m.getElementAt(i, 0) * m.getElementAt(i2, j2)
                                    - m.getElementAt(i2, 0) * m.getElementAt(i, j2);
                        }

                        // Check whether 2 rows are LD
                        ld = true;
                        for (var j2 = 0; j2 < m.getColumns(); j2++) {
                            if (Math.abs(rowA[j2] * rowB[m.getColumns() - 1]
                                    - rowB[j2] * rowA[m.getColumns() - 1]) > ERROR) {
                                ld = false;
                                break;
                            }
                        }
                    }
                } while (ld);
            }
        }
        return m;
    }

    /**
     * Generates a random orthonormal matrix by scrambling the columns of a scaled identity matrix.
     *
     * @param rows number of rows and columns of the matrix.
     * @return generated orthonormal matrix.
     * @throws WrongSizeException if provided size is not valid.
     */
    static Matrix getOrthonormalMatrix(final int rows) throws WrongSizeException {

        final var m = Matrix.identity(rows, rows);
        final var value = 1.0 / Math.sqrt(rows);
        m.multiplyByScalar(value);

        // now scramble an amount of columns
        final var randomizer = new UniformRandomizer();
        final var column1 = new double[rows];
        final var column2 = new double[rows];

        for (var i = 0; i < rows; i++) {
            final var originColumn = randomizer.nextInt(0, rows);
            final var destinationColumn = randomizer.nextInt(0, rows);
            m.getSubmatrixAsArray(0, originColumn, rows - 1, originColumn, column1);
            m.getSubmatrixAsArray(0, destinationColumn, rows - 1, destinationColumn, column2);

            // now swap columns
            m.setSubmatrix(0, originColumn, rows - 1, originColumn, column2);
            m.setSubmatrix(0, destinationColumn, rows - 1, destinationColumn, column1);
        }

        return m;
    }

    /**
     * Asserts that provided solution is a least squares solution of the linear system of equations a * x = b.
     * In an overdetermined system a * x is not close to b in general, but the residual a * x - b of a least squares
     * solution is always orthogonal to the columns of a, that is: a' * (a * x - b) = 0.
     * The tolerance is relative to the norms of a, x and b, so that it does not depend on how well-conditioned a is.
     *
     * @param a matrix of the system.
     * @param x solution to be checked.
     * @param b right-hand side of the system.
     * @throws WrongSizeException if the sizes of provided matrices do not match.
     */
    static void assertLeastSquaresSolution(final Matrix a, final Matrix x, final Matrix b)
            throws WrongSizeException {
        assertEquals(a.getColumns(), x.getRows());
        assertEquals(b.getColumns(), x.getColumns());

        final var residual = a.multiplyAndReturnNew(x).subtractAndReturnNew(b);
        final var projection = a.transposeAndReturnNew().multiplyAndReturnNew(residual);

        final var normA = Utils.normF(a);
        final var scale = normA * (normA * Utils.normF(x) + Utils.normF(b));

        assertTrue(Utils.normF(projection) <= LEAST_SQUARES_ERROR * scale,
                "Residual is not orthogonal to the columns of the system matrix");
    }
}
