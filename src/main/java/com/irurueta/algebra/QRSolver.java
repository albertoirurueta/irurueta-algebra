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

/**
 * Package-private helper containing the logic shared by {@link QRDecomposer} and {@link EconomyQRDecomposer} when
 * solving linear systems of equations (argument validation and result sizing).
 */
final class QRSolver {

    /**
     * Constructor.
     * Prevents instantiation of this utility class.
     */
    private QRSolver() {
    }

    /**
     * Checks that arguments of a linear system of equations are valid for a QR based solver.
     *
     * @param rows          number of rows of the decomposed input matrix.
     * @param columns       number of columns of the decomposed input matrix.
     * @param rowsB         number of rows of the parameters matrix.
     * @param roundingError rounding error used to determine full rank.
     * @param minError      minimum allowed rounding error.
     * @throws WrongSizeException       if the parameters matrix does not have the same number of rows as the input
     *                                  matrix, or the input matrix has fewer rows than columns.
     * @throws IllegalArgumentException if provided rounding error is lower than the minimum allowed value.
     */
    static void checkSolveArguments(
            final int rows, final int columns, final int rowsB, final double roundingError, final double minError)
            throws WrongSizeException {
        if (rowsB != rows) {
            throw new WrongSizeException();
        }
        if (roundingError < minError) {
            throw new IllegalArgumentException();
        }
        if (rows < columns) {
            throw new WrongSizeException();
        }
    }

    /**
     * Resizes provided result matrix if its size differs from the expected one.
     *
     * @param result  matrix where solution is stored.
     * @param columns expected number of rows (columns of the decomposed input matrix).
     * @param colsB   expected number of columns (columns of the parameters matrix).
     * @throws WrongSizeException if provided sizes are not valid.
     */
    static void resizeResultIfNeeded(final Matrix result, final int columns, final int colsB)
            throws WrongSizeException {
        if (result.getRows() != columns || result.getColumns() != colsB) {
            result.resize(columns, colsB);
        }
    }
}
