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

import com.irurueta.SerializationHelper;
import com.irurueta.statistics.UniformRandomizer;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.security.SecureRandom;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests for {@link Matrix}.
 */
class MatrixTest {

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
     * Extra rows and columns added to random sizes so that a submatrix region always fits inside the matrix.
     */
    private static final int SUBMATRIX_MARGIN = 2;

    /**
     * Minimum value of random matrix elements.
     */
    private static final double MIN_RANDOM_VALUE = 0.0;

    /**
     * Maximum value of random matrix elements.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Number of repetitions of statistical tests.
     */
    private static final int TIMES = 10000;

    /**
     * Mean of Gaussian random values.
     */
    private static final double MEAN = 5;

    /**
     * Standard deviation of Gaussian random values.
     */
    private static final double STANDARD_DEVIATION = 100.0;

    /**
     * Absolute error tolerated when comparing values.
     */
    private static final double ABSOLUTE_ERROR = 1e-9;

    /**
     * Relative error tolerated when comparing statistical estimations.
     */
    private static final double RELATIVE_ERROR = 0.1;

    /**
     * One half, used to compute averages and the mean of a uniform distribution.
     */
    private static final double HALF = 0.5;

    /**
     * Divisor of the variance of a uniform distribution, which is (max - min)^2 / 12.
     */
    private static final double UNIFORM_VARIANCE_DIVISOR = 12.0;

    /**
     * Number of columns of a single row matrix that is not square.
     */
    private static final int NON_SQUARE_COLUMNS = 2;

    /**
     * Number of rows of the left operand of the known matrix product.
     */
    private static final int PRODUCT_ROWS1 = 4;

    /**
     * Number of columns of the left operand of the known matrix product.
     */
    private static final int PRODUCT_COLUMNS1 = 3;

    /**
     * Number of rows of the right operand of the known matrix product.
     */
    private static final int PRODUCT_ROWS2 = 3;

    /**
     * Number of columns of the right operand of the known matrix product.
     */
    private static final int PRODUCT_COLUMNS2 = 2;

    /**
     * Values, in row order, of the left operand of the known matrix product.
     */
    private static final double[] PRODUCT_LEFT_VALUES = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            6.0, 5.0, 4.0,
            3.0, 2.0, 1.0
    };

    /**
     * Values, in row order, of the right operand of the known matrix product.
     */
    private static final double[] PRODUCT_RIGHT_VALUES = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};

    /**
     * Expected values, in row order, of the known matrix product.
     */
    private static final double[] PRODUCT_EXPECTED_VALUES = {22.0, 28.0, 49.0, 64.0, 41.0, 56.0, 14.0, 20.0};

    /**
     * Number of rows and columns of the operands of the known Kronecker product.
     */
    private static final int KRONECKER_SIZE = 2;

    /**
     * Number of rows and columns of the result of the known Kronecker product.
     */
    private static final int KRONECKER_RESULT_SIZE = 4;

    /**
     * Values, in column order, of the left operand of the known Kronecker product.
     */
    private static final double[] KRONECKER_LEFT_VALUES = {1, 3, 2, 1};

    /**
     * Values, in column order, of the right operand of the known Kronecker product.
     */
    private static final double[] KRONECKER_RIGHT_VALUES = {0, 2, 3, 1};

    /**
     * Expected values, in column order, of the known Kronecker product.
     */
    private static final double[] KRONECKER_EXPECTED_VALUES = {
            0, 2, 0, 6,
            3, 1, 9, 3,
            0, 4, 0, 2,
            6, 2, 3, 1
    };

    /**
     * Number of rows and columns of the square matrices used by the error handling tests.
     */
    private static final int SQUARE_SIZE = 3;

    /**
     * Checks that the constructor creates a matrix with the requested number of rows and columns.
     */
    @Test
    void constructor_whenValidSize_setsRowsAndColumns() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        assertNotNull(m);
        assertEquals(rows, m.getRows());
        assertEquals(columns, m.getColumns());
    }

    /**
     * Checks that the constructor rejects a matrix with zero rows and columns.
     */
    @Test
    void constructor_whenZeroSize_throwsWrongSizeException() throws WrongSizeException {
        assertThrows(WrongSizeException.class, () -> new Matrix(0, 0));
    }

    /**
     * Checks that the copy constructor creates a matrix with the same size and contents as the original one.
     */
    @Test
    void constructor_whenCopyingMatrix_copiesSizeAndContents() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        assertNotNull(m1);
        assertEquals(rows, m1.getRows());
        assertEquals(columns, m1.getColumns());

        randomizer.fill(m1.getBuffer(), MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m2 = new Matrix(m1);

        // check
        assertEquals(rows, m2.getRows());
        assertEquals(columns, m2.getColumns());
        assertArrayEquals(m1.getBuffer(), m2.getBuffer(), 0.0);
    }

    /**
     * Checks that values set at each position are returned by the element getter.
     */
    @Test
    void setElementAt_whenRandomValues_getElementAtReturnsSameValues() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;

        // initialize matrix and array to random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                tmp[i][j] = value;
                m.setElementAt(i, j, value);
            }
        }

        // check that matrix contains same values in array
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = tmp[i][j];
                assertEquals(value, m.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that the index of each position corresponds to column order and addresses the stored value.
     */
    @Test
    void getIndex_whenValidPosition_returnsColumnOrderIndex() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;

        // initialize matrix and array to random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                tmp[i][j] = value;
                m.setElementAt(i, j, value);
            }
        }

        // check that matrix contains same values in array and that it
        // corresponds to computed index
        int index;
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                index = j * rows + i;
                assertEquals(index, m.getIndex(i, j));
                value = tmp[i][j];
                assertEquals(value, m.getElementAt(i, j), 0.0);
                assertEquals(value, m.getElementAtIndex(index), 0.0);
            }
        }
    }

    /**
     * Checks that values set by linear index, using column and row order, are returned by the matching getters.
     */
    @Test
    void setElementAtIndex_whenColumnAndRowOrder_getElementAtIndexReturnsSameValues() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * columns;
        int index;

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);

        final var tmp = new double[length];
        double value;

        // initialize matrix and array to random value using column order
        for (var i = 0; i < length; i++) {
            value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            tmp[i] = value;
            m1.setElementAtIndex(i, value, true);
            m2.setElementAtIndex(i, value);
        }

        // check that matrices have the same values contained in array using
        // column order
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                index = j * rows + i;
                value = tmp[index];
                assertEquals(value, m1.getElementAt(i, j), 0.0);
                assertEquals(value, m1.getElementAtIndex(index), 0.0);
                assertEquals(value, m1.getElementAtIndex(index, true), 0.0);

                assertEquals(value, m2.getElementAt(i, j), 0.0);
                assertEquals(value, m2.getElementAtIndex(index), 0.0);
                assertEquals(value, m2.getElementAtIndex(index, true), 0.0);
            }
        }

        // initialize matrix m1 and array to random values using row order
        for (var i = 0; i < length; i++) {
            value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            tmp[i] = value;
            m1.setElementAtIndex(i, value, false);
        }

        // checks that matrix contains same values in array using row order
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                index = i * columns + j;
                value = tmp[index];
                assertEquals(value, m1.getElementAt(i, j), 0.0);
                assertEquals(value, m1.getElementAtIndex(index, false), 0.0);
            }
        }
    }

    /**
     * Checks that a clone has the same size and contents as the original matrix.
     */
    @Test
    void clone_whenFilled_returnsCopyWithSameContents() throws WrongSizeException, CloneNotSupportedException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // instantiate matrix and fill with random values
        final var m1 = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // clone matrix
        final var m2 = m1.clone();

        // check correctness
        assertEquals(rows, m2.getRows());
        assertEquals(columns, m2.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(m1.getElementAt(i, j), m2.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that copying to a matrix of a different size resizes it and copies all the values.
     */
    @Test
    void copyTo_whenDifferentSize_resizesOutputAndCopiesContents() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // instantiate matrix and fill with random values
        final var m = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // instantiate destination matrix
        final var destination = new Matrix(1, 1);
        assertEquals(1, destination.getRows());
        assertEquals(1, destination.getColumns());

        // copy to destination
        m.copyTo(destination);

        // check correctness
        assertEquals(rows, destination.getRows());
        assertEquals(columns, destination.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(destination.getElementAt(i, j), m.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that copying to a null matrix throws a null pointer exception.
     */
    @Test
    void copyTo_whenNullOutput_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m.copyTo(null));
    }

    /**
     * Checks that copying from a matrix of a different size resizes the instance and copies all the values.
     */
    @Test
    void copyFrom_whenDifferentSize_resizesInstanceAndCopiesContents() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var source = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                source.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // instantiate destination matrix
        final var destination = new Matrix(1, 1);
        assertEquals(1, destination.getRows());
        assertEquals(1, destination.getColumns());

        // copy from source
        destination.copyFrom(source);

        // check correctness
        assertEquals(destination.getRows(), rows);
        assertEquals(destination.getColumns(), columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(destination.getElementAt(i, j), source.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that copying from a null matrix throws a null pointer exception.
     */
    @Test
    void copyFrom_whenNullInput_throwsNullPointerException() throws WrongSizeException {
        final var destination = new Matrix(1, 1);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> destination.copyFrom(null));
    }

    /**
     * Checks that adding two matrices of the same size returns a new matrix containing their sum.
     */
    @Test
    void addAndReturnNew_whenSameSize_returnsSumInNewMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = m1.addAndReturnNew(m2);

        // check correctness
        assertEquals(rows, m3.getRows());
        assertEquals(columns, m3.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals( m1.getElementAt(i, j) + m2.getElementAt(i, j), m3.getElementAt(i, j),
                        ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that adding a matrix of a different size throws a wrong size exception.
     */
    @Test
    void addAndReturnNew_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.addAndReturnNew(wrong));
    }

    /**
     * Checks that adding a null matrix throws a null pointer exception.
     */
    @Test
    void addAndReturnNew_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.addAndReturnNew(null));
    }

    /**
     * Checks that adding a matrix of the same size updates both the provided result and this instance with the sum.
     */
    @Test
    void add_whenSameSize_updatesInstanceAndResult() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m1.setElementAt(i, j, value);
                tmp[i][j] = value;
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = new Matrix(rows, columns);
        m1.add(m2, m3);
        m1.add(m2);

        // check correctness
        assertEquals(rows, m1.getRows());
        assertEquals(columns, m1.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals( tmp[i][j] + m2.getElementAt(i, j), m1.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }

        assertEquals(m1, m3);
    }

    /**
     * Checks that adding a matrix of a different size throws a wrong size exception.
     */
    @Test
    void add_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.add(wrong));
    }

    /**
     * Checks that adding a null matrix throws a null pointer exception.
     */
    @Test
    void add_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.add(null));
    }

    /**
     * Checks that subtracting two matrices of the same size returns a new matrix containing their difference.
     */
    @Test
    void subtractAndReturnNew_whenSameSize_returnsDifferenceInNewMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = m1.subtractAndReturnNew(m2);

        // check correctness
        assertEquals(rows, m3.getRows());
        assertEquals(columns, m3.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals( m1.getElementAt(i, j) - m2.getElementAt(i, j), m3.getElementAt(i, j),
                        ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that subtracting a matrix of a different size throws a wrong size exception.
     */
    @Test
    void subtractAndReturnNew_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.subtractAndReturnNew(wrong));
    }

    /**
     * Checks that subtracting a null matrix throws a null pointer exception.
     */
    @Test
    void subtractAndReturnNew_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.subtractAndReturnNew(null));
    }

    /**
     * Checks that subtracting a matrix of the same size updates both the provided result and this instance with the
     * difference.
     */
    @Test
    void subtract_whenSameSize_updatesInstanceAndResult() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m1.setElementAt(i, j, value);
                tmp[i][j] = value;
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = new Matrix(rows, columns);
        m1.subtract(m2, m3);
        m1.subtract(m2);

        // check correctness
        assertEquals(rows, m1.getRows());
        assertEquals(columns, m1.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals( tmp[i][j] - m2.getElementAt(i, j), m1.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
        assertEquals(m1, m3);
    }

    /**
     * Checks that subtracting a matrix of a different size throws a wrong size exception.
     */
    @Test
    void subtract_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.subtract(wrong));
    }

    /**
     * Checks that subtracting a null matrix throws a null pointer exception.
     */
    @Test
    void subtract_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.subtract(null));
    }

    /**
     * Checks that multiplying two matrices with compatible sizes returns a new matrix containing the known product.
     */
    @Test
    void multiplyAndReturnNew_whenCompatibleSizes_returnsProductInNewMatrix() throws WrongSizeException {
        final var m1 = new Matrix(PRODUCT_ROWS1, PRODUCT_COLUMNS1);
        final var m2 = new Matrix(PRODUCT_ROWS2, PRODUCT_COLUMNS2);

        // fill m1 and m2 with predefined values
        m1.fromArray(PRODUCT_LEFT_VALUES, false);
        m2.fromArray(PRODUCT_RIGHT_VALUES, false);

        // make matrix product
        final var result = m1.multiplyAndReturnNew(m2);

        // we know result for provided set of matrices m1 and m2, check it is
        // correct
        assertEquals(PRODUCT_ROWS1, result.getRows());
        assertEquals(PRODUCT_COLUMNS2, result.getColumns());

        assertArrayEquals(PRODUCT_EXPECTED_VALUES, result.toArray(false), ABSOLUTE_ERROR);
    }

    /**
     * Checks that multiplying matrices with incompatible sizes throws a wrong size exception.
     */
    @Test
    void multiplyAndReturnNew_whenIncompatibleSizes_throwsWrongSizeException() throws WrongSizeException {
        final var m3 = new Matrix(PRODUCT_COLUMNS1, PRODUCT_ROWS1);
        final var m4 = new Matrix(PRODUCT_COLUMNS2, PRODUCT_ROWS2);

        assertThrows(WrongSizeException.class, () -> m3.multiplyAndReturnNew(m4));
    }

    /**
     * Checks that multiplying by a null matrix throws a null pointer exception.
     */
    @Test
    void multiplyAndReturnNew_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var m3 = new Matrix(PRODUCT_COLUMNS1, PRODUCT_ROWS1);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m3.multiplyAndReturnNew(null));
    }

    /**
     * Checks that multiplying this matrix by a compatible one resizes it and stores the known product.
     */
    @Test
    void multiply_whenCompatibleSizes_updatesInstanceWithProduct() throws WrongSizeException {
        final var m1 = new Matrix(PRODUCT_ROWS1, PRODUCT_COLUMNS1);
        final var m2 = new Matrix(PRODUCT_ROWS2, PRODUCT_COLUMNS2);

        // fill m1 and m2 with predefined values
        m1.fromArray(PRODUCT_LEFT_VALUES, false);
        m2.fromArray(PRODUCT_RIGHT_VALUES, false);

        // make matrix product
        m1.multiply(m2);

        // we know result for provided set of matrices m1 and m2, check it is
        // correct
        assertEquals(PRODUCT_ROWS1, m1.getRows());
        assertEquals(PRODUCT_COLUMNS2, m1.getColumns());

        assertArrayEquals(PRODUCT_EXPECTED_VALUES, m1.toArray(false), ABSOLUTE_ERROR);
    }

    /**
     * Checks that multiplying by a matrix with an incompatible size throws a wrong size exception.
     */
    @Test
    void multiply_whenIncompatibleSizes_throwsWrongSizeException() throws WrongSizeException {
        final var m3 = new Matrix(PRODUCT_COLUMNS1, PRODUCT_ROWS1);
        final var m4 = new Matrix(PRODUCT_COLUMNS2, PRODUCT_ROWS2);

        assertThrows(WrongSizeException.class, () -> m3.multiply(m4));
    }

    /**
     * Checks that multiplying by a null matrix throws a null pointer exception.
     */
    @Test
    void multiply_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var m3 = new Matrix(PRODUCT_COLUMNS1, PRODUCT_ROWS1);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m3.multiply(null));
    }

    /**
     * Checks that the Kronecker product of two square matrices is returned as a new matrix with the known values.
     */
    @Test
    void multiplyKroneckerAndReturnNew_whenSquareMatrices_returnsKroneckerProduct() throws WrongSizeException {
        final var m1 = new Matrix(KRONECKER_SIZE, KRONECKER_SIZE);
        final var m2 = new Matrix(KRONECKER_SIZE, KRONECKER_SIZE);

        m1.setSubmatrix(0, 0, 1, 1, KRONECKER_LEFT_VALUES);
        m2.setSubmatrix(0, 0, 1, 1, KRONECKER_RIGHT_VALUES);

        final var m3 = m1.multiplyKroneckerAndReturnNew(m2);

        // check correctness
        assertEquals(KRONECKER_RESULT_SIZE, m3.getRows());
        assertEquals(KRONECKER_RESULT_SIZE, m3.getColumns());

        final var m3b = new Matrix(KRONECKER_RESULT_SIZE, KRONECKER_RESULT_SIZE);
        m3b.setSubmatrix(0, 0, KRONECKER_RESULT_SIZE - 1, KRONECKER_RESULT_SIZE - 1, KRONECKER_EXPECTED_VALUES);

        assertEquals(m3b, m3);
    }

    /**
     * Checks that the Kronecker product updates both the provided result and this instance with the known values.
     */
    @Test
    void multiplyKronecker_whenSquareMatrices_updatesInstanceAndResult() throws WrongSizeException {
        final var m1 = new Matrix(KRONECKER_SIZE, KRONECKER_SIZE);
        final var m2 = new Matrix(KRONECKER_SIZE, KRONECKER_SIZE);

        m1.setSubmatrix(0, 0, 1, 1, KRONECKER_LEFT_VALUES);
        m2.setSubmatrix(0, 0, 1, 1, KRONECKER_RIGHT_VALUES);

        final var m3 = new Matrix(KRONECKER_SIZE, KRONECKER_SIZE);
        m1.multiplyKronecker(m2, m3);
        m1.multiplyKronecker(m2);

        // check correctness
        assertEquals(KRONECKER_RESULT_SIZE, m3.getRows());
        assertEquals(KRONECKER_RESULT_SIZE, m3.getColumns());

        assertEquals(KRONECKER_RESULT_SIZE, m1.getRows());
        assertEquals(KRONECKER_RESULT_SIZE, m1.getColumns());

        final var m3b = new Matrix(KRONECKER_RESULT_SIZE, KRONECKER_RESULT_SIZE);
        m3b.setSubmatrix(0, 0, KRONECKER_RESULT_SIZE - 1, KRONECKER_RESULT_SIZE - 1, KRONECKER_EXPECTED_VALUES);

        assertEquals(m3b, m1);
        assertEquals(m3b, m3);
    }

    /**
     * Checks that multiplying by a scalar returns a new matrix whose values are scaled.
     */
    @Test
    void multiplyByScalarAndReturnNew_whenScalar_returnsScaledCopy() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        // fill matrix
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var result = m.multiplyByScalarAndReturnNew(scalar);

        // check correctness
        assertEquals(result.getRows(), rows);
        assertEquals(result.getColumns(), columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(m.getElementAt(i, j) * scalar, result.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that multiplying by a scalar scales every value of this matrix.
     */
    @Test
    void multiplyByScalar_whenScalar_scalesAllValues() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;
        // fill matrix
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                tmp[i][j] = value;
            }
        }

        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        m.multiplyByScalar(scalar);

        // check correctness
        assertEquals(m.getRows(), rows);
        assertEquals(m.getColumns(), columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(tmp[i][j] * scalar, m.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that a matrix is equal to itself and to another matrix with the same contents.
     */
    @Test
    void equals_whenSameContents_returnsTrue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var equal = new Matrix(rows, columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                equal.setElementAt(i, j, value);
            }
        }

        assertEquals(m, m);
        assertEquals(m, equal);
    }

    /**
     * Checks that a matrix is not equal to matrices with a different size or contents, to other types or to null.
     */
    @Test
    void equals_whenDifferentSizeContentsOrType_returnsFalse() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var equal = new Matrix(rows, columns);
        final var different1 = new Matrix(rows + 1, columns + 1);
        final var different2 = new Matrix(rows, columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                equal.setElementAt(i, j, value);
                different1.setElementAt(i, j, value);
                different2.setElementAt(i, j, value + 1.0);
            }
        }

        final var different3 = new Object();

        assertFalse(m.equals(different1));
        assertFalse(m.equals(different2));
        assertNotEquals(different3, m);
        assertFalse(m.equals(null));
    }

    /**
     * Checks equality with a threshold for same contents, different size, different contents and null.
     */
    @Test
    void equals_whenThreshold_comparesContentsWithTolerance() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var equal = new Matrix(rows, columns);
        final var different1 = new Matrix(rows + 1, columns + 1);
        final var different2 = new Matrix(rows, columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                equal.setElementAt(i, j, value);
                different1.setElementAt(i, j, value);
                different2.setElementAt(i, j, value + 1.0);
            }
        }

        assertTrue(m.equals(m, ABSOLUTE_ERROR), "A matrix must be equal to itself");
        assertTrue(m.equals(equal, ABSOLUTE_ERROR), "Matrices with the same contents must be equal");
        assertFalse(m.equals(different1, ABSOLUTE_ERROR));
        assertFalse(m.equals(different2, ABSOLUTE_ERROR));
        assertFalse(m.equals(null, ABSOLUTE_ERROR));
    }

    /**
     * Checks that matrices with the same contents have the same hash code.
     */
    @Test
    void hashCode_whenSameContents_returnsSameHashCode() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var equal = new Matrix(rows, columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                equal.setElementAt(i, j, value);
            }
        }

        assertEquals(equal.hashCode(), m.hashCode());
    }

    /**
     * Checks that the element by element product of two matrices of the same size is returned as a new matrix.
     */
    @Test
    void elementByElementProductAndReturnNew_whenSameSize_returnsProductInNewMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);

        // fill matrices
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = m1.elementByElementProductAndReturnNew(m2);

        // check correctness
        assertEquals(rows, m3.getRows());
        assertEquals(columns, m3.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(m1.getElementAt(i, j) * m2.getElementAt(i, j), m3.getElementAt(i, j),
                        ABSOLUTE_ERROR);
            }
        }
    }

    /**
     * Checks that the element by element product with a matrix of a different size throws a wrong size exception.
     */
    @Test
    void elementByElementProductAndReturnNew_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.elementByElementProductAndReturnNew(wrong));
    }

    /**
     * Checks that the element by element product with a null matrix throws a null pointer exception.
     */
    @Test
    void elementByElementProductAndReturnNew_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.elementByElementProductAndReturnNew(null));
    }

    /**
     * Checks that the element by element product updates both the provided result and this instance.
     */
    @Test
    void elementByElementProduct_whenSameSize_updatesInstanceAndResult() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m1 = new Matrix(rows, columns);
        final var m2 = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;

        // fill matrices
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m1.setElementAt(i, j, value);
                tmp[i][j] = value;
                m2.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m3 = new Matrix(rows, columns);
        m1.elementByElementProduct(m2, m3);
        m1.elementByElementProduct(m2);

        // check correctness
        assertEquals(rows, m1.getRows());
        assertEquals(columns, m1.getColumns());
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(tmp[i][j] * m2.getElementAt(i, j), m1.getElementAt(i, j), ABSOLUTE_ERROR);
            }
        }
        assertEquals(m3, m1);
    }

    /**
     * Checks that the element by element product with a matrix of a different size throws a wrong size exception.
     */
    @Test
    void elementByElementProduct_whenDifferentSize_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        final var wrong = new Matrix(rows + 1, columns + 1);

        assertThrows(WrongSizeException.class, () -> m1.elementByElementProduct(wrong));
    }

    /**
     * Checks that the element by element product with a null matrix throws a null pointer exception.
     */
    @Test
    void elementByElementProduct_whenNullMatrix_throwsNullPointerException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);

        //noinspection DataFlowIssue
        assertThrows(NullPointerException.class, () -> m1.elementByElementProduct(null));
    }

    /**
     * Checks that the transposed copy has swapped dimensions and the transposed values.
     */
    @Test
    void transposeAndReturnNew_whenFilled_returnsTransposedCopy() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m1 = new Matrix(rows, columns);
        // fill matrix
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var m2 = m1.transposeAndReturnNew();

        // check correctness
        assertEquals(columns, m2.getRows());
        assertEquals(rows, m2.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(m2.getElementAt(j, i), m1.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that transposing updates both the provided result and this instance.
     */
    @Test
    void transpose_whenFilled_transposesInstanceAndResult() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var tmp = new double[rows][columns];
        double value;

        // fill matrix
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                tmp[i][j] = value;
            }
        }

        final var m2 = new Matrix(rows, columns);
        m.transpose(m2);
        m.transpose();

        // check correctness
        assertEquals(columns, m.getRows());
        assertEquals(rows, m.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(m.getElementAt(j, i), tmp[i][j], 0.0);
            }
        }

        assertEquals(m, m2);
    }

    /**
     * Checks that every element is set to the provided value.
     */
    @Test
    void initialize_whenValue_setsAllElementsToValue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        // fill with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // pick an init value
        final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        m.initialize(value);

        // check correctness
        assertEquals(rows, m.getRows());
        assertEquals(columns, m.getColumns());

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                assertEquals(value, m.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that resizing changes the number of rows and columns.
     */
    @Test
    void resize_whenValidSize_changesSize() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows1 = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var rows2 = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns1 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows1, columns1);
        assertEquals(rows1, m.getRows());
        assertEquals(columns1, m.getColumns());

        // reset to new size
        m.resize(rows2, columns2);

        // check correctness
        assertEquals(rows2, m.getRows());
        assertEquals(columns2, m.getColumns());
    }

    /**
     * Checks that resizing to zero rows or columns throws a wrong size exception.
     */
    @Test
    void resize_whenZeroRowsOrColumns_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);

        assertThrows(WrongSizeException.class, () -> m.resize(0, columns));
        assertThrows(WrongSizeException.class, () -> m.resize(rows, 0));
        assertThrows(WrongSizeException.class, () -> m.resize(0, 0));
    }

    /**
     * Checks that resetting resizes the matrix and sets every element to the initial value.
     */
    @Test
    void reset_whenValidSize_resizesAndInitializesAllElements() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows1 = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var rows2 = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns1 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var columns2 = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows2, columns2);

        final var initValue = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        // reset to new size and value
        m.reset(rows1, columns1, initValue);

        // check correctness
        assertEquals(rows1, m.getRows());
        assertEquals(columns1, m.getColumns());

        for (var j = 0; j < columns1; j++) {
            for (var i = 0; i < rows1; i++) {
                assertEquals(initValue, m.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that resetting to zero rows or columns throws a wrong size exception.
     */
    @Test
    void reset_whenZeroRowsOrColumns_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var initValue = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        assertThrows(WrongSizeException.class, () -> m.reset(0, columns, initValue));
        assertThrows(WrongSizeException.class, () -> m.reset(rows, 0, initValue));
        assertThrows(WrongSizeException.class, () -> m.reset(0, 0, initValue));
    }

    /**
     * Checks that converting to an array, with and without a provided array, uses the default order.
     */
    @Test
    void toArray_whenDefaultOrder_returnsValuesInDefaultOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var array = new double[rows * columns];
        double value;
        var counter = 0;

        // fill matrix
        if (Matrix.DEFAULT_USE_COLUMN_ORDER) {
            // use column order
            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                    m.setElementAt(i, j, value);
                    array[counter] = value;
                    counter++;
                }
            }
        }

        final var array2 = m.toArray();
        final var array3 = new double[array.length];
        m.toArray(array3);

        // check correctness
        for (var i = 0; i < rows * columns; i++) {
            assertEquals(array2[i], array[i], 0.0);
            assertEquals(array3[i], array[i], 0.0);
        }
    }

    /**
     * Checks that converting to an array with column order returns the values column by column.
     */
    @Test
    void toArray_whenColumnOrder_returnsValuesInColumnOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var array = new double[rows * columns];
        double value;
        var counter = 0;

        // fill with column order
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                array[counter] = value;
                counter++;
            }
        }

        final var array2 = m.toArray(true);
        final var array3 = new double[array.length];
        m.toArray(array3, true);

        // check correctness
        for (var i = 0; i < rows * columns; i++) {
            assertEquals(array2[i], array[i], 0.0);
            assertEquals(array3[i], array[i], 0.0);
        }
    }

    /**
     * Checks that converting to an array with row order returns the values row by row.
     */
    @Test
    void toArray_whenRowOrder_returnsValuesInRowOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = new Matrix(rows, columns);
        final var array = new double[rows * columns];
        double value;
        var counter = 0;

        // fill with row order
        for (var i = 0; i < rows; i++) {
            for (var j = 0; j < columns; j++) {
                value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
                m.setElementAt(i, j, value);
                array[counter] = value;
                counter++;
            }
        }

        final var array2 = m.toArray(false);
        final var array3 = new double[array.length];
        m.toArray(array3, false);

        // check correctness
        for (var i = 0; i < rows * columns; i++) {
            assertEquals(array2[i], array[i], 0.0);
            assertEquals(array3[i], array[i], 0.0);
        }
    }

    /**
     * Checks that the extracted submatrix has the expected size and values.
     */
    @Test
    void getSubmatrix_whenValidCorners_returnsSubmatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        // fill matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var submatrix = m.getSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn);

        // check correctness
        assertEquals(bottomRightRow - topLeftRow + 1, submatrix.getRows());
        assertEquals(bottomRightColumn - topLeftColumn + 1, submatrix.getColumns());

        for (var j = 0; j < submatrix.getColumns(); j++) {
            for (var i = 0; i < submatrix.getRows(); i++) {
                assertEquals(m.getElementAt(i + topLeftRow, j + topLeftColumn),
                        submatrix.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that corners outside the matrix or in the wrong order throw an illegal argument exception.
     */
    @Test
    void getSubmatrix_whenInvalidCorners_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow + 1, topLeftColumn, topLeftRow, topLeftColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow, topLeftColumn + 1, topLeftRow, topLeftColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrix(topLeftRow + 1, topLeftColumn + 1, topLeftRow, topLeftColumn));
    }

    /**
     * Checks that the extracted submatrix array follows the default order.
     */
    @Test
    void getSubmatrixAsArray_whenDefaultOrder_returnsValuesInDefaultOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        // fill matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var array = m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn);
        assertEquals((bottomRightRow - topLeftRow + 1) * (bottomRightColumn - topLeftColumn + 1),
                array.length);
        var counter = 0;

        if (Matrix.DEFAULT_USE_COLUMN_ORDER) {
            // column order
            for (var j = 0; j < (bottomRightColumn - topLeftColumn + 1); j++) {
                for (var i = 0; i < (bottomRightRow - topLeftRow + 1); i++) {
                    assertEquals(m.getElementAt(i + topLeftRow, j + topLeftColumn), array[counter],
                            0.0);
                    counter++;
                }
            }
        }
    }

    /**
     * Checks that corners outside the matrix or in the wrong order throw an illegal argument exception.
     */
    @Test
    void getSubmatrixAsArray_whenInvalidCorners_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(rows, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, columns, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, rows, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, columns));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn, topLeftRow, topLeftColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn + 1, topLeftRow, topLeftColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn + 1, topLeftRow, topLeftColumn));
    }

    /**
     * Checks that the extracted submatrix array follows column order.
     */
    @Test
    void getSubmatrixAsArray_whenColumnOrder_returnsValuesInColumnOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        // fill matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var array = m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn,
                true);
        assertEquals((bottomRightRow - topLeftRow + 1) * (bottomRightColumn - topLeftColumn + 1),
                array.length);
        var counter = 0;

        // column order
        for (var j = 0; j < (bottomRightColumn - topLeftColumn + 1); j++) {
            for (var i = 0; i < (bottomRightRow - topLeftRow + 1); i++) {
                assertEquals(m.getElementAt(i + topLeftRow, j + topLeftColumn), array[counter], 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that corners outside the matrix or in the wrong order throw an illegal argument exception.
     */
    @Test
    void getSubmatrixAsArray_whenInvalidCornersAndColumnOrder_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(rows, topLeftColumn, bottomRightRow, bottomRightColumn, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, columns, bottomRightRow, bottomRightColumn, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, rows, bottomRightColumn, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, columns, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn, topLeftRow, topLeftColumn, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn + 1, topLeftRow, topLeftColumn, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn + 1, topLeftRow, topLeftColumn, true));
    }

    /**
     * Checks that the extracted submatrix array follows row order.
     */
    @Test
    void getSubmatrixAsArray_whenRowOrder_returnsValuesInRowOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        // fill matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var array = m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn,
                false);
        assertEquals( (bottomRightRow - topLeftRow + 1) * (bottomRightColumn - topLeftColumn + 1),
                array.length);
        var counter = 0;

        // row order
        for (var i = 0; i < (bottomRightRow - topLeftRow + 1); i++) {
            for (var j = 0; j < (bottomRightColumn - topLeftColumn + 1); j++) {
                assertEquals(m.getElementAt(i + topLeftRow, j + topLeftColumn), array[counter], 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that corners outside the matrix or in the wrong order throw an illegal argument exception.
     */
    @Test
    void getSubmatrixAsArray_whenInvalidCornersAndRowOrder_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(rows, topLeftColumn, bottomRightRow, bottomRightColumn, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, columns, bottomRightRow, bottomRightColumn, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, rows, bottomRightColumn, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn, bottomRightRow, columns, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn, topLeftRow, topLeftColumn, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow, topLeftColumn + 1, topLeftRow, topLeftColumn, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.getSubmatrixAsArray(topLeftRow + 1, topLeftColumn + 1, topLeftRow, topLeftColumn, false));
    }

    /**
     * Checks that a submatrix is copied into the region defined by the corners.
     */
    @Test
    void setSubmatrix_whenSubmatrix_setsValuesInRegion() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var submatrix = new Matrix(submatrixRows, submatrixColumns);

        // fill sub-matrix with random values
        for (var j = 0; j < submatrixColumns; j++) {
            for (var i = 0; i < submatrixRows; i++) {
                submatrix.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix);

        // check correctness
        for (var j = 0; j < submatrixColumns; j++) {
            for (var i = 0; i < submatrixRows; i++) {
                assertEquals(submatrix.getElementAt(i, j),
                        m.getElementAt(i + topLeftRow, j + topLeftColumn), 0.0);
            }
        }
    }

    /**
     * Checks that invalid corners or a submatrix of the wrong size throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenInvalidCornersOrSubmatrixSize_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        final var submatrix = new Matrix(region.submatrixRows(), region.submatrixColumns());

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, submatrix));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, submatrix));

        final var wrong = new Matrix(region.submatrixRows() + 1, region.submatrixColumns());
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong));

        final var wrong2 = new Matrix(region.submatrixRows(), region.submatrixColumns() + 1);
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong2));

        final var wrong3 = new Matrix(region.submatrixRows() + 1, region.submatrixColumns() + 1);
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong3));
    }

    /**
     * Checks that the region of a source matrix defined by its own corners is copied into the region of this matrix.
     */
    @Test
    void setSubmatrix_whenSubmatrixCorners_setsValuesInRegion() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        final var submatrix = new Matrix(rows, columns);

        // fill sub-matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                submatrix.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix, topLeftRow,
                topLeftColumn, bottomRightRow, bottomRightColumn);

        // check correctness
        for (var j = topLeftColumn; j <= bottomRightColumn; j++) {
            for (var i = topLeftRow; i < bottomRightRow; i++) {
                assertEquals(submatrix.getElementAt(i, j), m.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that invalid destination corners, invalid source corners or oversized source regions throw an illegal
     * argument exception.
     */
    @Test
    void setSubmatrix_whenInvalidCornersOrSourceCorners_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var m = new Matrix(rows, columns);

        final var submatrix = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix, topLeftRow,
                        topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, submatrix, topLeftRow,
                        topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, submatrix, topLeftRow,
                        topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, submatrix, topLeftRow,
                        topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        -topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix, rows,
                        topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, columns, bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, rows, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, submatrix,
                        topLeftRow, topLeftColumn, bottomRightRow, columns));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, m, topLeftRow,
                        topLeftColumn, bottomRightRow + 1, bottomRightColumn));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, m, topLeftRow,
                        topLeftColumn, bottomRightRow, bottomRightColumn + 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, m, topLeftRow,
                        topLeftColumn, bottomRightRow + 1, bottomRightColumn + 1));
    }

    /**
     * Checks that only the elements inside the region are set to the provided value.
     */
    @Test
    void setSubmatrix_whenValue_setsValueInRegion() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var value = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, columns);

        // fil matrix with random values
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m.setElementAt(i, j, value + 1.0);
            }
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, value);

        // check correctness
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i >= topLeftRow && i <= bottomRightRow && j >= topLeftColumn && j <= bottomRightColumn) {
                    assertEquals(value, m.getElementAt(i, j), 0.0);
                } else {
                    assertEquals(value + 1.0, m.getElementAt(i, j), 0.0);
                }
            }
        }
    }

    /**
     * Checks that invalid corners throw an illegal argument exception when setting a value.
     */
    @Test
    void setSubmatrix_whenValueAndInvalidCorners_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var value = new UniformRandomizer().nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, value));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, value));
    }

    /**
     * Checks that an array is copied into the region following the default order.
     */
    @Test
    void setSubmatrix_whenArray_setsValuesInDefaultOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array);
        var counter = 0;

        // check correctness
        if (Matrix.DEFAULT_USE_COLUMN_ORDER) {
            // column order
            for (var j = 0; j < submatrixColumns; j++) {
                for (var i = 0; i < submatrixRows; i++) {
                    assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn),
                            0.0);
                    counter++;
                }
            }
        }
    }

    /**
     * Checks that invalid corners or an array with the wrong length throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayInvalidCornersOrLength_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array));

        final var wrong = new double[length + 1];
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong));
    }

    /**
     * Checks that an array is copied into the region following column order.
     */
    @Test
    void setSubmatrix_whenArrayAndColumnOrder_setsValuesInColumnOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, true);
        var counter = 0;

        // check correctness with column order
        for (var j = 0; j < submatrixColumns; j++) {
            for (var i = 0; i < submatrixRows; i++) {
                assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn), 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that invalid corners or an array with the wrong length throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayInvalidCornersOrLengthAndColumnOrder_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array, true));

        final var wrong = new double[length + 1];
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong, true));
    }

    /**
     * Checks that an array is copied into the region following row order.
     */
    @Test
    void setSubmatrix_whenArrayAndRowOrder_setsValuesInRowOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, false);
        var counter = 0;

        // check correctness with row order
        for (var i = 0; i < submatrixRows; i++) {
            for (var j = 0; j < submatrixColumns; j++) {
                assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn), 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that invalid corners or an array with the wrong length throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayInvalidCornersOrLengthAndRowOrder_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array, false));

        final var wrong = new double[length + 1];
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, wrong, false));
    }

    /**
     * Checks that a range of an array is copied into the region following the default order.
     */
    @Test
    void setSubmatrix_whenArrayRange_setsValuesInDefaultOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var offset = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length + offset];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i + offset] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow,
                bottomRightColumn, array, offset, offset + length - 1);
        var counter = offset;

        // check correctness
        if (Matrix.DEFAULT_USE_COLUMN_ORDER) {
            // column order
            for (var j = 0; j < submatrixColumns; j++) {
                for (var i = 0; i < submatrixRows; i++) {
                    assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn),
                            0.0);
                    counter++;
                }
            }
        }
    }

    /**
     * Checks that invalid corners or an array range ending out of the region throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayRangeInvalidCornersOrEnd_throwsIllegalArgumentException() throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var offset = new UniformRandomizer().nextInt(MIN_ROWS, MAX_ROWS);
        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length + offset];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array, offset,
                        offset + length - 1));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length));
    }

    /**
     * Checks that a range of an array is copied into the region following column order.
     */
    @Test
    void setSubmatrix_whenArrayRangeAndColumnOrder_setsValuesInColumnOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var offset = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length + offset];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i + offset] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow,
                bottomRightColumn, array, offset, offset + length - 1, true);
        var counter = offset;

        // check correctness with column order
        for (var j = 0; j < submatrixColumns; j++) {
            for (var i = 0; i < submatrixRows; i++) {
                assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn), 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that invalid corners or an array range ending out of the region throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayRangeInvalidCornersOrEndAndColumnOrder_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var offset = new UniformRandomizer().nextInt(MIN_ROWS, MAX_ROWS);
        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length + offset];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array, offset,
                        offset + length - 1, true));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length, true));
    }

    /**
     * Checks that a range of an array is copied into the region following row order.
     */
    @Test
    void setSubmatrix_whenArrayRangeAndRowOrder_setsValuesInRowOrder() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
        final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

        final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
        final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

        final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
        final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

        final var offset = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var m = new Matrix(rows, columns);

        final var submatrixRows = bottomRightRow - topLeftRow + 1;
        final var submatrixColumns = bottomRightColumn - topLeftColumn + 1;
        final var length = submatrixRows * submatrixColumns;
        final var array = new double[length + offset];

        // fill array with random values
        for (var i = 0; i < length; i++) {
            array[i + offset] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        // set sub-matrix
        m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array,
                offset, offset + length - 1, false);
        var counter = offset;

        // check correctness with row order
        for (var i = 0; i < submatrixRows; i++) {
            for (var j = 0; j < submatrixColumns; j++) {
                assertEquals(array[counter], m.getElementAt(i + topLeftRow, j + topLeftColumn), 0.0);
                counter++;
            }
        }
    }

    /**
     * Checks that invalid corners or an array range ending out of the region throw an illegal argument exception.
     */
    @Test
    void setSubmatrix_whenArrayRangeInvalidCornersOrEndAndRowOrder_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var region = Region.random();
        final var rows = region.rows();
        final var columns = region.columns();
        final var topLeftRow = region.topLeftRow();
        final var topLeftColumn = region.topLeftColumn();
        final var bottomRightRow = region.bottomRightRow();
        final var bottomRightColumn = region.bottomRightColumn();

        final var offset = new UniformRandomizer().nextInt(MIN_ROWS, MAX_ROWS);
        final var length = region.submatrixRows() * region.submatrixColumns();
        final var array = new double[length + offset];

        final var m = new Matrix(rows, columns);

        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(-topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(rows, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, -topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, columns, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, -bottomRightRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, rows, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, -bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, columns, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(bottomRightRow + 1, topLeftColumn, topLeftRow, bottomRightColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, bottomRightColumn + 1, bottomRightRow, topLeftColumn, array, offset,
                        offset + length - 1, false));
        assertThrows(IllegalArgumentException.class,
                () -> m.setSubmatrix(topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn, array, offset,
                        offset + length, false));
    }

    /**
     * Checks that the identity matrix has ones in its diagonal and zeros elsewhere.
     */
    @Test
    void identity_whenValidSize_returnsIdentityMatrix() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        final var m = Matrix.identity(rows, columns);

        // check correctness
        assertEquals(m.getRows(), rows);
        assertEquals(m.getColumns(), columns);

        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                if (i == j) {
                    assertEquals(1.0, m.getElementAt(i, j), 0.0);
                } else {
                    assertEquals(0.0, m.getElementAt(i, j), 0.0);
                }
            }
        }
    }

    /**
     * Checks that creating an identity matrix with zero rows or columns throws a wrong size exception.
     */
    @Test
    void identity_whenZeroRowsOrColumns_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        assertThrows(WrongSizeException.class, () -> Matrix.identity(0, columns));
        assertThrows(WrongSizeException.class, () -> Matrix.identity(rows, 0));
        assertThrows(WrongSizeException.class, () -> Matrix.identity(0, 0));
    }

    /**
     * Checks that filled values are within the range and have the mean and variance of a uniform distribution.
     */
    @Test
    void fillWithUniformRandomValues_whenRange_fillsWithUniformDistribution() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        Matrix m;
        double value;
        var sum = 0.0;
        var sqrSum = 0.0;
        for (var k = 0; k < TIMES; k++) {
            m = new Matrix(rows, columns);
            Matrix.fillWithUniformRandomValues(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE, m);

            // check correctness
            assertEquals(m.getRows(), rows);
            assertEquals(m.getColumns(), columns);

            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = m.getElementAt(i, j);

                    assertTrue(value >= MIN_RANDOM_VALUE);
                    assertTrue(value <= MAX_RANDOM_VALUE);

                    sum += value;
                    sqrSum += value * value;
                }
            }
        }

        final var numSamples = rows * columns * TIMES;
        final var estimatedMeanValue = sum / (double) (numSamples);
        final var estimatedVariance = (sqrSum - (double) numSamples *
                estimatedMeanValue * estimatedMeanValue) / ((double) numSamples - 1.0);

        // mean and variance of uniform distribution
        final var meanValue = HALF * (MIN_RANDOM_VALUE + MAX_RANDOM_VALUE);
        final var variance = (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE) * (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE)
                / UNIFORM_VARIANCE_DIVISOR;

        // check correctness of results
        assertEquals(estimatedMeanValue, meanValue, estimatedMeanValue * RELATIVE_ERROR);
        assertEquals(estimatedVariance, variance, estimatedVariance * RELATIVE_ERROR);
    }

    /**
     * Checks that created values are within the range and have the mean and variance of a uniform distribution.
     */
    @Test
    void createWithUniformRandomValues_whenRange_createsWithUniformDistribution() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        Matrix m;
        double value;
        var sum = 0.0;
        var sqrSum = 0.0;
        for (var k = 0; k < TIMES; k++) {
            m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            // check correctness
            assertEquals(rows, m.getRows());
            assertEquals(columns, m.getColumns());

            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = m.getElementAt(i, j);

                    assertTrue(value >= MIN_RANDOM_VALUE);
                    assertTrue(value <= MAX_RANDOM_VALUE);

                    sum += value;
                    sqrSum += value * value;
                }
            }
        }

        final var numSamples = rows * columns * TIMES;
        final var estimatedMeanValue = sum / (double) (numSamples);
        final var estimatedVariance = (sqrSum - (double) numSamples *
                estimatedMeanValue * estimatedMeanValue) / ((double) numSamples - 1.0);

        // mean and variance of uniform distribution
        final var meanValue = HALF * (MIN_RANDOM_VALUE + MAX_RANDOM_VALUE);
        final var variance = (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE) * (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE)
                / UNIFORM_VARIANCE_DIVISOR;

        // check correctness of results
        assertEquals(estimatedMeanValue, meanValue, estimatedMeanValue * RELATIVE_ERROR);
        assertEquals(estimatedVariance, variance, estimatedVariance * RELATIVE_ERROR);
    }

    /**
     * Checks that creating a matrix with zero rows or columns throws a wrong size exception.
     */
    @Test
    void createWithUniformRandomValues_whenZeroRowsOrColumns_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        assertThrows(WrongSizeException.class,
                () -> Matrix.createWithUniformRandomValues(0, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
        assertThrows(WrongSizeException.class,
                () -> Matrix.createWithUniformRandomValues(rows, 0, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
    }

    /**
     * Checks that creating a matrix with a minimum value greater than the maximum one throws an illegal argument
     * exception.
     */
    @Test
    void createWithUniformRandomValues_whenMinimumGreaterThanMaximum_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        assertThrows(IllegalArgumentException.class,
                () -> Matrix.createWithUniformRandomValues(rows, columns, MAX_RANDOM_VALUE, MIN_RANDOM_VALUE));
    }

    /**
     * Checks that values created using a provided random generator are within the range and have the mean and
     * variance of a uniform distribution.
     */
    @Test
    void createWithUniformRandomValues_whenRandomProvided_createsWithUniformDistribution() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        Matrix m;
        double value;
        var sum = 0.0;
        var sqrSum = 0.0;
        for (var k = 0; k < TIMES; k++) {
            m = Matrix.createWithUniformRandomValues(rows, columns, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE,
                    new SecureRandom());
            // check correctness
            assertEquals(rows, m.getRows());
            assertEquals(columns, m.getColumns());

            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = m.getElementAt(i, j);

                    assertTrue(value >= MIN_RANDOM_VALUE);
                    assertTrue(value <= MAX_RANDOM_VALUE);

                    sum += value;
                    sqrSum += value * value;
                }
            }
        }

        final var numSamples = rows * columns * TIMES;
        final var estimatedMeanValue = sum / (double) (numSamples);
        final var estimatedVariance = (sqrSum - (double) numSamples * estimatedMeanValue * estimatedMeanValue)
                / ((double) numSamples - 1.0);

        // mean and variance of uniform distribution
        final var meanValue = HALF * (MIN_RANDOM_VALUE + MAX_RANDOM_VALUE);
        final var variance = (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE) * (MAX_RANDOM_VALUE - MIN_RANDOM_VALUE)
                / UNIFORM_VARIANCE_DIVISOR;

        // check correctness of results
        assertEquals(estimatedMeanValue, meanValue, estimatedMeanValue * RELATIVE_ERROR);
        assertEquals(estimatedVariance, variance, estimatedVariance * RELATIVE_ERROR);
    }

    /**
     * Checks that filled values have the mean and standard deviation of a Gaussian distribution.
     */
    @Test
    void fillWithGaussianRandomValues_whenMeanAndStandardDeviation_fillsWithGaussianDistribution()
            throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        Matrix m;
        double value;
        var mean = 0.0;
        var sqrSum = 0.0;
        final var numSamples = rows * columns * TIMES;
        for (var k = 0; k < TIMES; k++) {
            m = new Matrix(rows, columns);
            Matrix.fillWithGaussianRandomValues(MEAN, STANDARD_DEVIATION, m);

            // check correctness
            assertEquals(rows, m.getRows());
            assertEquals(columns, m.getColumns());

            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = m.getElementAt(i, j);

                    mean += value / (double) numSamples;
                    sqrSum += value * value / (double) numSamples;
                }
            }
        }

        final var standardDeviation = Math.sqrt(sqrSum - mean);

        // check correctness of results
        assertEquals(MEAN, mean, mean * RELATIVE_ERROR);
        assertEquals(STANDARD_DEVIATION, standardDeviation, standardDeviation * RELATIVE_ERROR);
    }

    /**
     * Checks that created values have the mean and standard deviation of a Gaussian distribution.
     */
    @Test
    void createWithGaussianRandomValues_whenMeanAndStandardDeviation_createsWithGaussianDistribution()
            throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        Matrix m;
        double value;
        var mean = 0.0;
        var sqrSum = 0.0;
        final var numSamples = rows * columns * TIMES;
        for (var k = 0; k < TIMES; k++) {
            m = Matrix.createWithGaussianRandomValues(rows, columns, MEAN, STANDARD_DEVIATION);
            // check correctness
            assertEquals(rows, m.getRows());
            assertEquals(columns, m.getColumns());

            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++) {
                    value = m.getElementAt(i, j);

                    mean += value / (double) numSamples;
                    sqrSum += value * value / (double) numSamples;
                }
            }
        }

        final var standardDeviation = Math.sqrt(sqrSum - mean);

        // check correctness of results
        assertEquals(MEAN, mean, mean * RELATIVE_ERROR);
        assertEquals(STANDARD_DEVIATION, standardDeviation, standardDeviation * RELATIVE_ERROR);
    }

    /**
     * Checks that creating a matrix with zero rows or columns throws a wrong size exception.
     */
    @Test
    void createWithGaussianRandomValues_whenZeroRowsOrColumns_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        assertThrows(WrongSizeException.class,
                () -> Matrix.createWithGaussianRandomValues(0, columns, MEAN, STANDARD_DEVIATION));
        assertThrows(WrongSizeException.class,
                () -> Matrix.createWithGaussianRandomValues(rows, 0, MEAN, STANDARD_DEVIATION));
    }

    /**
     * Checks that creating a matrix with a negative standard deviation throws an illegal argument exception.
     */
    @Test
    void createWithGaussianRandomValues_whenNegativeStandardDeviation_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        assertThrows(IllegalArgumentException.class,
                () -> Matrix.createWithGaussianRandomValues(rows, columns, MEAN, -STANDARD_DEVIATION));
    }

    /**
     * Checks that the matrix has the array in its diagonal and zeros elsewhere.
     */
    @Test
    void diagonal_whenArray_returnsDiagonalMatrix() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

        final var diagonal = new double[length];

        // fill diagonal with random values
        for (var i = 0; i < length; i++) {
            diagonal[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        }

        final var m = Matrix.diagonal(diagonal);

        // check correctness
        assertEquals(length, m.getRows());
        assertEquals(length, m.getColumns());

        for (var j = 0; j < length; j++) {
            for (var i = 0; i < length; i++) {
                if (i == j) {
                    assertEquals(diagonal[i], m.getElementAt(i, j), 0.0);
                } else {
                    assertEquals(0.0, m.getElementAt(i, j), 0.0);
                }
            }
        }
    }

    /**
     * Checks that creating a diagonal matrix from an empty array throws an IllegalArgumentException.
     */
    @Test
    void diagonal_whenEmptyArray_throwsIllegalArgumentException() {
        final var empty = new double[0];

        assertThrows(IllegalArgumentException.class, () -> Matrix.diagonal(empty));
    }

    /**
     * Checks that a matrix created from an array has a single column for default and column order, and a single row
     * for row order.
     */
    @Test
    void newFromArray_whenDefaultColumnAndRowOrder_returnsColumnOrRowMatrix() {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var cols = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * cols;

        final var array = new double[length];
        randomizer.fill(array, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        // use default column order
        var m = Matrix.newFromArray(array);
        var array2 = m.toArray();

        // check correctness
        assertEquals(length, m.getRows());
        assertEquals(1, m.getColumns());
        assertArrayEquals(array2, array, 0.0);

        // use column order
        m = Matrix.newFromArray(array, true);
        array2 = m.toArray(true);

        // check correctness
        assertEquals(length, m.getRows());
        assertEquals(1, m.getColumns());
        assertArrayEquals(array2, array, 0.0);

        // use row order
        m = Matrix.newFromArray(array, false);
        array2 = m.toArray(false);

        // check correctness
        assertEquals(1, m.getRows());
        assertEquals(length, m.getColumns());
        assertArrayEquals(array2, array, 0.0);
    }

    /**
     * Checks that creating a matrix from an empty array using the default order throws an IllegalArgumentException.
     */
    @Test
    void newFromArray_whenEmptyArrayAndDefaultOrder_throwsIllegalArgumentException() {
        final var empty = new double[0];

        assertThrows(IllegalArgumentException.class, () -> Matrix.newFromArray(empty));
    }

    /**
     * Checks that creating a matrix from an empty array using column order throws an IllegalArgumentException.
     */
    @Test
    void newFromArray_whenEmptyArrayAndColumnOrder_throwsIllegalArgumentException() {
        final var empty = new double[0];

        assertThrows(IllegalArgumentException.class, () -> Matrix.newFromArray(empty, true));
    }

    /**
     * Checks that creating a matrix from an empty array using row order throws an IllegalArgumentException.
     */
    @Test
    void newFromArray_whenEmptyArrayAndRowOrder_throwsIllegalArgumentException() {
        final var empty = new double[0];

        assertThrows(IllegalArgumentException.class, () -> Matrix.newFromArray(empty, false));
    }

    /**
     * Checks that an array is copied into the matrix using the default order.
     */
    @Test
    void fromArray_whenDefaultOrder_setsValuesInDefaultOrder() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var cols = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * cols;

        final var array = new double[length];
        randomizer.fill(array, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, cols);

        // use default column order
        m.fromArray(array);
        final var array2 = m.toArray();

        // check correctness
        assertEquals(rows, m.getRows());
        assertEquals(cols, m.getColumns());
        assertArrayEquals(array2, array, 0.0);
    }

    /**
     * Checks that an array is copied into the matrix using column order.
     */
    @Test
    void fromArray_whenColumnOrder_setsValuesInColumnOrder() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var cols = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * cols;

        final var array = new double[length];
        randomizer.fill(array, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, cols);

        // use column order
        m.fromArray(array, true);
        final var array2 = m.toArray(true);

        // check correctness
        assertEquals(rows, m.getRows());
        assertEquals(cols, m.getColumns());
        assertArrayEquals(array2, array, 0.0);
    }

    /**
     * Checks that an array is copied into the matrix using row order.
     */
    @Test
    void fromArray_whenRowOrder_setsValuesInRowOrder() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var cols = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * cols;

        final var array = new double[length];
        randomizer.fill(array, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, cols);

        // use row order
        m.fromArray(array, false);
        final var array2 = m.toArray(false);

        // check correctness
        assertEquals(rows, m.getRows());
        assertEquals(cols, m.getColumns());
        assertArrayEquals(array2, array, 0.0);
    }

    /**
     * Checks that an array with a wrong length throws a wrong size exception using any order.
     */
    @Test
    void fromArray_whenWrongLength_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var cols = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);
        final var length = rows * cols;

        final var array = new double[length];
        randomizer.fill(array, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var m = new Matrix(rows, cols);

        assertThrows(WrongSizeException.class, () -> m.fromArray(new double[length + 1]));
        assertThrows(WrongSizeException.class, () -> m.fromArray(new double[length + 1], true));
        assertThrows(WrongSizeException.class, () -> m.fromArray(new double[length + 1], false));
    }

    /**
     * Checks that symmetrizing stores the average of each matrix and its transpose in the provided result.
     */
    @Test
    void symmetrize_whenResultMatrix_storesSymmetrizedValuesInResult() throws AlgebraException {
        var numValid = 0;
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

            final var symmetric = DecomposerHelper.getSymmetricMatrix(rows);

            final var nonSymmetric = new Matrix(rows, rows);
            nonSymmetric.copyFrom(symmetric);
            nonSymmetric.setElementAt(0, rows - 1,
                    nonSymmetric.getElementAt(0, rows - 1) + 1.0);

            // symmetrize
            final var symmetric2 = new Matrix(rows, rows);
            symmetric.symmetrize(symmetric2);

            final var nonSymmetric2 = new Matrix(rows, rows);
            nonSymmetric.symmetrize(nonSymmetric2);

            // check correctness
            if (!Utils.isSymmetric(symmetric)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(symmetric));
            if (Utils.isSymmetric(nonSymmetric)) {
                continue;
            }
            assertFalse(Utils.isSymmetric(nonSymmetric));

            if (!Utils.isSymmetric(symmetric2)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(symmetric2));
            if (!Utils.isSymmetric(nonSymmetric2)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(nonSymmetric2));

            var failed = false;
            for (var i = 0; i < symmetric2.getColumns(); i++) {
                for (var j = 0; j < symmetric2.getRows(); j++) {
                    if (Math.abs(symmetric2.getElementAt(i, j) - HALF * (symmetric.getElementAt(j, i)
                            + symmetric.getElementAt(j, i))) > ABSOLUTE_ERROR) {
                        failed = true;
                        break;
                    }
                    assertEquals(HALF * (symmetric.getElementAt(i, j) + symmetric.getElementAt(j, i)),
                            symmetric2.getElementAt(i, j), ABSOLUTE_ERROR);
                }
            }

            if (failed) {
                continue;
            }

            for (var i = 0; i < nonSymmetric2.getColumns(); i++) {
                for (var j = 0; j < nonSymmetric2.getRows(); j++) {
                    if (Math.abs(nonSymmetric2.getElementAt(i, j) - HALF * (nonSymmetric.getElementAt(i, j)
                            + nonSymmetric.getElementAt(j, i))) > ABSOLUTE_ERROR) {
                        failed = true;
                        break;
                    }
                    assertEquals(HALF * (nonSymmetric.getElementAt(i, j) + nonSymmetric.getElementAt(j, i)),
                            nonSymmetric2.getElementAt(i, j), ABSOLUTE_ERROR);
                }
            }

            if (failed) {
                continue;
            }

            numValid++;
            break;
        }

        assertTrue(numValid > 0);
    }

    /**
     * Checks that symmetrizing a non square matrix or into a result with a wrong size throws a wrong size exception.
     */
    @Test
    void symmetrize_whenResultHasWrongSize_throwsWrongSizeException() throws WrongSizeException {
        final var rows = new UniformRandomizer().nextInt(MIN_ROWS, MAX_ROWS);
        final var symmetric = DecomposerHelper.getSymmetricMatrix(rows);

        final var wrong = new Matrix(1, NON_SQUARE_COLUMNS);
        assertThrows(WrongSizeException.class, () -> wrong.symmetrize(wrong));
        assertThrows(WrongSizeException.class, () -> symmetric.symmetrize(wrong));
    }

    /**
     * Checks that symmetrizing and returning a new matrix produces symmetric matrices.
     */
    @Test
    void symmetrizeAndReturnNew_whenSquareMatrix_returnsSymmetrizedCopy() throws AlgebraException {
        var numValid = 0;
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

            final var symmetric = DecomposerHelper.getSymmetricMatrix(rows);

            final var nonSymmetric = new Matrix(rows, rows);
            nonSymmetric.copyFrom(symmetric);
            nonSymmetric.setElementAt(0, rows - 1,
                    nonSymmetric.getElementAt(0, rows - 1) + 1.0);

            // symmetrize and return new
            final var symmetric3 = symmetric.symmetrizeAndReturnNew();
            final var nonSymmetric3 = nonSymmetric.symmetrizeAndReturnNew();

            // check correctness
            if (!Utils.isSymmetric(symmetric)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(symmetric));
            if (Utils.isSymmetric(nonSymmetric)) {
                continue;
            }
            assertFalse(Utils.isSymmetric(nonSymmetric));

            if (!Utils.isSymmetric(symmetric3)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(symmetric3));
            if (!Utils.isSymmetric(nonSymmetric3)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(nonSymmetric3));

            numValid++;
            break;
        }

        assertTrue(numValid > 0);
    }

    /**
     * Checks that symmetrizing a non square matrix and returning a new one throws a wrong size exception.
     */
    @Test
    void symmetrizeAndReturnNew_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException {
        final var wrong = new Matrix(1, NON_SQUARE_COLUMNS);

        assertThrows(WrongSizeException.class, wrong::symmetrizeAndReturnNew);
    }

    /**
     * Checks that symmetrizing in place leaves symmetric matrices.
     */
    @Test
    void symmetrize_whenSquareMatrix_updatesInstanceWithSymmetrizedValues() throws AlgebraException {
        var numValid = 0;
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);

            final var symmetric = DecomposerHelper.getSymmetricMatrix(rows);

            final var nonSymmetric = new Matrix(rows, rows);
            nonSymmetric.copyFrom(symmetric);
            nonSymmetric.setElementAt(0, rows - 1,
                    nonSymmetric.getElementAt(0, rows - 1) + 1.0);

            // symmetrize and update
            symmetric.symmetrize();
            nonSymmetric.symmetrize();

            // check correctness
            if (!Utils.isSymmetric(symmetric)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(symmetric));
            if (!Utils.isSymmetric(nonSymmetric)) {
                continue;
            }
            assertTrue(Utils.isSymmetric(nonSymmetric));

            numValid++;
            break;
        }

        assertTrue(numValid > 0);
    }

    /**
     * Checks that symmetrizing in place a non square matrix throws a wrong size exception.
     */
    @Test
    void symmetrize_whenNonSquareMatrix_throwsWrongSizeException() throws WrongSizeException {
        final var wrong = new Matrix(1, NON_SQUARE_COLUMNS);

        assertThrows(WrongSizeException.class, wrong::symmetrize);
    }

    /**
     * Checks that a serialized and deserialized matrix is equal to, but is not the same instance as, the original one.
     */
    @Test
    void serialize_whenSerializedAndDeserialized_returnsEqualButNotSameInstance()
            throws WrongSizeException, IOException, ClassNotFoundException {
        final var randomizer = new UniformRandomizer();
        final var rows = randomizer.nextInt(MIN_ROWS, MAX_ROWS);
        final var columns = randomizer.nextInt(MIN_COLUMNS, MAX_COLUMNS);

        // instantiate matrix and fill with random values
        final var m1 = new Matrix(rows, columns);
        for (var j = 0; j < columns; j++) {
            for (var i = 0; i < rows; i++) {
                m1.setElementAt(i, j, randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
            }
        }

        final var bytes = SerializationHelper.serialize(m1);
        final var m2 = SerializationHelper.deserialize(bytes);

        assertEquals(m2, m1);
        assertNotSame(m2, m1);
    }

    /**
     * Verifies that add with a result matrix throws {@link WrongSizeException} when the other matrix has a different
     * size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void add_whenOtherHasWrongSizeAndResultProvided_throwsWrongSizeException() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var other = new Matrix(NON_SQUARE_COLUMNS, SQUARE_SIZE);
        final var result = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(WrongSizeException.class, () -> m.add(other, result));
    }

    /**
     * Verifies that add resizes the result matrix when it does not have the size of the operands.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void add_whenResultHasWrongSize_resizesResult() throws WrongSizeException {
        final var m = Matrix.identity(SQUARE_SIZE, SQUARE_SIZE);
        final var result = new Matrix(1, 1);

        m.add(m, result);

        assertEquals(SQUARE_SIZE, result.getRows());
        assertEquals(SQUARE_SIZE, result.getColumns());
        assertEquals(2.0, result.getElementAt(0, 0), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that subtract with a result matrix throws {@link WrongSizeException} when the other matrix has a
     * different size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void subtract_whenOtherHasWrongSizeAndResultProvided_throwsWrongSizeException() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var other = new Matrix(NON_SQUARE_COLUMNS, SQUARE_SIZE);
        final var result = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(WrongSizeException.class, () -> m.subtract(other, result));
    }

    /**
     * Verifies that subtract resizes the result matrix when it does not have the size of the operands.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void subtract_whenResultHasWrongSize_resizesResult() throws WrongSizeException {
        final var m = Matrix.identity(SQUARE_SIZE, SQUARE_SIZE);
        final var result = new Matrix(1, 1);

        m.subtract(m, result);

        assertEquals(SQUARE_SIZE, result.getRows());
        assertEquals(SQUARE_SIZE, result.getColumns());
        assertEquals(0.0, result.getElementAt(0, 0), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that multiply with a result matrix throws {@link WrongSizeException} when the sizes of the operands are
     * incompatible.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void multiply_whenOtherHasIncompatibleSizeAndResultProvided_throwsWrongSizeException() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var other = new Matrix(NON_SQUARE_COLUMNS, SQUARE_SIZE);
        final var result = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(WrongSizeException.class, () -> m.multiply(other, result));
    }

    /**
     * Verifies that elementByElementProduct with a result matrix throws {@link WrongSizeException} when the other
     * matrix has a different size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void elementByElementProduct_whenOtherHasWrongSizeAndResultProvided_throwsWrongSizeException()
            throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var other = new Matrix(NON_SQUARE_COLUMNS, SQUARE_SIZE);
        final var result = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertThrows(WrongSizeException.class, () -> m.elementByElementProduct(other, result));
    }

    /**
     * Verifies that elementByElementProduct resizes the result matrix when it does not have the size of the operands.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void elementByElementProduct_whenResultHasWrongSize_resizesResult() throws WrongSizeException {
        final var m = Matrix.identity(SQUARE_SIZE, SQUARE_SIZE);
        final var result = new Matrix(1, 1);

        m.elementByElementProduct(m, result);

        assertEquals(SQUARE_SIZE, result.getRows());
        assertEquals(SQUARE_SIZE, result.getColumns());
    }

    /**
     * Verifies that a matrix is not equal to a null object.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void equals_whenNullObject_returnsFalse() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertFalse(m.equals((Object) null));
    }

    /**
     * Verifies that a matrix is not equal to an object of a different type.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void equals_whenDifferentType_returnsFalse() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);

        assertFalse(m.equals(new Object()));
    }

    /**
     * Verifies that two matrices having a different number of columns are not equal when a threshold is provided.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void equals_whenDifferentColumnsAndThreshold_returnsFalse() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var other = new Matrix(SQUARE_SIZE, NON_SQUARE_COLUMNS);

        assertFalse(m.equals(other, ABSOLUTE_ERROR));
    }

    /**
     * Verifies that toArray throws {@link WrongSizeException} when the result array has a wrong length.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void toArray_whenResultHasWrongLength_throwsWrongSizeException() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var result = new double[1];

        assertThrows(WrongSizeException.class, () -> m.toArray(result, true));
    }

    /**
     * Verifies that getSubmatrix with a result matrix throws {@link IllegalArgumentException} when the top-left row is
     * negative.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getSubmatrix_whenNegativeTopLeftRowAndResultProvided_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var result = new Matrix(1, 1);

        assertThrows(IllegalArgumentException.class, () -> m.getSubmatrix(-1, 0, 1, 1, result));
    }

    /**
     * Verifies that getSubmatrixAsArray with a result array throws {@link IllegalArgumentException} when the top-left
     * row is negative.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getSubmatrixAsArray_whenNegativeTopLeftRowAndResultProvided_throwsIllegalArgumentException()
            throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var array = new double[1];

        assertThrows(IllegalArgumentException.class, () -> m.getSubmatrixAsArray(-1, 0, 1, 1, array));
        assertThrows(IllegalArgumentException.class, () -> m.getSubmatrixAsArray(-1, 0, 1, 1, true, array));
    }

    /**
     * Verifies that getSubmatrixAsArray with a result array throws {@link WrongSizeException} when the array has a
     * wrong length.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getSubmatrixAsArray_whenResultHasWrongLength_throwsWrongSizeException() throws WrongSizeException {
        final var m = new Matrix(SQUARE_SIZE, SQUARE_SIZE);
        final var array = new double[1];

        assertThrows(WrongSizeException.class, () -> m.getSubmatrixAsArray(0, 0, 1, 1, array));
        assertThrows(WrongSizeException.class, () -> m.getSubmatrixAsArray(0, 0, 1, 1, true, array));
    }

    /**
     * Random matrix size together with a random region (top-left and bottom-right corners) that fits inside it.
     *
     * @param rows              number of rows of the matrix.
     * @param columns           number of columns of the matrix.
     * @param topLeftRow        top-left row of the region (inclusive).
     * @param topLeftColumn     top-left column of the region (inclusive).
     * @param bottomRightRow    bottom-right row of the region (inclusive).
     * @param bottomRightColumn bottom-right column of the region (inclusive).
     */
    private record Region(int rows, int columns, int topLeftRow, int topLeftColumn, int bottomRightRow,
                          int bottomRightColumn) {

        /**
         * Creates a random matrix size and a random region that fits inside it.
         *
         * @return a new random region.
         */
        private static Region random() {
            final var randomizer = new UniformRandomizer();
            final var rows = randomizer.nextInt(MIN_ROWS + SUBMATRIX_MARGIN, MAX_ROWS + SUBMATRIX_MARGIN);
            final var columns = randomizer.nextInt(MIN_COLUMNS + SUBMATRIX_MARGIN, MAX_COLUMNS + SUBMATRIX_MARGIN);

            final var topLeftColumn = randomizer.nextInt(MIN_COLUMNS, columns - 1);
            final var topLeftRow = randomizer.nextInt(MIN_ROWS, rows - 1);

            final var bottomRightColumn = randomizer.nextInt(topLeftColumn, columns - 1);
            final var bottomRightRow = randomizer.nextInt(topLeftRow, rows - 1);

            return new Region(rows, columns, topLeftRow, topLeftColumn, bottomRightRow, bottomRightColumn);
        }

        /**
         * Gets the number of rows of the region.
         *
         * @return number of rows of the region.
         */
        private int submatrixRows() {
            return bottomRightRow - topLeftRow + 1;
        }

        /**
         * Gets the number of columns of the region.
         *
         * @return number of columns of the region.
         */
        private int submatrixColumns() {
            return bottomRightColumn - topLeftColumn + 1;
        }
    }
}
