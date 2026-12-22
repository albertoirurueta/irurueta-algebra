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
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link ArrayUtils}.
 */
class ArrayUtilsTest {

    /**
     * Minimum length of random arrays.
     */
    private static final int MIN_LENGTH = 1;

    /**
     * Maximum length of random arrays.
     */
    private static final int MAX_LENGTH = 50;

    /**
     * Minimum value of random array elements.
     */
    private static final double MIN_RANDOM_VALUE = -100.0;

    /**
     * Maximum value of random array elements.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Absolute error tolerated when comparing floating point values.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Number of repetitions of randomized tests.
     */
    private static final int TIMES = 100;

    /**
     * Length of the array holding the minimum and maximum values.
     */
    private static final int MIN_MAX_LENGTH = 2;

    /**
     * Length of the arrays used by the error handling tests.
     */
    private static final int ARRAY_LENGTH = 3;

    /**
     * Length that is shorter than the one of the arrays used by the error handling tests.
     */
    private static final int SHORT_LENGTH = 2;

    /**
     * Array whose cosine with its opposite is slightly smaller than -1 because of rounding errors.
     */
    private static final double[] ROUNDED_ARRAY = {1.0, 5.0};

    /**
     * Opposite of {@link #ROUNDED_ARRAY}.
     */
    private static final double[] OPPOSITE_ROUNDED_ARRAY = {-1.0, -5.0};

    /**
     * Checks that multiplying a double array by a scalar stores the scaled values in the result array and in a new
     * array.
     */
    @Test
    void multiplyByScalar_whenValidArrays_returnsScaledValues() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var input = new double[length];
        randomizer.fill(input, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var expectedResult = new double[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input[i] * scalar;
        }

        final var result1 = ArrayUtils.multiplyByScalarAndReturnNew(input, scalar);

        final var result2 = new double[length];
        ArrayUtils.multiplyByScalar(input, scalar, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(expectedResult[i], result1[i], 0.0);
            assertEquals(expectedResult[i], result2[i], 0.0);
        }
    }

    /**
     * Checks that multiplying a double array by a scalar fails when the result array has a different length.
     */
    @Test
    void multiplyByScalar_whenResultHasDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var input = new double[length];
        randomizer.fill(input, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var wrongResult = new double[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.multiplyByScalar(input, scalar, wrongResult));
    }

    /**
     * Checks that multiplying a complex array by a scalar stores the scaled values in the result array and in a new
     * array.
     */
    @Test
    void multiplyByScalar_whenValidComplexArrays_returnsScaledValues() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var input = randomComplexArray(randomizer, length);

        final var expectedResult = new Complex[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input[i].multiplyByScalarAndReturnNew(scalar);
        }

        final var result1 = ArrayUtils.multiplyByScalarAndReturnNew(input, scalar);

        final var result2 = new Complex[length];
        // initialize array with instances (otherwise null pointer exception will be raised)
        for (var i = 0; i < length; i++) {
            result2[i] = new Complex();
        }
        ArrayUtils.multiplyByScalar(input, scalar, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(expectedResult[i], result1[i]);
            assertEquals(expectedResult[i], result2[i]);
        }
    }

    /**
     * Checks that multiplying a complex array by a scalar fails with a null pointer exception when the result array
     * has not been initialized with instances.
     */
    @Test
    void multiplyByScalar_whenComplexResultNotInitialized_throwsNullPointerException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var input = randomComplexArray(randomizer, length);

        final var result = new Complex[length];
        assertThrows(NullPointerException.class, () -> ArrayUtils.multiplyByScalar(input, scalar, result));
    }

    /**
     * Checks that multiplying a complex array by a scalar fails when the result array has a different length.
     */
    @Test
    void multiplyByScalar_whenComplexResultHasDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var input = randomComplexArray(randomizer, length);

        final var wrongResult = new Complex[length + 1];
        for (var i = 0; i < length; i++) {
            wrongResult[i] = new Complex();
        }
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.multiplyByScalar(input, scalar, wrongResult));
    }

    /**
     * Checks that summing two double arrays stores the sum in the result array and in a new array.
     */
    @Test
    void sum_whenValidArrays_returnsSum() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var expectedResult = new double[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input1[i] + input2[i];
        }

        final var result1 = ArrayUtils.sumAndReturnNew(input1, input2);

        final var result2 = new double[length];
        ArrayUtils.sum(input1, input2, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(expectedResult[i], result1[i], 0.0);
            assertEquals(expectedResult[i], result2[i], 0.0);
        }
    }

    /**
     * Checks that summing double arrays fails when array lengths differ.
     */
    @Test
    void sum_whenArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var wrongArray = new double[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.sum(input1, input2, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.sumAndReturnNew(input1, wrongArray));
    }

    /**
     * Checks that summing two complex arrays stores the sum in the result array and in a new array.
     */
    @Test
    void sum_whenValidComplexArrays_returnsSum() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var expectedResult = new Complex[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input1[i].addAndReturnNew(input2[i]);
        }

        final var result1 = ArrayUtils.sumAndReturnNew(input1, input2);

        final var result2 = new Complex[length];
        // initialize array with instances (otherwise null pointer exception will be raised)
        for (var i = 0; i < length; i++) {
            result2[i] = new Complex();
        }
        ArrayUtils.sum(input1, input2, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(result1[i], expectedResult[i]);
            assertEquals(result2[i], expectedResult[i]);
        }
    }

    /**
     * Checks that summing complex arrays fails with a null pointer exception when the result array has not been
     * initialized with instances.
     */
    @Test
    void sum_whenComplexResultNotInitialized_throwsNullPointerException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var result = new Complex[length];
        assertThrows(NullPointerException.class, () -> ArrayUtils.sum(input1, input2, result));
    }

    /**
     * Checks that summing complex arrays fails when array lengths differ.
     */
    @Test
    void sum_whenComplexArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var wrongArray = new Complex[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.sum(input1, input2, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.sumAndReturnNew(input1, wrongArray));
    }

    /**
     * Checks that subtracting two double arrays stores the difference in the result array and in a new array.
     */
    @Test
    void subtract_whenValidArrays_returnsDifference() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var expectedResult = new double[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input1[i] - input2[i];
        }

        final var result1 = ArrayUtils.subtractAndReturnNew(input1, input2);

        final var result2 = new double[length];
        ArrayUtils.subtract(input1, input2, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(expectedResult[i], result1[i], 0.0);
            assertEquals(expectedResult[i], result2[i], 0.0);
        }
    }

    /**
     * Checks that subtracting double arrays fails when array lengths differ.
     */
    @Test
    void subtract_whenArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var wrongArray = new double[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.subtract(input1, input2, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.subtractAndReturnNew(input1, wrongArray));
    }

    /**
     * Checks that subtracting two complex arrays stores the difference in the result array and in a new array.
     */
    @Test
    void subtract_whenValidComplexArrays_returnsDifference() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var expectedResult = new Complex[length];
        for (var i = 0; i < length; i++) {
            expectedResult[i] = input1[i].subtractAndReturnNew(input2[i]);
        }

        final var result1 = ArrayUtils.subtractAndReturnNew(input1, input2);

        final var result2 = new Complex[length];
        // initialize array with instances (otherwise null pointer exception will be raised)
        for (var i = 0; i < length; i++) {
            result2[i] = new Complex();
        }
        ArrayUtils.subtract(input1, input2, result2);

        // check correctness
        assertEquals(result1.length, length);
        for (var i = 0; i < length; i++) {
            assertEquals(expectedResult[i], result1[i]);
            assertEquals(expectedResult[i], result2[i]);
        }
    }

    /**
     * Checks that subtracting complex arrays fails with a null pointer exception when the result array has not been
     * initialized with instances.
     */
    @Test
    void subtract_whenComplexResultNotInitialized_throwsNullPointerException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var result = new Complex[length];
        assertThrows(NullPointerException.class, () -> ArrayUtils.subtract(input1, input2, result));
    }

    /**
     * Checks that subtracting complex arrays fails when array lengths differ.
     */
    @Test
    void subtract_whenComplexArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var wrongArray = new Complex[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.subtract(input1, input2, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.subtractAndReturnNew(input1, wrongArray));
    }

    /**
     * Checks that the dot product of two double arrays is computed correctly.
     */
    @Test
    void dotProduct_whenValidArrays_returnsDotProduct() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH + 1, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        var expectedResult = 0.0;
        for (var i = 0; i < length; i++) {
            expectedResult += input1[i] * input2[i];
        }

        final var result = ArrayUtils.dotProduct(input1, input2);

        // check correctness
        assertEquals(expectedResult, result, 0.0);
    }

    /**
     * Checks that the dot product of double arrays fails when array lengths differ.
     */
    @Test
    void dotProduct_whenArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH + 1, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var wrongArray = new double[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.dotProduct(input1, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.dotProduct(wrongArray, input2));
    }

    /**
     * Checks that the dot product of double arrays with jacobians returns the dot product and the jacobians of both
     * operands.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void dotProduct_whenJacobians_returnsDotProductAndJacobians() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH + 1, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        var expectedResult = 0.0;
        for (var i = 0; i < length; i++) {
            expectedResult += input1[i] * input2[i];
        }

        final var jacobian1 = new Matrix(1, length);
        final var jacobian2 = new Matrix(1, length);
        final var result = ArrayUtils.dotProduct(input1, input2, jacobian1, jacobian2);

        // check correctness
        assertEquals(expectedResult, result, 0.0);

        assertArrayEquals(input1, jacobian1.getBuffer(), 0.0);
        assertArrayEquals(input2, jacobian2.getBuffer(), 0.0);
    }

    /**
     * Checks that the dot product of double arrays with jacobians fails when array lengths differ or jacobians have
     * a wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void dotProduct_whenWrongSizesWithJacobians_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH + 1, MAX_LENGTH);

        final var input1 = new double[length];
        final var input2 = new double[length];
        randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var wrongArray = new double[length + 1];
        final var jacobian1 = new Matrix(1, length);
        final var jacobian2 = new Matrix(1, length);

        assertThrows(IllegalArgumentException.class,
                () -> ArrayUtils.dotProduct(wrongArray, input2, jacobian1, jacobian2));
        assertThrows(IllegalArgumentException.class,
                () -> ArrayUtils.dotProduct(input1, wrongArray, jacobian1, jacobian2));
        assertThrows(IllegalArgumentException.class,
                () -> ArrayUtils.dotProduct(input1, input2, new Matrix(1, 1), jacobian2));
        assertThrows(IllegalArgumentException.class,
                () -> ArrayUtils.dotProduct(input1, input2, jacobian1, new Matrix(1, 1)));
    }

    /**
     * Checks that the dot product of two complex arrays is computed correctly.
     */
    @Test
    void dotProduct_whenValidComplexArrays_returnsDotProduct() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var expectedResult = new Complex(0.0);
        for (var i = 0; i < length; i++) {
            expectedResult.add(input1[i].multiplyAndReturnNew(input2[i]));
        }

        final var result = ArrayUtils.dotProduct(input1, input2);

        // check correctness
        assertEquals(expectedResult, result);
    }

    /**
     * Checks that the dot product of complex arrays fails when array lengths differ.
     */
    @Test
    void dotProduct_whenComplexArraysHaveDifferentLength_throwsIllegalArgumentException() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var input1 = randomComplexArray(randomizer, length);
        final var input2 = randomComplexArray(randomizer, length);

        final var wrongArray = new Complex[length + 1];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.dotProduct(input1, wrongArray));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.dotProduct(wrongArray, input2));
    }

    /**
     * Checks that the angle between random arrays matches the one computed from their dot product and norms, is
     * symmetric, and is zero between an array and itself.
     */
    @Test
    void angle_whenRandomArrays_returnsExpectedAngle() {
        var numValid = 0;
        for (var t = 0; t < TIMES; t++) {
            final var randomizer = new UniformRandomizer();
            final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

            final var input1 = new double[length];
            final var input2 = new double[length];
            randomizer.fill(input1, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            randomizer.fill(input2, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

            final var norm1 = Utils.normF(input1);
            final var norm2 = Utils.normF(input2);

            if (norm1 < ABSOLUTE_ERROR || norm2 < ABSOLUTE_ERROR) {
                continue;
            }

            var dotProduct = 0.0;
            for (var i = 0; i < length; i++) {
                dotProduct += input1[i] * input2[i];
            }

            // rounding errors might make the cosine of parallel arrays slightly exceed the range [-1, 1]
            final var expectedResult = Math.acos(Math.clamp(dotProduct / norm1 / norm2, -1.0, 1.0));

            final var result = ArrayUtils.angle(input1, input2);

            // check correctness
            assertEquals(expectedResult, result, ABSOLUTE_ERROR);
            assertEquals(expectedResult, ArrayUtils.angle(input2, input1), ABSOLUTE_ERROR);
            assertEquals(0.0, ArrayUtils.angle(input1, input1), ABSOLUTE_ERROR);
            assertEquals(0.0, ArrayUtils.angle(input2, input2), ABSOLUTE_ERROR);

            numValid++;
            break;
        }

        assertTrue(numValid > 0, "no valid random arrays were found");
    }

    /**
     * Checks that the angle between opposite arrays is PI, even if rounding errors make their cosine smaller than -1.
     */
    @Test
    void angle_whenOppositeArrays_returnsPi() {
        assertEquals(Math.PI, ArrayUtils.angle(ROUNDED_ARRAY, OPPOSITE_ROUNDED_ARRAY), ABSOLUTE_ERROR);
        assertEquals(Math.PI, ArrayUtils.angle(OPPOSITE_ROUNDED_ARRAY, ROUNDED_ARRAY), ABSOLUTE_ERROR);
    }

    /**
     * Checks that normalizing an array with a jacobian returns the normalized array and the expected jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void normalize_whenJacobian_returnsNormalizedArrayAndJacobian() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        randomizer.fill(v);

        final var result = new double[length];
        final var result1 = new double[length];
        final var jacobian = new Matrix(length, length);

        ArrayUtils.normalize(v, result, jacobian);
        ArrayUtils.normalize(v, result1);

        // check correctness
        final var expectedResult = expectedNormalized(v);
        assertArrayEquals(result, expectedResult, ABSOLUTE_ERROR);
        assertArrayEquals(result1, expectedResult, 0.0);

        assertTrue(jacobian.equals(expectedNormalizeJacobian(v), ABSOLUTE_ERROR), "unexpected jacobian");
    }

    /**
     * Checks that normalizing an array with a jacobian fails when arrays or jacobian have a wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void normalize_whenWrongSizes_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var otherJacobian = new Matrix(length, length);
        final var otherResult = new double[length];
        final var otherV = new double[length];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalize(new double[length + 1], otherResult,
                otherJacobian));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalize(otherV, new double[length + 1],
                otherJacobian));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalize(otherV, otherResult,
                new Matrix(length + 1, length)));
    }

    /**
     * Checks that normalizing an array and returning a new one with a jacobian returns the normalized array and the
     * expected jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void normalizeAndReturnNew_whenJacobian_returnsNormalizedArrayAndJacobian() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        randomizer.fill(v);

        final var jacobian = new Matrix(length, length);
        final var result = ArrayUtils.normalizeAndReturnNew(v, jacobian);

        // check correctness
        assertArrayEquals(result, expectedNormalized(v), ABSOLUTE_ERROR);
        assertTrue(jacobian.equals(expectedNormalizeJacobian(v), ABSOLUTE_ERROR), "unexpected jacobian");
    }

    /**
     * Checks that normalizing an array and returning a new one with a jacobian fails when array or jacobian have a
     * wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void normalizeAndReturnNew_whenWrongSizes_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var otherJacobian = new Matrix(length, length);
        final var otherV = new double[length];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalizeAndReturnNew(new double[length + 1],
                otherJacobian));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalizeAndReturnNew(otherV,
                new Matrix(length + 1, length)));
    }

    /**
     * Checks that normalizing an array in place with a jacobian updates the array and returns the expected jacobian.
     *
     * @throws AlgebraException never happens.
     */
    @Test
    void normalize_whenInPlaceWithJacobian_updatesArrayAndJacobian() throws AlgebraException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        randomizer.fill(v);

        final var v2 = Arrays.copyOf(v, length);
        final var jacobian = new Matrix(length, length);
        ArrayUtils.normalize(v2, jacobian);

        // check correctness
        assertArrayEquals(ArrayUtils.normalizeAndReturnNew(v, new Matrix(length, length)), v2, ABSOLUTE_ERROR);
        assertTrue(jacobian.equals(expectedNormalizeJacobian(v), ABSOLUTE_ERROR), "unexpected jacobian");
    }

    /**
     * Checks that normalizing an array in place with a jacobian fails when array or jacobian have a wrong size.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void normalize_whenInPlaceWithWrongSizes_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var otherJacobian = new Matrix(length, length);
        final var otherV = new double[length];
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalize(new double[length + 1], otherJacobian));
        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.normalize(otherV,
                new Matrix(length + 1, length)));
    }

    /**
     * Checks that normalizing an array and returning a new one returns the normalized array.
     */
    @Test
    void normalizeAndReturnNew_whenNoJacobian_returnsNormalizedArray() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        randomizer.fill(v);

        final var result = ArrayUtils.normalizeAndReturnNew(v);

        // check correctness
        assertArrayEquals(expectedNormalized(v), result, ABSOLUTE_ERROR);
    }

    /**
     * Checks that normalizing an array in place updates the array with its normalized values.
     */
    @Test
    void normalize_whenInPlace_updatesArray() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        randomizer.fill(v);

        final var v2 = Arrays.copyOf(v, length);
        ArrayUtils.normalize(v2);

        // check correctness
        assertArrayEquals(ArrayUtils.normalizeAndReturnNew(v), v2, ABSOLUTE_ERROR);
    }

    /**
     * Checks that normalizing a zero array fills the result and the jacobian with the maximum double value.
     *
     * @throws WrongSizeException never happens.
     */
    @Test
    void normalize_whenZeroNorm_fillsResultAndJacobianWithMaxValue() throws WrongSizeException {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        final var result = new double[length];
        final var jacobian = new Matrix(length, length);

        ArrayUtils.normalize(v, result, jacobian);

        // check
        final var expectedResult = new double[length];
        Arrays.fill(expectedResult, Double.MAX_VALUE);
        assertArrayEquals(expectedResult, result, 0.0);

        for (var i = 0; i < length; i++) {
            for (var j = 0; j < length; j++) {
                assertEquals(Double.MAX_VALUE, jacobian.getElementAt(i, j), 0.0);
            }
        }
    }

    /**
     * Checks that reversing a double array stores the reversed values in the result array and in place, for even and
     * odd lengths.
     */
    @Test
    void reverse_whenDoubleArray_reversesValues() {
        final var randomizer = new UniformRandomizer();
        final var initialLength = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        // length+1 covers the odd/even case: if length was even it will be now odd, and vice versa
        for (final var length : new int[]{initialLength, initialLength + 1}) {
            final var v = new double[length];
            randomizer.fill(v);

            final var result = new double[length];
            ArrayUtils.reverse(v, result);

            // check correctness
            final var expectedResult = new double[length];
            for (var i = 0; i < length; i++) {
                expectedResult[length - 1 - i] = v[i];
            }

            assertArrayEquals(expectedResult, result, ABSOLUTE_ERROR);

            ArrayUtils.reverse(v);

            // check correctness
            assertArrayEquals(expectedResult, v, ABSOLUTE_ERROR);
        }
    }

    /**
     * Checks that reversing a complex array stores the reversed values in the result array and in place, for even
     * and odd lengths.
     */
    @Test
    void reverse_whenComplexArray_reversesValues() {
        final var randomizer = new UniformRandomizer();
        final var initialLength = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        // length+1 covers the odd/even case: if length was even it will be now odd, and vice versa
        for (final var length : new int[]{initialLength, initialLength + 1}) {
            final var v = randomComplexArray(randomizer, length);

            final var result = new Complex[length];
            ArrayUtils.reverse(v, result);

            // check correctness
            assertEquals(result.length, length);
            for (var i = 0; i < length; i++) {
                assertEquals(v[i], result[length - 1 - i]);
            }

            // copy and reverse
            final var result2 = new Complex[length];
            for (var i = 0; i < length; i++) {
                result2[i] = new Complex(result[i]);
            }
            ArrayUtils.reverse(v);

            // check correctness
            assertEquals(v.length, result2.length);
            for (var i = 0; i < length; i++) {
                assertEquals(result2[i], v[i]);
            }
        }
    }

    /**
     * Checks that reversing a double array into a new array returns the reversed values, for even and odd lengths.
     */
    @Test
    void reverseAndReturnNew_whenDoubleArray_returnsReversedValues() {
        final var randomizer = new UniformRandomizer();
        final var initialLength = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        // length+1 covers the odd/even case: if length was even it will be now odd, and vice versa
        for (final var length : new int[]{initialLength, initialLength + 1}) {
            final var v = new double[length];
            randomizer.fill(v);

            final var result = ArrayUtils.reverseAndReturnNew(v);

            // check correctness
            final var expectedResult = new double[length];
            for (var i = 0; i < length; i++) {
                expectedResult[length - 1 - i] = v[i];
            }

            assertArrayEquals(expectedResult, result, ABSOLUTE_ERROR);
        }
    }

    /**
     * Checks that reversing a complex array into a new array returns the reversed values, for even and odd lengths.
     */
    @Test
    void reverseAndReturnNew_whenComplexArray_returnsReversedValues() {
        final var randomizer = new UniformRandomizer();
        final var initialLength = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        // length+1 covers the odd/even case: if length was even it will be now odd, and vice versa
        for (final var length : new int[]{initialLength, initialLength + 1}) {
            final var v = randomComplexArray(randomizer, length);

            final var result = ArrayUtils.reverseAndReturnNew(v);

            // check correctness
            assertEquals(length, result.length);
            for (var i = 0; i < length; i++) {
                assertEquals(v[i], result[length - 1 - i]);
            }
        }
    }

    /**
     * Checks that the square root of an array is computed into a result array, into a new array and in place.
     */
    @Test
    void sqrt_whenValidArray_returnsSquareRoots() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        final var sqrt = new double[length];
        for (var i = 0; i < length; i++) {
            v[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            sqrt[i] = Math.sqrt(v[i]);
        }

        // check correctness
        var sqrt2 = new double[length];
        ArrayUtils.sqrt(v, sqrt2);

        assertArrayEquals(sqrt2, sqrt, ABSOLUTE_ERROR);

        sqrt2 = ArrayUtils.sqrtAndReturnNew(v);
        assertArrayEquals(sqrt2, sqrt, ABSOLUTE_ERROR);

        ArrayUtils.sqrt(v);
        assertArrayEquals(sqrt2, v, ABSOLUTE_ERROR);
    }

    /**
     * Checks that minimum and maximum values and their positions are found by {@code min}, {@code max} and
     * {@code minMax}.
     */
    @Test
    void minMax_whenRandomArray_returnsMinimumAndMaximumWithPositions() {
        final var randomizer = new UniformRandomizer();
        final var length = randomizer.nextInt(MIN_LENGTH, MAX_LENGTH);

        final var v = new double[length];
        var minValue = Double.MAX_VALUE;
        var maxValue = -Double.MAX_VALUE;
        var minPos = -1;
        var maxPos = -1;
        for (var i = 0; i < length; i++) {
            v[i] = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
            if (v[i] < minValue) {
                minValue = v[i];
                minPos = i;
            }
            if (v[i] > maxValue) {
                maxValue = v[i];
                maxPos = i;
            }
        }

        var pos = new int[1];
        assertEquals(minValue, ArrayUtils.min(v, pos), 0.0);
        assertEquals(pos[0], minPos);

        assertEquals(minValue, ArrayUtils.min(v), 0.0);

        assertEquals(maxValue, ArrayUtils.max(v, pos), 0.0);
        assertEquals(pos[0], maxPos);

        assertEquals(maxValue, ArrayUtils.max(v), 0.0);

        final var result = new double[MIN_MAX_LENGTH];
        pos = new int[MIN_MAX_LENGTH];
        ArrayUtils.minMax(v, result, pos);
        assertEquals(minValue, result[0], 0.0);
        assertEquals(maxValue, result[1], 0.0);
        assertEquals(minPos, pos[0]);
        assertEquals(maxPos, pos[1]);
    }

    /**
     * Verifies that reverse of a double array throws {@link IllegalArgumentException} when the result has a different
     * length.
     */
    @Test
    void reverse_whenDoubleArraysHaveDifferentLengths_throwsIllegalArgumentException() {
        final var v = new double[ARRAY_LENGTH];
        final var result = new double[SHORT_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.reverse(v, result));
    }

    /**
     * Verifies that reverse of a complex array throws {@link IllegalArgumentException} when the result has a different
     * length.
     */
    @Test
    void reverse_whenComplexArraysHaveDifferentLengths_throwsIllegalArgumentException() {
        final var v = new Complex[ARRAY_LENGTH];
        final var result = new Complex[SHORT_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.reverse(v, result));
    }

    /**
     * Verifies that sqrt throws {@link IllegalArgumentException} when the result has a different length.
     */
    @Test
    void sqrt_whenArraysHaveDifferentLengths_throwsIllegalArgumentException() {
        final var v = new double[ARRAY_LENGTH];
        final var result = new double[SHORT_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.sqrt(v, result));
    }

    /**
     * Verifies that minMax throws {@link IllegalArgumentException} when the result array does not have 2 elements.
     */
    @Test
    void minMax_whenResultLengthIsNotTwo_throwsIllegalArgumentException() {
        final var v = new double[ARRAY_LENGTH];
        final var result = new double[ARRAY_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.minMax(v, result, null));
    }

    /**
     * Verifies that minMax throws {@link IllegalArgumentException} when the positions array does not have 2 elements.
     */
    @Test
    void minMax_whenPositionsLengthIsNotTwo_throwsIllegalArgumentException() {
        final var v = new double[ARRAY_LENGTH];
        final var result = new double[MIN_MAX_LENGTH];
        final var pos = new int[ARRAY_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> ArrayUtils.minMax(v, result, pos));
    }

    /**
     * Creates an array of complex numbers having random real and imaginary parts.
     *
     * @param randomizer randomizer used to generate values.
     * @param length     length of the array.
     * @return array of random complex numbers.
     */
    private static Complex[] randomComplexArray(final UniformRandomizer randomizer, final int length) {
        final var result = new Complex[length];
        for (var i = 0; i < length; i++) {
            result[i] = new Complex(randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE),
                    randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE));
        }
        return result;
    }

    /**
     * Computes the expected normalized values of an array.
     *
     * @param v array to be normalized.
     * @return expected normalized array.
     */
    private static double[] expectedNormalized(final double[] v) {
        final var norm = Utils.normF(v);
        return ArrayUtils.multiplyByScalarAndReturnNew(v, 1.0 / norm);
    }

    /**
     * Computes the expected jacobian of the normalization of an array.
     *
     * @param v array to be normalized.
     * @return expected jacobian.
     * @throws AlgebraException if the jacobian cannot be computed.
     */
    private static Matrix expectedNormalizeJacobian(final double[] v) throws AlgebraException {
        final var length = v.length;
        final var norm = Utils.normF(v);
        final var jacobian = Matrix.identity(length, length);
        jacobian.multiplyByScalar(norm * norm);
        jacobian.subtract(Matrix.newFromArray(v, true).multiplyAndReturnNew(
                Matrix.newFromArray(v, false)));
        jacobian.multiplyByScalar(1.0 / (norm * norm * norm));
        return jacobian;
    }
}
