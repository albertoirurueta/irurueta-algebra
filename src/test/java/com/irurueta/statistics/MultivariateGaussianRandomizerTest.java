/*
 * Copyright (C) 2016 Alberto Irurueta Carro (alberto@irurueta.com)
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
package com.irurueta.statistics;

import com.irurueta.algebra.ArrayUtils;
import com.irurueta.algebra.DecomposerException;
import com.irurueta.algebra.DecomposerHelper;
import com.irurueta.algebra.Matrix;
import com.irurueta.algebra.Utils;
import com.irurueta.algebra.WrongSizeException;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Unit tests for {@link MultivariateGaussianRandomizer}.
 */
class MultivariateGaussianRandomizerTest {

    /**
     * Number of samples generated to estimate mean and covariance.
     */
    private static final int NUM_SAMPLES = 1000000;

    /**
     * Relative error tolerated when comparing estimated and expected values.
     */
    private static final double RELATIVE_ERROR = 0.05;

    /**
     * Minimum value of randomly generated mean components.
     */
    private static final double MIN_RANDOM_VALUE = -100.0;

    /**
     * Maximum value of randomly generated mean components.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Number of dimensions of the generated distributions.
     */
    private static final int DIMS = 2;

    /**
     * Length of a mean array that does not match the covariance size.
     */
    private static final int WRONG_LENGTH = 1;

    /**
     * Verifies that the default constructor uses a zero mean and identity covariance.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenNoArguments_usesDefaultMeanAndCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertArrayEquals(new double[]{0.0}, randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with a random instance uses a zero mean and identity covariance.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenRandom_usesDefaultMeanAndCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(new Random());

        assertArrayEquals(new double[]{0.0}, randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with a null random instance throws.
     */
    @Test
    void constructor_whenNullRandom_throwsNullPointerException() {
        assertThrows(NullPointerException.class, () -> new MultivariateGaussianRandomizer((Random) null));
    }

    /**
     * Verifies that the constructor with mean and covariance keeps both values.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenMeanAndCovariance_keepsMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createCovariance();

        final var randomizer = new MultivariateGaussianRandomizer(mean, cov);

        assertArrayEquals(mean, randomizer.getMean(), 0.0);
        assertEquals(cov, randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with mean and covariance throws when their sizes do not match.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenMeanAndCovarianceSizesDiffer_throwsWrongSizeException() throws WrongSizeException {
        final var cov = createCovariance();
        final var mean = new double[WRONG_LENGTH];

        assertThrows(WrongSizeException.class, () -> new MultivariateGaussianRandomizer(mean, cov));
    }

    /**
     * Verifies that the constructor with mean and covariance throws when the covariance is not positive definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenMeanAndInvalidCovariance_throwsInvalidCovarianceMatrixException()
            throws WrongSizeException {
        final var mean = createMean();
        final var cov = new Matrix(DIMS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> new MultivariateGaussianRandomizer(mean, cov));
    }

    /**
     * Verifies that the constructor with random, mean and covariance keeps mean and covariance.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenRandomMeanAndCovariance_keepsMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createCovariance();

        final var randomizer = new MultivariateGaussianRandomizer(new Random(), mean, cov);

        assertArrayEquals(mean, randomizer.getMean(), 0.0);
        assertEquals(cov, randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with random, mean and covariance throws when their sizes do not match.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenRandomMeanAndCovarianceSizesDiffer_throwsWrongSizeException() throws WrongSizeException {
        final var cov = createCovariance();
        final var mean = new double[WRONG_LENGTH];

        assertThrows(WrongSizeException.class, () -> new MultivariateGaussianRandomizer(new Random(), mean, cov));
    }

    /**
     * Verifies that the constructor with random, mean and covariance throws when the covariance is not positive
     * definite.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenRandomMeanAndInvalidCovariance_throwsInvalidCovarianceMatrixException()
            throws WrongSizeException {
        final var mean = createMean();
        final var cov = new Matrix(DIMS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class,
                () -> new MultivariateGaussianRandomizer(new Random(), mean, cov));
    }

    /**
     * Verifies that a new randomizer exposes the default mean and covariance.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getMean_whenNewInstance_returnsDefaultMeanAndCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertArrayEquals(new double[]{0.0}, randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that valid mean and covariance replace the current ones.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setMeanAndCovariance_whenValid_updatesMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var mean = createMean();
        final var cov = createCovariance();

        randomizer.setMeanAndCovariance(mean, cov);

        assertArrayEquals(mean, randomizer.getMean(), 0.0);
        assertEquals(cov, randomizer.getCovariance());
    }

    /**
     * Verifies that a mean whose length differs from the covariance size is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenSizesDiffer_throwsWrongSizeException() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var cov = createCovariance();
        final var mean = new double[WRONG_LENGTH];

        assertThrows(WrongSizeException.class, () -> randomizer.setMeanAndCovariance(mean, cov));
    }

    /**
     * Verifies that a covariance that is not positive definite is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenInvalidCovariance_throwsInvalidCovarianceMatrixException()
            throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var mean = createMean();
        final var cov = new Matrix(DIMS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setMeanAndCovariance(mean, cov));
    }

    /**
     * Verifies that the generated samples have the configured mean and covariance, both when using
     * {@code next(double[])} and {@code next()}.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     * @throws DecomposerException              if the determinant cannot be computed.
     */
    @Test
    void next_whenManySamples_generatesValuesWithMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException, DecomposerException {
        final var mean = createMean();
        final var cov = createCovariance();

        final var randomizer = new MultivariateGaussianRandomizer(mean, cov);

        final var mean1 = new double[DIMS];
        final var mean2 = new double[DIMS];

        final var values1 = new double[DIMS];

        final var col1 = new Matrix(DIMS, 1);
        final var row1 = new Matrix(1, DIMS);
        final var sqr1 = new Matrix(DIMS, DIMS);

        final var col2 = new Matrix(DIMS, 1);
        final var row2 = new Matrix(1, DIMS);
        final var sqr2 = new Matrix(DIMS, DIMS);

        final var sqrSum1 = new Matrix(DIMS, DIMS);
        final var sqrSum2 = new Matrix(DIMS, DIMS);
        for (var i = 0; i < NUM_SAMPLES; i++) {
            randomizer.next(values1);
            final var values2 = randomizer.next();

            final var tmp1 = Arrays.copyOf(values1, DIMS);
            final var tmp2 = Arrays.copyOf(values2, DIMS);

            ArrayUtils.multiplyByScalar(tmp1, 1.0 / (double) NUM_SAMPLES, tmp1);
            ArrayUtils.multiplyByScalar(tmp2, 1.0 / (double) NUM_SAMPLES, tmp2);

            ArrayUtils.sum(mean1, tmp1, mean1);
            ArrayUtils.sum(mean2, tmp2, mean2);

            col1.fromArray(values1);
            row1.fromArray(values1);
            col1.multiply(row1, sqr1);
            sqr1.multiplyByScalar(1.0 / (double) NUM_SAMPLES);

            col2.fromArray(values2);
            row2.fromArray(values2);
            col2.multiply(row2, sqr2);
            sqr2.multiplyByScalar(1.0 / (double) NUM_SAMPLES);

            sqrSum1.add(sqr1);
            sqrSum2.add(sqr2);
        }

        col1.fromArray(mean1);
        row1.fromArray(mean1);
        final var sqrMean1 = col1.multiplyAndReturnNew(row1);

        col2.fromArray(mean2);
        row2.fromArray(mean2);
        final var sqrMean2 = col2.multiplyAndReturnNew(row2);

        final var cov1 = sqrSum1.subtractAndReturnNew(sqrMean1);
        final var cov2 = sqrSum2.subtractAndReturnNew(sqrMean2);

        final var maxMean = Math.max(ArrayUtils.max(mean), Math.abs(ArrayUtils.min(mean)));
        assertArrayEquals(mean1, mean, RELATIVE_ERROR * maxMean);
        assertArrayEquals(mean2, mean, RELATIVE_ERROR * maxMean);

        final var detCov = Utils.det(cov);
        assertTrue(cov1.equals(cov, RELATIVE_ERROR * detCov), "covariance of next(double[]) samples");
        assertTrue(cov2.equals(cov, RELATIVE_ERROR * detCov), "covariance of next() samples");
    }

    /**
     * Verifies that next throws {@link IllegalArgumentException} when the values array has a wrong length.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     * @throws DecomposerException              if the determinant cannot be computed.
     */
    @Test
    void next_whenValuesHaveWrongLength_throwsIllegalArgumentException()
            throws WrongSizeException, InvalidCovarianceMatrixException, DecomposerException {
        final var randomizer = new MultivariateGaussianRandomizer(createMean(), createCovariance());
        final var values = new double[WRONG_LENGTH];

        assertThrows(IllegalArgumentException.class, () -> randomizer.next(values));
    }

    /**
     * Creates a random mean array.
     *
     * @return a new mean array.
     */
    private static double[] createMean() {
        final var uniRandomizer = new UniformRandomizer(new Random());
        final var mean = new double[DIMS];
        uniRandomizer.fill(mean, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        return mean;
    }

    /**
     * Creates a random symmetric positive definite covariance matrix.
     *
     * @return a new covariance matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createCovariance() throws WrongSizeException {
        return DecomposerHelper.getSymmetricPositiveDefiniteMatrixInstance(
                DecomposerHelper.getLeftLowerTriangulatorFactor(DIMS));
    }
}
