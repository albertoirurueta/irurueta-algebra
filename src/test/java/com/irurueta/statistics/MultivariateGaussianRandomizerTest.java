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
import java.util.concurrent.ThreadLocalRandom;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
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
     * Number of dimensions of the fixed correlated distribution.
     */
    private static final int CORRELATED_DIMS = 3;

    /**
     * Mean of the fixed correlated distribution.
     */
    private static final double[] CORRELATED_MEAN = {1.0, -2.0, 3.0};

    /**
     * Lower triangular Cholesky factor of the fixed correlated distribution, stored by rows.
     */
    private static final double[][] CORRELATED_FACTOR = {{2.0, 0.0, 0.0}, {1.0, 3.0, 0.0}, {-1.0, 0.5, 1.5}};

    /**
     * Seed used to obtain reproducible values.
     */
    private static final long SEED = 1234L;

    /**
     * Number of samples used to compare sequences.
     */
    private static final int FEW_SAMPLES = 10;

    /**
     * Number of samples used to estimate the statistics of a seeded sequence.
     */
    private static final int STATISTICS_SAMPLES = 200000;

    /**
     * Absolute error tolerated in the statistics of a seeded sequence.
     */
    private static final double STATISTICS_ERROR = 0.1;

    /**
     * Absolute error tolerated because of rounding.
     */
    private static final double ABSOLUTE_ERROR = 1e-12;

    /**
     * Value used to make a matrix non symmetric.
     */
    private static final double HALF = 0.5;

    /**
     * Value used to modify arrays and matrices.
     */
    private static final double OTHER_VALUE = 100.0;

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
     * Verifies that a mean whose length differs from the covariance size is rejected and the current state is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenSizesDiffer_throwsWrongSizeExceptionAndKeepsState() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var cov = createCovariance();
        final var mean = new double[WRONG_LENGTH];

        assertThrows(WrongSizeException.class, () -> randomizer.setMeanAndCovariance(mean, cov));
        assertArrayEquals(new double[1], randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that a covariance that is not positive definite is rejected and the current state is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenInvalidCovariance_throwsExceptionAndKeepsState()
            throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var mean = createMean();
        final var cov = new Matrix(DIMS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setMeanAndCovariance(mean, cov));
        assertArrayEquals(new double[1], randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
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
     * Verifies that the constructor with dimensions uses a zero mean and identity covariance.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenDimensions_usesZeroMeanAndIdentityCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);

        assertEquals(DIMS, randomizer.getDimensions());
        assertArrayEquals(new double[DIMS], randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with dimensions rejects zero dimensions.
     */
    @Test
    void constructor_whenZeroDimensions_throwsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class, () -> new MultivariateGaussianRandomizer(0));
    }

    /**
     * Verifies that the constructor with dimensions rejects negative dimensions.
     */
    @Test
    void constructor_whenNegativeDimensions_throwsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class, () -> new MultivariateGaussianRandomizer(-1));
    }

    /**
     * Verifies that the constructor with random and dimensions keeps both values.
     */
    @Test
    void constructor_whenRandomAndDimensions_keepsRandomAndDimensions() {
        final var random = new Random();

        final var randomizer = new MultivariateGaussianRandomizer(random, DIMS);

        assertSame(random, randomizer.getInternalRandom());
        assertEquals(DIMS, randomizer.getDimensions());
    }

    /**
     * Verifies that the constructor with a distribution uses its mean and covariance.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenDistribution_usesMeanAndCovarianceOfDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var covariance = createCorrelatedCovariance();
        final var distribution = new MultivariateNormalDist(CORRELATED_MEAN.clone(), covariance);

        final var randomizer = new MultivariateGaussianRandomizer(distribution);

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(covariance, randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor with random and a distribution keeps the random instance.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenRandomAndDistribution_keepsRandomAndDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var random = new Random();
        final var covariance = createCorrelatedCovariance();
        final var distribution = new MultivariateNormalDist(CORRELATED_MEAN.clone(), covariance);

        final var randomizer = new MultivariateGaussianRandomizer(random, distribution);

        assertSame(random, randomizer.getInternalRandom());
        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(covariance, randomizer.getCovariance());
    }

    /**
     * Verifies that the constructor rejects a null distribution.
     */
    @Test
    void constructor_whenNullDistribution_throwsNullPointerException() {
        assertThrows(NullPointerException.class,
                () -> new MultivariateGaussianRandomizer((MultivariateNormalDist) null));
    }

    /**
     * Verifies that the constructor with a null random instance and dimensions throws.
     */
    @Test
    void constructor_whenNullRandomAndDimensions_throwsNullPointerException() {
        assertThrows(NullPointerException.class, () -> new MultivariateGaussianRandomizer(null, DIMS));
    }

    /**
     * Verifies that the constructor with a null random instance and a distribution throws.
     */
    @Test
    void constructor_whenNullRandomAndDistribution_throwsNullPointerException() {
        final var distribution = new MultivariateNormalDist(DIMS);

        assertThrows(NullPointerException.class, () -> new MultivariateGaussianRandomizer(null, distribution));
    }

    /**
     * Verifies that the constructor with a distribution throws when its covariance is not positive definite.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenDistributionWithInvalidCovariance_throwsInvalidCovarianceMatrixException()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var distribution = new MultivariateNormalDist(new double[DIMS], new Matrix(DIMS, DIMS), false);

        assertThrows(InvalidCovarianceMatrixException.class,
                () -> new MultivariateGaussianRandomizer(distribution));
    }

    /**
     * Verifies that the constructor with a distribution throws when its mean and covariance have different sizes.
     */
    @Test
    void constructor_whenDistributionSizesDiffer_throwsWrongSizeException() {
        final var distribution = new MultivariateNormalDist(DIMS);
        distribution.setMean(new double[WRONG_LENGTH]);

        assertThrows(WrongSizeException.class, () -> new MultivariateGaussianRandomizer(distribution));
    }

    /**
     * Verifies that the internal random instance can be replaced.
     */
    @Test
    void setInternalRandom_whenNotNull_replacesInternalRandom() {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var random = new Random();

        randomizer.setInternalRandom(random);

        assertSame(random, randomizer.getInternalRandom());
    }

    /**
     * Verifies that a null internal random instance is rejected.
     */
    @Test
    void setInternalRandom_whenNull_throwsNullPointerException() {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertThrows(NullPointerException.class, () -> randomizer.setInternalRandom(null));
    }

    /**
     * Verifies that setting the same seed again repeats the generated values.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setSeed_whenSameSeed_repeatsValues() throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());

        randomizer.setSeed(SEED);
        final var values1 = randomizer.nextSamples(FEW_SAMPLES);
        randomizer.setSeed(SEED);
        final var values2 = randomizer.nextSamples(FEW_SAMPLES);

        assertEquals(values1, values2);
    }

    /**
     * Verifies that setting a seed fails when the internal random instance does not support it.
     */
    @Test
    void setSeed_whenNotSupportedByInternalRandom_throwsUnsupportedOperationException() {
        final var randomizer = new MultivariateGaussianRandomizer(ThreadLocalRandom.current());

        assertThrows(UnsupportedOperationException.class, () -> randomizer.setSeed(SEED));
    }

    /**
     * Verifies that setting the mean keeps the covariance.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setMean_whenSameDimensions_updatesMeanAndKeepsCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var mean = new double[CORRELATED_DIMS];

        randomizer.setMean(mean);

        assertArrayEquals(mean, randomizer.getMean(), 0.0);
        assertEquals(createCorrelatedCovariance(), randomizer.getCovariance());
    }

    /**
     * Verifies that a mean with other number of dimensions is rejected and the current one is kept.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setMean_whenWrongLength_throwsWrongSizeExceptionAndKeepsMean()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var mean = new double[WRONG_LENGTH];

        assertThrows(WrongSizeException.class, () -> randomizer.setMean(mean));
        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
    }

    /**
     * Verifies that modifying the provided mean does not modify the randomizer.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMean_whenProvidedArrayIsModified_keepsMean() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(CORRELATED_DIMS);
        final var mean = CORRELATED_MEAN.clone();
        randomizer.setMean(mean);

        mean[0] = OTHER_VALUE;

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
    }

    /**
     * Verifies that modifying the returned mean does not modify the randomizer.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void getMean_whenReturnedArrayIsModified_keepsMean() throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());

        randomizer.getMean()[0] = OTHER_VALUE;

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
    }

    /**
     * Verifies that setting the covariance keeps the mean and is used to generate values.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setCovariance_whenSameDimensions_updatesCovarianceAndKeepsMean()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var covariance = createCorrelatedCovariance();
        final var expected = new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, covariance);
        final var randomizer = new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_DIMS);
        randomizer.setMean(CORRELATED_MEAN);

        randomizer.setCovariance(covariance);

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(covariance, randomizer.getCovariance());
        assertArrayEquals(expected.next(), randomizer.next(), 0.0);
    }

    /**
     * Verifies that a covariance with other number of dimensions is rejected and the current state is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenWrongSize_throwsWrongSizeExceptionAndKeepsState() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);
        final var covariance = createCorrelatedCovariance();

        assertThrows(WrongSizeException.class, () -> randomizer.setCovariance(covariance));
        assertArrayEquals(new double[DIMS], randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that a covariance that is not positive definite is rejected and the current one is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenNotPositiveDefinite_throwsExceptionAndKeepsCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);
        final var covariance = new Matrix(DIMS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setCovariance(covariance));
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that a covariance that is not symmetric is rejected and the current one is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenNotSymmetric_throwsExceptionAndKeepsCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);
        final var covariance = Matrix.identity(DIMS, DIMS);
        covariance.setElementAt(0, 1, HALF);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setCovariance(covariance));
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that a covariance that is infinite is rejected and the current one is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenInfinite_throwsExceptionAndKeepsCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);
        final var covariance = Matrix.identity(DIMS, DIMS);
        covariance.setElementAt(0, 0, Double.POSITIVE_INFINITY);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setCovariance(covariance));
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that a covariance that is not a number is rejected and the current one is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenNaN_throwsExceptionAndKeepsCovariance() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(DIMS);
        final var covariance = Matrix.identity(DIMS, DIMS);
        covariance.setElementAt(0, 0, Double.NaN);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setCovariance(covariance));
        assertEquals(Matrix.identity(DIMS, DIMS), randomizer.getCovariance());
    }

    /**
     * Verifies that modifying the returned covariance does not modify the randomizer nor the generated values.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getCovariance_whenReturnedMatrixIsModified_keepsCovarianceAndValues() throws WrongSizeException {
        final var expected = new MultivariateGaussianRandomizer(new Random(SEED));
        final var randomizer = new MultivariateGaussianRandomizer(new Random(SEED));

        randomizer.getCovariance().setElementAt(0, 0, OTHER_VALUE);

        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
        assertArrayEquals(expected.next(), randomizer.next(), 0.0);
    }

    /**
     * Verifies that modifying the provided mean and covariance does not modify the randomizer nor the generated
     * values.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setMeanAndCovariance_whenProvidedValuesAreModified_keepsStateAndValues()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var expected = new MultivariateGaussianRandomizer(
                new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var randomizer = new MultivariateGaussianRandomizer(new Random(SEED));
        final var mean = CORRELATED_MEAN.clone();
        final var covariance = createCorrelatedCovariance();
        randomizer.setMeanAndCovariance(mean, covariance);

        mean[0] = OTHER_VALUE;
        covariance.setElementAt(0, 0, OTHER_VALUE);

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(createCorrelatedCovariance(), randomizer.getCovariance());
        assertArrayEquals(expected.next(), randomizer.next(), 0.0);
    }

    /**
     * Verifies that the returned distribution has the mean and covariance of the randomizer.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void getDistribution_whenNoArguments_returnsDistributionWithMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());

        final var distribution = randomizer.getDistribution();

        assertArrayEquals(CORRELATED_MEAN, distribution.getMean(), 0.0);
        assertEquals(createCorrelatedCovariance(), distribution.getCovariance());
    }

    /**
     * Verifies that modifying the returned distribution does not modify the randomizer.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void getDistribution_whenReturnedDistributionIsModified_keepsMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var distribution = randomizer.getDistribution();

        distribution.getMean()[0] = OTHER_VALUE;
        distribution.setCovariance(Matrix.identity(CORRELATED_DIMS, CORRELATED_DIMS));

        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(createCorrelatedCovariance(), randomizer.getCovariance());
    }

    /**
     * Verifies that mean and covariance are stored into the provided distribution, even if its dimensions differ.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void getDistribution_whenResultProvided_storesMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var distribution = new MultivariateNormalDist(DIMS);

        randomizer.getDistribution(distribution);

        assertArrayEquals(CORRELATED_MEAN, distribution.getMean(), 0.0);
        assertEquals(createCorrelatedCovariance(), distribution.getCovariance());
    }

    /**
     * Verifies that a null result distribution is rejected.
     */
    @Test
    void getDistribution_whenNullResult_throwsNullPointerException() {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertThrows(NullPointerException.class, () -> randomizer.getDistribution(null));
    }

    /**
     * Verifies that a distribution replaces mean, covariance and number of dimensions.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setDistribution_whenValid_updatesMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var covariance = createCorrelatedCovariance();

        randomizer.setDistribution(new MultivariateNormalDist(CORRELATED_MEAN.clone(), covariance));

        assertEquals(CORRELATED_DIMS, randomizer.getDimensions());
        assertArrayEquals(CORRELATED_MEAN, randomizer.getMean(), 0.0);
        assertEquals(covariance, randomizer.getCovariance());
    }

    /**
     * Verifies that a distribution whose covariance was not validated is rejected if it is not valid.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setDistribution_whenInvalidCovariance_throwsExceptionAndKeepsState()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var distribution = new MultivariateNormalDist(new double[DIMS], new Matrix(DIMS, DIMS), false);

        assertThrows(InvalidCovarianceMatrixException.class, () -> randomizer.setDistribution(distribution));
        assertEquals(1, randomizer.getDimensions());
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that a distribution whose mean and covariance have different sizes is rejected and the current
     * state is kept.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setDistribution_whenMeanAndCovarianceSizesDiffer_throwsWrongSizeExceptionAndKeepsState()
            throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer();
        final var distribution = new MultivariateNormalDist(DIMS);
        distribution.setMean(new double[WRONG_LENGTH]);

        assertThrows(WrongSizeException.class, () -> randomizer.setDistribution(distribution));
        assertArrayEquals(new double[1], randomizer.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), randomizer.getCovariance());
    }

    /**
     * Verifies that a null distribution is rejected.
     */
    @Test
    void setDistribution_whenNull_throwsNullPointerException() {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertThrows(NullPointerException.class, () -> randomizer.setDistribution(null));
    }

    /**
     * Verifies that values are the standard Gaussian values of the seeded random instance, transformed by the
     * Cholesky factor and the mean.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void next_whenSeeded_returnsTransformedStandardValues()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var random = new Random(SEED);
        final var expected = CORRELATED_MEAN.clone();
        for (var j = 0; j < CORRELATED_DIMS; j++) {
            final var z = random.nextGaussian();
            for (var i = 0; i < CORRELATED_DIMS; i++) {
                expected[i] += CORRELATED_FACTOR[i][j] * z;
            }
        }

        assertArrayEquals(expected, randomizer.next(), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that several samples contain the same values as consecutive calls to next.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void nextSamples_whenNumberOfSamples_returnsSameValuesAsNext()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var covariance = createCorrelatedCovariance();
        final var expected = new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, covariance);
        final var randomizer = new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, covariance);

        final var samples = randomizer.nextSamples(FEW_SAMPLES);

        assertEquals(FEW_SAMPLES, samples.getRows());
        assertEquals(CORRELATED_DIMS, samples.getColumns());
        for (var i = 0; i < FEW_SAMPLES; i++) {
            assertArrayEquals(expected.next(), samples.getSubmatrixAsArray(i, 0, i, CORRELATED_DIMS - 1), 0.0);
        }
    }

    /**
     * Verifies that samples have the configured mean and covariance when variables are correlated.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void nextSamples_whenCorrelated_generatesValuesWithMeanAndCovariance()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());

        final var samples = randomizer.nextSamples(STATISTICS_SAMPLES);

        // subtract expected mean and estimate remaining mean and covariance
        final var residualMean = new double[CORRELATED_DIMS];
        for (var i = 0; i < STATISTICS_SAMPLES; i++) {
            for (var j = 0; j < CORRELATED_DIMS; j++) {
                final var residual = samples.getElementAt(i, j) - CORRELATED_MEAN[j];
                samples.setElementAt(i, j, residual);
                residualMean[j] += residual / STATISTICS_SAMPLES;
            }
        }
        final var estimated = samples.transposeAndReturnNew().multiplyAndReturnNew(samples);
        estimated.multiplyByScalar(1.0 / STATISTICS_SAMPLES);

        assertArrayEquals(new double[CORRELATED_DIMS], residualMean, STATISTICS_ERROR);
        assertTrue(estimated.equals(createCorrelatedCovariance(), STATISTICS_ERROR));
    }

    /**
     * Verifies that a zero number of samples is rejected.
     */
    @Test
    void nextSamples_whenZeroSamples_throwsIllegalArgumentException() {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertThrows(IllegalArgumentException.class, () -> randomizer.nextSamples(0));
    }

    /**
     * Verifies that a negative number of samples is rejected.
     */
    @Test
    void nextSamples_whenNegativeSamples_throwsIllegalArgumentException() {
        final var randomizer = new MultivariateGaussianRandomizer();

        assertThrows(IllegalArgumentException.class, () -> randomizer.nextSamples(-1));
    }

    /**
     * Verifies that a provided matrix is filled with the same values as a new one.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void nextSamples_whenResultProvided_fillsMatrix() throws WrongSizeException, InvalidCovarianceMatrixException {
        final var randomizer =
                new MultivariateGaussianRandomizer(new Random(SEED), CORRELATED_MEAN, createCorrelatedCovariance());
        final var expected = randomizer.nextSamples(FEW_SAMPLES);
        final var result = new Matrix(FEW_SAMPLES, CORRELATED_DIMS);
        randomizer.setSeed(SEED);

        randomizer.nextSamples(result);

        assertEquals(expected, result);
    }

    /**
     * Verifies that a matrix whose number of columns is not the number of dimensions is rejected.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void nextSamples_whenResultHasWrongColumns_throwsIllegalArgumentException() throws WrongSizeException {
        final var randomizer = new MultivariateGaussianRandomizer(CORRELATED_DIMS);
        final var result = new Matrix(FEW_SAMPLES, DIMS);

        assertThrows(IllegalArgumentException.class, () -> randomizer.nextSamples(result));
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

    /**
     * Creates the covariance of the fixed correlated distribution.
     *
     * @return a new covariance matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createCorrelatedCovariance() throws WrongSizeException {
        final var factor = new Matrix(CORRELATED_DIMS, CORRELATED_DIMS);
        for (var i = 0; i < CORRELATED_DIMS; i++) {
            for (var j = 0; j < CORRELATED_DIMS; j++) {
                factor.setElementAt(i, j, CORRELATED_FACTOR[i][j]);
            }
        }
        return factor.multiplyAndReturnNew(factor.transposeAndReturnNew());
    }
}
