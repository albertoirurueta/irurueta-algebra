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

import com.irurueta.algebra.AlgebraException;
import com.irurueta.algebra.CholeskyDecomposer;
import com.irurueta.algebra.Matrix;
import com.irurueta.algebra.Utils;
import com.irurueta.algebra.WrongSizeException;
import java.util.Random;

/**
 * Generates pseudo-random values following a multivariate Gaussian distribution
 * having the specified mean and covariance. By default, mean is equal to zero
 * and the covariance is equal to the identity (unitary standard deviation).
 * <p>
 * Samples are generated as {@code x = mean + L * z}, where {@code L} is the lower
 * triangular Cholesky factor of the covariance and {@code z} contains independent
 * standard Gaussian values.
 * <p>
 * Mean and covariance are copied when they are set and when they are returned, so
 * they are never shared with the caller.
 */
public class MultivariateGaussianRandomizer {

    /**
     * Error message: number of dimensions must be greater than zero.
     */
    private static final String DIMENSIONS_MUST_BE_POSITIVE = "number of dimensions must be greater than zero";

    /**
     * Error message: mean and covariance must have the same size.
     */
    private static final String MEAN_MUST_MATCH_COVARIANCE = "mean must have same covariance size";

    /**
     * Contains mean values to be used for random value generation.
     */
    private double[] mean;

    /**
     * Covariance matrix.
     */
    private Matrix covariance;

    /**
     * Lower triangular Cholesky decomposition of covariance matrix.
     */
    private Matrix l;

    /**
     * Generates the independent standard Gaussian values (zero mean and unitary
     * standard deviation) that are transformed into multivariate samples.
     */
    private final GaussianRandomizer gaussianRandomizer;

    /**
     * Constructor.
     * Uses one dimension, zero mean and unitary variance.
     */
    public MultivariateGaussianRandomizer() {
        this(new Random());
    }

    /**
     * Constructor.
     * Because neither mean nor covariance are provided, one dimension, zero mean
     * and unitary variance will be used instead.
     *
     * @param internalRandom internal random instance in charge of generating
     *                       pseudo-random values.
     * @throws NullPointerException thrown if provided internal random is null.
     */
    public MultivariateGaussianRandomizer(final Random internalRandom) {
        this(internalRandom, 1);
    }

    /**
     * Constructor.
     * Uses zero mean and identity covariance.
     *
     * @param dims number of dimensions.
     * @throws IllegalArgumentException if provided number of dimensions is zero or
     *                                  negative.
     */
    public MultivariateGaussianRandomizer(final int dims) {
        this(new Random(), dims);
    }

    /**
     * Constructor.
     * Uses zero mean and identity covariance.
     *
     * @param internalRandom internal random instance in charge of generating
     *                       pseudo-random values.
     * @param dims           number of dimensions.
     * @throws IllegalArgumentException if provided number of dimensions is zero or
     *                                  negative.
     * @throws NullPointerException     thrown if provided internal random is null.
     */
    public MultivariateGaussianRandomizer(final Random internalRandom, final int dims) {
        gaussianRandomizer = new GaussianRandomizer(internalRandom);
        if (dims <= 0) {
            throw new IllegalArgumentException(DIMENSIONS_MUST_BE_POSITIVE);
        }

        mean = new double[dims];
        try {
            covariance = Matrix.identity(dims, dims);
            l = Matrix.identity(dims, dims);
        } catch (final WrongSizeException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * Constructor.
     *
     * @param mean       mean to be set.
     * @param covariance covariance to be set.
     * @throws WrongSizeException               if mean length is not compatible with
     *                                          covariance size. Mean length must be equal to size of square covariance
     *                                          matrix.
     * @throws InvalidCovarianceMatrixException if provided covariance matrix is
     *                                          not finite, symmetric and positive definite.
     */
    public MultivariateGaussianRandomizer(final double[] mean, final Matrix covariance)
            throws WrongSizeException, InvalidCovarianceMatrixException {
        this(new Random(), mean, covariance);
    }

    /**
     * Constructor.
     *
     * @param internalRandom internal random instance in charge of generating
     *                       pseudo-random values.
     * @param mean           mean to be set.
     * @param covariance     covariance to be set.
     * @throws WrongSizeException               if mean length is not compatible with
     *                                          covariance size. Mean length must be equal to size of square covariance
     *                                          matrix.
     * @throws InvalidCovarianceMatrixException if provided covariance matrix is
     *                                          not finite, symmetric and positive definite.
     * @throws NullPointerException             thrown if provided internal random is null.
     */
    public MultivariateGaussianRandomizer(
            final Random internalRandom, final double[] mean, final Matrix covariance) throws WrongSizeException,
            InvalidCovarianceMatrixException {
        gaussianRandomizer = new GaussianRandomizer(internalRandom);
        setMeanAndCovariance(mean, covariance);
    }

    /**
     * Constructor.
     *
     * @param distribution distribution whose mean and covariance will be used.
     * @throws WrongSizeException               if mean and covariance of provided
     *                                          distribution have different sizes.
     * @throws InvalidCovarianceMatrixException if covariance of provided distribution
     *                                          is not finite, symmetric and positive definite.
     * @throws NullPointerException             if provided distribution is null.
     */
    public MultivariateGaussianRandomizer(final MultivariateNormalDist distribution)
            throws WrongSizeException, InvalidCovarianceMatrixException {
        this(new Random(), distribution);
    }

    /**
     * Constructor.
     *
     * @param internalRandom internal random instance in charge of generating
     *                       pseudo-random values.
     * @param distribution   distribution whose mean and covariance will be used.
     * @throws WrongSizeException               if mean and covariance of provided
     *                                          distribution have different sizes.
     * @throws InvalidCovarianceMatrixException if covariance of provided distribution
     *                                          is not finite, symmetric and positive definite.
     * @throws NullPointerException             if provided internal random or distribution
     *                                          is null.
     */
    public MultivariateGaussianRandomizer(final Random internalRandom, final MultivariateNormalDist distribution)
            throws WrongSizeException, InvalidCovarianceMatrixException {
        this(internalRandom, distribution.getMean(), distribution.getCovariance());
    }

    /**
     * Returns internal instance in charge of generating pseudo-random values.
     *
     * @return instance in charge of generating pseudo-random values.
     */
    public Random getInternalRandom() {
        return gaussianRandomizer.getInternalRandom();
    }

    /**
     * Sets internal instance in charge of generating pseudo-random values. Secure
     * instances can be used if the generated values need to be ensured "more"
     * random at the expense of higher computational cost.
     *
     * @param internalRandom instance in charge of generating pseudo-random values.
     * @throws NullPointerException if provided value is null.
     */
    public void setInternalRandom(final Random internalRandom) {
        gaussianRandomizer.setInternalRandom(internalRandom);
    }

    /**
     * Sets the seed of the internal random instance.
     * Whenever the same seed is used with the same mean and covariance, the
     * generated sequence of samples will be the same (unless the internal instance
     * is a {@link java.security.SecureRandom}).
     *
     * @param seed value to be used as seed.
     * @throws UnsupportedOperationException if the internal random instance does not
     *                                       support setting a seed, such as
     *                                       {@link java.util.concurrent.ThreadLocalRandom}.
     */
    public void setSeed(final long seed) {
        gaussianRandomizer.setSeed(seed);
    }

    /**
     * Returns number of dimensions of generated samples.
     *
     * @return number of dimensions.
     */
    public int getDimensions() {
        return mean.length;
    }

    /**
     * Returns mean value to be used for Gaussian random value generation.
     *
     * @return a copy of the mean value.
     */
    public double[] getMean() {
        return mean.clone();
    }

    /**
     * Sets mean value to be used for Gaussian random value generation, and keeps
     * current covariance.
     * To change the number of dimensions use
     * {@link #setMeanAndCovariance(double[], Matrix)} instead.
     *
     * @param mean mean to be set. Its values are copied.
     * @throws WrongSizeException if mean length is not equal to current number of
     *                            dimensions. This instance is left unmodified.
     */
    public void setMean(final double[] mean) throws WrongSizeException {
        if (mean.length != this.mean.length) {
            throw new WrongSizeException(MEAN_MUST_MATCH_COVARIANCE);
        }
        this.mean = mean.clone();
    }

    /**
     * Returns covariance to be used for Gaussian random value generation.
     *
     * @return a copy of the covariance.
     */
    public Matrix getCovariance() {
        return new Matrix(covariance);
    }

    /**
     * Sets covariance to be used for Gaussian random value generation, and keeps
     * current mean.
     * To change the number of dimensions use
     * {@link #setMeanAndCovariance(double[], Matrix)} instead.
     * If an exception is thrown, this instance is left unmodified.
     *
     * @param covariance covariance to be set. Its values are copied.
     * @throws WrongSizeException               if covariance is not a square matrix having
     *                                          the current number of dimensions.
     * @throws InvalidCovarianceMatrixException if provided covariance matrix is
     *                                          not finite, symmetric and positive definite.
     */
    public void setCovariance(final Matrix covariance) throws WrongSizeException, InvalidCovarianceMatrixException {
        setMeanAndCovariance(mean, covariance);
    }

    /**
     * Sets mean and covariance to generate multivariate Gaussian random values.
     * If an exception is thrown, this instance is left unmodified.
     *
     * @param newMean       mean to be set. Its values are copied.
     * @param newCovariance covariance to be set. Its values are copied.
     * @throws WrongSizeException               if mean length is not compatible with
     *                                          covariance size. Mean length must be equal to size of square covariance
     *                                          matrix.
     * @throws InvalidCovarianceMatrixException if provided covariance matrix is
     *                                          not finite, symmetric and positive definite.
     */
    public final void setMeanAndCovariance(final double[] newMean, final Matrix newCovariance)
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var length = newMean.length;
        if (newCovariance.getRows() != length || newCovariance.getColumns() != length) {
            throw new WrongSizeException(MEAN_MUST_MATCH_COVARIANCE);
        }

        final var newL = choleskyFactor(newCovariance);

        mean = newMean.clone();
        covariance = new Matrix(newCovariance);
        l = newL;
    }

    /**
     * Returns the distribution followed by generated values.
     *
     * @return a new distribution having a copy of current mean and covariance.
     */
    public MultivariateNormalDist getDistribution() {
        final var result = new MultivariateNormalDist();
        getDistribution(result);
        return result;
    }

    /**
     * Stores current mean and covariance into provided distribution.
     *
     * @param result distribution where a copy of current mean and covariance will be
     *               stored.
     * @throws NullPointerException if provided distribution is null.
     */
    public void getDistribution(final MultivariateNormalDist result) {
        try {
            // covariance has already been validated
            result.setMeanAndCovariance(getMean(), covariance, false);
        } catch (final InvalidCovarianceMatrixException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * Sets mean and covariance from provided distribution. The number of dimensions
     * might change.
     * Later changes in provided distribution do not affect this instance.
     * If an exception is thrown, this instance is left unmodified.
     *
     * @param distribution distribution whose mean and covariance will be used.
     * @throws WrongSizeException               if mean and covariance of provided
     *                                          distribution have different sizes.
     * @throws InvalidCovarianceMatrixException if covariance of provided distribution
     *                                          is not finite, symmetric and positive definite, which can happen if
     *                                          its validation was disabled.
     * @throws NullPointerException             if provided distribution is null.
     */
    public void setDistribution(final MultivariateNormalDist distribution)
            throws WrongSizeException, InvalidCovarianceMatrixException {
        setMeanAndCovariance(distribution.getMean(), distribution.getCovariance());
    }

    /**
     * Generate next set of multivariate Gaussian random values having current
     * mean and covariance of this instance.
     *
     * @param values array where generated random values will be stored.
     * @throws IllegalArgumentException if provided array length does not have the same length
     *                                  as provided mean array.
     */
    public void next(final double[] values) {
        final var n = values.length;

        if (n != mean.length) {
            throw new IllegalArgumentException("values must have mean length");
        }

        // generate initial Gaussian values with zero mean and unitary standard
        // deviation
        final var tmp = new double[n];
        gaussianRandomizer.fill(tmp);

        // multiply square root of covariance (its Lower triangular Cholesky
        // decomposition) by the generated values and add mean
        for (var i = 0; i < n; i++) {
            values[i] = 0.0;

            // only evaluate lower triangular portion
            for (var j = 0; j <= i; j++) {
                values[i] += l.getElementAt(i, j) * tmp[j];
            }

            // add mean
            values[i] += mean[i];
        }
    }

    /**
     * Generate next set of multivariate Gaussian random values having current
     * mean and covariance of this instance.
     *
     * @return a new array containing generated random values.
     */
    public double[] next() {
        final var values = new double[mean.length];
        next(values);
        return values;
    }

    /**
     * Generates several samples having current mean and covariance of this instance.
     * Generated values are the same as the ones obtained by calling {@link #next()}
     * once per sample.
     *
     * @param samples number of samples to generate.
     * @return a new matrix containing one sample on each row, and as many columns as
     * the number of dimensions.
     * @throws IllegalArgumentException if provided number of samples is zero or
     *                                  negative.
     */
    public Matrix nextSamples(final int samples) {
        if (samples <= 0) {
            throw new IllegalArgumentException("number of samples must be greater than zero");
        }

        try {
            final var result = new Matrix(samples, mean.length);
            nextSamples(result);
            return result;
        } catch (final WrongSizeException e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * Fills provided matrix with samples having current mean and covariance of this
     * instance. One sample is generated for each row of the matrix.
     * Generated values are the same as the ones obtained by calling {@link #next()}
     * once per sample.
     *
     * @param result matrix where samples will be stored.
     * @throws IllegalArgumentException if the number of columns of provided matrix is
     *                                  not equal to the number of dimensions.
     */
    public void nextSamples(final Matrix result) {
        final var dims = mean.length;
        if (result.getColumns() != dims) {
            throw new IllegalArgumentException("number of columns must be equal to the number of dimensions");
        }

        final var values = new double[dims];
        final var samples = result.getRows();
        for (var i = 0; i < samples; i++) {
            next(values);
            for (var j = 0; j < dims; j++) {
                result.setElementAt(i, j, values[j]);
            }
        }
    }

    /**
     * Validates provided covariance and computes its Cholesky factor.
     *
     * @param covariance covariance to be decomposed. Must be square.
     * @return lower triangular Cholesky factor.
     * @throws InvalidCovarianceMatrixException if provided covariance matrix is
     *                                          not finite, symmetric and positive definite.
     */
    private static Matrix choleskyFactor(final Matrix covariance) throws InvalidCovarianceMatrixException {
        if (!Utils.isFinite(covariance)) {
            throw new InvalidCovarianceMatrixException("covariance matrix must only contain finite values");
        }

        try {
            final var decomposer = new CholeskyDecomposer(covariance);
            decomposer.decompose();
            if (!decomposer.isSPD()) {
                throw new InvalidCovarianceMatrixException(
                        "covariance matrix must be symmetric positive definite (non singular)");
            }
            return decomposer.getL();
        } catch (final AlgebraException e) {
            throw new IllegalStateException(e);
        }
    }
}
