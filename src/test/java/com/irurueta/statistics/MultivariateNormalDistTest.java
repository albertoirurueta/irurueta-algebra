/*
 * Copyright (C) 2015 Alberto Irurueta Carro (alberto@irurueta.com)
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
import com.irurueta.algebra.ArrayUtils;
import com.irurueta.algebra.DecomposerHelper;
import com.irurueta.algebra.Matrix;
import com.irurueta.algebra.NotReadyException;
import com.irurueta.algebra.Utils;
import com.irurueta.algebra.WrongSizeException;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.mockito.Mockito.withSettings;

/**
 * Unit tests for {@link MultivariateNormalDist}.
 */
class MultivariateNormalDistTest {

    /**
     * Minimum value of randomly generated values.
     */
    private static final double MIN_RANDOM_VALUE = -100.0;

    /**
     * Maximum value of randomly generated values.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Absolute error tolerated in comparisons.
     */
    private static final double ABSOLUTE_ERROR = 1e-6;

    /**
     * Larger absolute error tolerated when comparing against tabulated values.
     */
    private static final double LARGE_ABSOLUTE_ERROR = 1e-3;

    /**
     * Number of samples used in Monte Carlo propagation checks.
     */
    private static final int N_SAMPLES = 1000000;

    /**
     * Relative error tolerated in Monte Carlo checks.
     */
    private static final double RELATIVE_ERROR = 0.05;

    /**
     * Number of dimensions of the generated distributions.
     */
    private static final int DIMS = 2;

    /**
     * Length of an array that is shorter than the number of dimensions.
     */
    private static final int SHORT_LENGTH = 1;

    /**
     * Length of an array that is longer than the number of dimensions.
     */
    private static final int LONG_LENGTH = 3;

    /**
     * Number of columns of a non-square matrix.
     */
    private static final int WRONG_COLUMNS = 3;

    /**
     * Factor applied to the covariance to keep it small when propagating.
     */
    private static final double SMALL_COVARIANCE_FACTOR = 1e-4;

    /**
     * Coefficient of the linear term of the propagated function.
     */
    private static final double LINEAR_COEFFICIENT = 5.0;

    /**
     * Probability of a quadrant for a 2D distribution evaluated at its mean.
     */
    private static final double QUADRANT_PROBABILITY = 0.25;

    /**
     * Probability of the standard normal distribution at its mean, used as a factor.
     */
    private static final double HALF = 0.5;

    /**
     * Exponent factor of the p.d.f. of a multivariate normal distribution.
     */
    private static final double MINUS_HALF = -0.5;

    /**
     * Standard deviation offsets from the mean at which the c.d.f. is checked.
     */
    private static final double[] STD_OFFSETS = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0};

    /**
     * Tabulated standard normal c.d.f. values at {@link #STD_OFFSETS}.
     */
    private static final double[] STD_CDF = {0.00135, 0.02275, 0.15866, 0.5, 0.84134, 0.97725, 0.99865};

    /**
     * Verifies that the default constructor creates a one dimensional standard distribution.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenNoArguments_createsStandardOneDimensionalDistribution() throws WrongSizeException {
        final var dist = new MultivariateNormalDist();

        assertArrayEquals(new double[1], dist.getMean(), 0.0);
        assertEquals(Matrix.identity(1, 1), dist.getCovariance());
        assertTrue(dist.isReady());
        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that the constructor with dimensions creates a standard distribution of that size.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void constructor_whenDimensions_createsStandardDistribution() throws WrongSizeException {
        final var dist = new MultivariateNormalDist(DIMS);

        assertArrayEquals(new double[DIMS], dist.getMean(), 0.0);
        assertEquals(Matrix.identity(DIMS, DIMS), dist.getCovariance());
        assertTrue(dist.isReady());
        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that a non positive number of dimensions is rejected.
     */
    @Test
    void constructor_whenZeroDimensions_throwsIllegalArgumentException() {
        assertThrows(IllegalArgumentException.class, () -> new MultivariateNormalDist(0));
    }

    /**
     * Verifies that the constructor with mean and covariance keeps both values.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenMeanAndCovariance_keepsMeanAndCovariance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createCovariance();

        final var dist = new MultivariateNormalDist(mean, cov);

        assertArrayEquals(mean, dist.getMean(), 0.0);
        assertEquals(cov, dist.getCovariance());
        assertTrue(dist.isReady());
        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that a mean whose length does not match the covariance is rejected.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void constructor_whenMeanLengthDoesNotMatchCovariance_throwsIllegalArgumentException()
            throws AlgebraException {
        final var cov = createCovariance();

        assertThrows(IllegalArgumentException.class, () -> new MultivariateNormalDist(new double[0], cov));
        assertThrows(IllegalArgumentException.class, () -> new MultivariateNormalDist(new double[LONG_LENGTH], cov));
    }

    /**
     * Verifies that a covariance that is not symmetric positive definite or not square is rejected.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void constructor_whenInvalidCovariance_throwsInvalidCovarianceMatrixException() throws AlgebraException {
        final var mean = createMean();
        final var wrong = DecomposerHelper.getLeftLowerTriangulatorFactor(DIMS);
        final var wrong2 = DecomposerHelper.getSingularMatrixInstance(DIMS, DIMS);
        final var wrong3 = new Matrix(DIMS, WRONG_COLUMNS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> new MultivariateNormalDist(mean, wrong));
        assertThrows(InvalidCovarianceMatrixException.class, () -> new MultivariateNormalDist(mean, wrong2));
        assertThrows(InvalidCovarianceMatrixException.class, () -> new MultivariateNormalDist(mean, wrong3));
    }

    /**
     * Verifies that the constructor can skip the covariance validation.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenValidationDisabled_keepsMeanAndCovariance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createCovariance();

        final var dist = new MultivariateNormalDist(mean, cov, false);

        assertArrayEquals(mean, dist.getMean(), 0.0);
        assertEquals(cov, dist.getCovariance());
        assertTrue(dist.isReady());
        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that the default mean is a zero vector.
     */
    @Test
    void getMean_whenDefaultConstructor_returnsZeroVector() {
        final var dist = new MultivariateNormalDist();

        assertArrayEquals(new double[1], dist.getMean(), 0.0);
    }

    /**
     * Verifies that a new mean replaces the current one.
     */
    @Test
    void setMean_whenValidArray_updatesMean() {
        final var dist = new MultivariateNormalDist();
        final var mean = createMean();

        dist.setMean(mean);

        assertArrayEquals(mean, dist.getMean(), 0.0);
    }

    /**
     * Verifies that an empty mean is rejected.
     */
    @Test
    void setMean_whenEmptyArray_throwsIllegalArgumentException() {
        final var dist = new MultivariateNormalDist();

        assertThrows(IllegalArgumentException.class, () -> dist.setMean(new double[0]));
    }

    /**
     * Verifies that the default covariance is the identity.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void getCovariance_whenDefaultConstructor_returnsIdentity() throws WrongSizeException {
        final var dist = new MultivariateNormalDist();

        assertEquals(dist.getCovariance(), Matrix.identity(1, 1));
    }

    /**
     * Verifies that a valid covariance replaces the current one and can be copied into a result matrix.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setCovariance_whenValidMatrix_updatesCovariance() throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist();
        final var cov = createCovariance();

        dist.setCovariance(cov);

        assertEquals(cov, dist.getCovariance());
        final var cov2 = new Matrix(DIMS, DIMS);
        dist.getCovariance(cov2);
        assertEquals(cov, cov2);
    }

    /**
     * Verifies that a valid covariance can be set without validation.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setCovariance_whenValidationDisabled_updatesCovariance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist();
        final var cov = createCovariance();

        dist.setCovariance(cov, false);

        assertEquals(cov, dist.getCovariance());
    }

    /**
     * Verifies that invalid covariance matrices are rejected.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void setCovariance_whenInvalidMatrix_throwsInvalidCovarianceMatrixException() throws AlgebraException {
        final var dist = new MultivariateNormalDist();
        final var wrong = DecomposerHelper.getLeftLowerTriangulatorFactor(DIMS);
        final var wrong2 = DecomposerHelper.getSingularMatrixInstance(DIMS, DIMS);
        final var wrong3 = new Matrix(WRONG_COLUMNS, DIMS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setCovariance(wrong));
        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setCovariance(wrong2));
        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setCovariance(wrong3));
    }

    /**
     * Verifies that the default mean and covariance are standard values before setting new ones.
     *
     * @throws WrongSizeException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenDefaultConstructor_hasDefaultValuesBeforeSetting() throws WrongSizeException {
        final var dist = new MultivariateNormalDist();

        assertArrayEquals(new double[1], dist.getMean(), 0.0);
        assertEquals(dist.getCovariance(), Matrix.identity(1, 1));
    }

    /**
     * Verifies that valid mean and covariance replace the current ones, with and without validation.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void setMeanAndCovariance_whenValidValues_updatesMeanAndCovariance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist();
        final var mean = createMean();
        final var cov = createCovariance();

        dist.setMeanAndCovariance(mean, cov);

        assertArrayEquals(mean, dist.getMean(), 0.0);
        assertEquals(cov, dist.getCovariance());

        dist.setMeanAndCovariance(mean, cov, false);

        assertArrayEquals(mean, dist.getMean(), 0.0);
        assertEquals(cov, dist.getCovariance());
    }

    /**
     * Verifies that a mean whose length does not match the covariance is rejected.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenMeanLengthDoesNotMatch_throwsIllegalArgumentException()
            throws AlgebraException {
        final var dist = new MultivariateNormalDist();
        final var cov = createCovariance();

        assertThrows(IllegalArgumentException.class, () -> dist.setMeanAndCovariance(new double[0], cov));
        assertThrows(IllegalArgumentException.class,
                () -> dist.setMeanAndCovariance(new double[LONG_LENGTH], cov));
    }

    /**
     * Verifies that invalid covariance matrices are rejected.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void setMeanAndCovariance_whenInvalidCovariance_throwsInvalidCovarianceMatrixException()
            throws AlgebraException {
        final var dist = new MultivariateNormalDist();
        final var mean = createMean();
        final var wrong = DecomposerHelper.getLeftLowerTriangulatorFactor(DIMS);
        final var wrong2 = DecomposerHelper.getSingularMatrixInstance(DIMS, DIMS);
        final var wrong3 = new Matrix(DIMS, WRONG_COLUMNS);

        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setMeanAndCovariance(mean, wrong));
        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setMeanAndCovariance(mean, wrong2));
        assertThrows(InvalidCovarianceMatrixException.class, () -> dist.setMeanAndCovariance(mean, wrong3));
    }

    /**
     * Verifies that a symmetric positive definite matrix is a valid covariance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenSymmetricPositiveDefinite_returnsTrue() throws AlgebraException {
        assertTrue(MultivariateNormalDist.isValidCovariance(createCovariance()));
    }

    /**
     * Verifies that non symmetric, singular and non square matrices are not valid covariances.
     *
     * @throws AlgebraException if a matrix cannot be created.
     */
    @Test
    void isValidCovariance_whenInvalidMatrix_returnsFalse() throws AlgebraException {
        final var wrong = DecomposerHelper.getLeftLowerTriangulatorFactor(DIMS);
        final var wrong2 = DecomposerHelper.getSingularMatrixInstance(DIMS, DIMS);
        final var wrong3 = new Matrix(DIMS, WRONG_COLUMNS);

        assertFalse(MultivariateNormalDist.isValidCovariance(wrong));
        assertFalse(MultivariateNormalDist.isValidCovariance(wrong2));
        assertFalse(MultivariateNormalDist.isValidCovariance(wrong3));
    }

    /**
     * Verifies that a default distribution is ready.
     */
    @Test
    void isReady_whenDefaultConstructor_returnsTrue() {
        final var dist = new MultivariateNormalDist();

        assertTrue(dist.isReady());
    }

    /**
     * Verifies that a distribution whose mean does not match its covariance is not ready.
     */
    @Test
    void isReady_whenMeanDoesNotMatchCovariance_returnsFalse() {
        final var dist = new MultivariateNormalDist();

        dist.setMean(new double[DIMS]);

        assertFalse(dist.isReady());
    }

    /**
     * Verifies that the p.d.f. matches its analytic expression.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void p_whenValidPoint_returnsProbabilityDensity() throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var x = createMean();
        final var cov = createCovariance();

        final var dist = new MultivariateNormalDist(mean, cov);

        assertEquals(1.0 / (Math.sqrt(Math.pow(2.0 * Math.PI, DIMS) * Utils.det(cov)))
                * Math.exp(MINUS_HALF * ((Matrix.newFromArray(x).subtractAndReturnNew(Matrix.newFromArray(mean)))
                .transposeAndReturnNew().multiplyAndReturnNew(Utils.inverse(cov)).multiplyAndReturnNew(
                        Matrix.newFromArray(x).subtractAndReturnNew(Matrix.newFromArray(mean))))
                .getElementAtIndex(0)), dist.p(x), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that a point of the wrong length is rejected.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void p_whenWrongPointLength_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        assertThrows(IllegalArgumentException.class, () -> dist.p(new double[SHORT_LENGTH]));
    }

    /**
     * Verifies that a distribution that is not ready cannot evaluate the p.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void p_whenNotReady_throwsNotReadyException() throws AlgebraException, InvalidCovarianceMatrixException {
        final var x = createMean();
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        dist.setMean(new double[SHORT_LENGTH]);

        assertThrows(NotReadyException.class, () -> dist.p(x));
    }

    /**
     * Verifies that the c.d.f. at the mean of a 2D distribution is a quarter, with and without basis.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenPointIsMean_returnsQuarter() throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var dist = new MultivariateNormalDist(mean, createCovariance());

        assertEquals(QUADRANT_PROBABILITY, dist.cdf(mean), ABSOLUTE_ERROR);

        final var basis = new Matrix(DIMS, DIMS);
        assertEquals(QUADRANT_PROBABILITY, dist.cdf(mean, basis), ABSOLUTE_ERROR);
        assertEquals(basis, dist.getCovarianceBasis());
    }

    /**
     * Verifies that a point of the wrong length is rejected.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenWrongPointLength_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var basis = new Matrix(DIMS, DIMS);

        assertThrows(IllegalArgumentException.class, () -> dist.cdf(new double[SHORT_LENGTH]));
        assertThrows(IllegalArgumentException.class, () -> dist.cdf(new double[LONG_LENGTH], basis));
    }

    /**
     * Verifies the c.d.f. for points displaced along the first basis vector of the covariance.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenPointsAlongFirstBasis_matchesStandardNormal()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var dist = new MultivariateNormalDist(mean, createCovariance());
        dist.processCovariance();
        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();
        assertNotNull(variances);
        final var v1 = basis.getSubmatrixAsArray(0, 0, DIMS - 1, 0);

        for (var i = 0; i < STD_OFFSETS.length; i++) {
            final var x = ArrayUtils.sumAndReturnNew(mean, ArrayUtils.multiplyByScalarAndReturnNew(v1,
                    STD_OFFSETS[i] * Math.sqrt(variances[0])));
            assertEquals(STD_CDF[i] * HALF, dist.cdf(x), LARGE_ABSOLUTE_ERROR);
        }
    }

    /**
     * Verifies the c.d.f. for points displaced along the second basis vector of the covariance.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenPointsAlongSecondBasis_matchesStandardNormal()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var dist = new MultivariateNormalDist(mean, createCovariance());
        dist.processCovariance();
        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();
        assertNotNull(variances);
        final var v2 = basis.getSubmatrixAsArray(0, 1, DIMS - 1, 1);

        for (var i = 0; i < STD_OFFSETS.length; i++) {
            final var x = ArrayUtils.sumAndReturnNew(mean, ArrayUtils.multiplyByScalarAndReturnNew(v2,
                    STD_OFFSETS[i] * Math.sqrt(variances[1])));
            assertEquals(HALF * STD_CDF[i], dist.cdf(x), LARGE_ABSOLUTE_ERROR);
        }
    }

    /**
     * Verifies the c.d.f. for points displaced along both basis vectors of the covariance.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenPointsAlongBothBasis_matchesProductOfStandardNormals()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var dist = new MultivariateNormalDist(mean, createCovariance());
        dist.processCovariance();
        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();
        assertNotNull(variances);
        final var v1 = basis.getSubmatrixAsArray(0, 0, DIMS - 1, 0);
        final var v2 = basis.getSubmatrixAsArray(0, 1, DIMS - 1, 1);

        for (var i = 0; i < STD_OFFSETS.length; i++) {
            final var x = ArrayUtils.sumAndReturnNew(ArrayUtils.sumAndReturnNew(mean,
                    ArrayUtils.multiplyByScalarAndReturnNew(v1, STD_OFFSETS[i] * Math.sqrt(variances[0]))),
                    ArrayUtils.multiplyByScalarAndReturnNew(v2, STD_OFFSETS[i] * Math.sqrt(variances[1])));
            assertEquals(STD_CDF[i] * STD_CDF[i], dist.cdf(x), LARGE_ABSOLUTE_ERROR);
        }
    }

    /**
     * Verifies that a distribution that is not ready cannot evaluate the c.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void cdf_whenNotReady_throwsNotReadyException() throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var dist = new MultivariateNormalDist(mean, createCovariance());
        final var basis = new Matrix(DIMS, DIMS);
        dist.setMean(new double[SHORT_LENGTH]);

        assertThrows(NotReadyException.class, () -> dist.cdf(mean));
        assertThrows(NotReadyException.class, () -> dist.cdf(mean, basis));
    }

    /**
     * Verifies that the joint probability is the product of the probabilities.
     */
    @Test
    void jointProbability_whenProbabilities_returnsProduct() {
        final var randomizer = new UniformRandomizer();
        final var p = new double[DIMS];
        randomizer.fill(p);

        final var jointProbability = MultivariateNormalDist.jointProbability(p);

        assertTrue(jointProbability >= 0.0 && jointProbability <= 1.0);
        assertEquals(p[0] * p[1], jointProbability, 0.0);
    }

    /**
     * Verifies that the inverse c.d.f. of an array of probabilities is consistent with the c.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenProbabilityArray_returnsPointWithThatCdf()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();

        assertEquals(dist.cdf(dist.invcdf(p)), MultivariateNormalDist.jointProbability(p), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the inverse c.d.f. of an array of probabilities provides the covariance basis.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenProbabilityArrayAndBasis_returnsPointAndBasis()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();
        final var basis = new Matrix(DIMS, DIMS);

        assertEquals(dist.cdf(dist.invcdf(p, basis)), MultivariateNormalDist.jointProbability(p), ABSOLUTE_ERROR);
        assertEquals(dist.getCovarianceBasis(), basis);
    }

    /**
     * Verifies that the inverse c.d.f. of an array of probabilities can be stored in a result array.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenProbabilityArrayAndResult_storesPointInResult()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();
        final var result = new double[DIMS];

        dist.invcdf(p, result);

        assertEquals(dist.cdf(result), MultivariateNormalDist.jointProbability(p), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the inverse c.d.f. of an array of probabilities can be stored in a result array together
     * with the covariance basis.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenProbabilityArrayResultAndBasis_storesPointAndBasis()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();
        final var result = new double[DIMS];
        final var basis = new Matrix(DIMS, DIMS);

        dist.invcdf(p, result, basis);

        assertEquals(dist.cdf(result), MultivariateNormalDist.jointProbability(p), ABSOLUTE_ERROR);
        assertEquals(dist.getCovarianceBasis(), basis);
    }

    /**
     * Verifies that arrays of the wrong length are rejected by the array based inverse c.d.f. methods.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenWrongArrayLengths_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();
        final var result = new double[DIMS];
        final var basis = new Matrix(DIMS, DIMS);

        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(new double[SHORT_LENGTH]));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(new double[SHORT_LENGTH], basis));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(new double[SHORT_LENGTH], result));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(p, new double[SHORT_LENGTH]));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(new double[SHORT_LENGTH], result, basis));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(p, new double[SHORT_LENGTH], basis));
    }

    /**
     * Verifies that a distribution that is not ready cannot evaluate the array based inverse c.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenProbabilityArrayAndNotReady_throwsNotReadyException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var p = createProbabilities();
        final var result = new double[DIMS];
        final var basis = new Matrix(DIMS, DIMS);
        dist.setMean(new double[SHORT_LENGTH]);

        assertThrows(NotReadyException.class, () -> dist.invcdf(p));
        assertThrows(NotReadyException.class, () -> dist.invcdf(p, basis));
        assertThrows(NotReadyException.class, () -> dist.invcdf(p, result));
        assertThrows(NotReadyException.class, () -> dist.invcdf(p, result, basis));
    }

    /**
     * Verifies that the inverse c.d.f. of a single probability is consistent with the c.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenSingleProbability_returnsPointWithThatCdf()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var x = dist.invcdf(createJointProbabilities());

        assertArrayEquals(x, dist.invcdf(dist.cdf(x)), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the inverse c.d.f. of a single probability provides the covariance basis.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenSingleProbabilityAndBasis_returnsPointAndBasis()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var x = dist.invcdf(createJointProbabilities());
        final var basis = new Matrix(DIMS, DIMS);

        assertArrayEquals(x, dist.invcdf(dist.cdf(x), basis), ABSOLUTE_ERROR);
        assertEquals(dist.getCovarianceBasis(), basis);
    }

    /**
     * Verifies that the inverse c.d.f. of a single probability can be stored in a result array.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenSingleProbabilityAndResult_storesPointInResult()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var x = dist.invcdf(createJointProbabilities());
        final var result = new double[DIMS];

        dist.invcdf(dist.cdf(x), result);

        assertArrayEquals(x, result, ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the inverse c.d.f. of a single probability can be stored in a result array together with
     * the covariance basis.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenSingleProbabilityResultAndBasis_storesPointAndBasis()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var x = dist.invcdf(createJointProbabilities());
        final var result = new double[DIMS];
        final var basis = new Matrix(DIMS, DIMS);

        final var cdf = dist.cdf(x);
        dist.invcdf(cdf, result, basis);

        assertArrayEquals(x, result, ABSOLUTE_ERROR);
        assertEquals(dist.getCovarianceBasis(), basis);
    }

    /**
     * Verifies that probabilities outside of the open interval (0, 1) and results of the wrong length are rejected.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenInvalidSingleProbabilityOrResultLength_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var x = dist.invcdf(createJointProbabilities());
        final var basis = new Matrix(DIMS, DIMS);

        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(0.0));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(1.0));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(0.0, basis));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(1.0, basis));
        assertThrows(IllegalArgumentException.class, () -> dist.invcdf(dist.cdf(x), new double[SHORT_LENGTH]));
        assertThrows(IllegalArgumentException.class,
                () -> dist.invcdf(dist.cdf(x), new double[SHORT_LENGTH], basis));
    }

    /**
     * Verifies that a distribution that is not ready cannot evaluate the single probability inverse c.d.f.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void invcdf_whenSingleProbabilityAndNotReady_throwsNotReadyException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var cdf = dist.cdf(dist.invcdf(createJointProbabilities()));
        final var result = new double[DIMS];
        final var basis = new Matrix(DIMS, DIMS);
        dist.setMean(new double[SHORT_LENGTH]);

        assertThrows(NotReadyException.class, () -> dist.invcdf(cdf));
        assertThrows(NotReadyException.class, () -> dist.invcdf(cdf, basis));
        assertThrows(NotReadyException.class, () -> dist.invcdf(cdf, result));
        assertThrows(NotReadyException.class, () -> dist.invcdf(cdf, result, basis));
    }

    /**
     * Verifies the Mahalanobis distances of a 2D distribution.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void mahalanobisDistance_whenTwoDimensions_matchesAnalyticValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var x = createMean();
        final var cov = createCovariance();

        final var dist = new MultivariateNormalDist(mean, cov);

        final var meanMatrix = Matrix.newFromArray(mean);
        final var xMatrix = Matrix.newFromArray(x);
        final var diffMatrix = xMatrix.subtractAndReturnNew(meanMatrix);
        final var transDiffMatrix = diffMatrix.transposeAndReturnNew();
        final var invCov = Utils.inverse(cov);

        final var value = transDiffMatrix.multiplyAndReturnNew(invCov).multiplyAndReturnNew(diffMatrix);
        assertEquals(1, value.getRows());
        assertEquals(1, value.getColumns());

        assertEquals(value.getElementAtIndex(0), dist.squaredMahalanobisDistance(x), ABSOLUTE_ERROR);
        assertEquals(Math.sqrt(value.getElementAt(0, 0)), dist.mahalanobisDistance(x), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the Mahalanobis distance of a 1D distribution matches the one of a normal distribution.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void mahalanobisDistance_whenOneDimension_matchesNormalDistribution()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var randomizer = new UniformRandomizer();
        final var mean = new double[1];
        randomizer.fill(mean, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var x = new double[1];
        randomizer.fill(x, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var cov = DecomposerHelper.getSymmetricMatrix(1);

        final var dist = new MultivariateNormalDist(mean, cov);

        assertEquals(dist.squaredMahalanobisDistance(x), Math.pow(NormalDist.mahalanobisDistance(x[0], mean[0],
                Math.sqrt(cov.getElementAtIndex(0))), 2.0), ABSOLUTE_ERROR);
        assertEquals(dist.mahalanobisDistance(x), NormalDist.mahalanobisDistance(x[0], mean[0],
                Math.sqrt(cov.getElementAtIndex(0))), ABSOLUTE_ERROR);
    }

    /**
     * Verifies that the covariance basis and variances are not available before processing the covariance.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void getCovarianceBasis_whenCovarianceNotProcessed_returnsNull()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that processing the covariance makes the basis and variances available.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void processCovariance_whenCalled_makesBasisAndVariancesAvailable()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        dist.processCovariance();

        assertNotNull(dist.getCovarianceBasis());
        assertNotNull(dist.getVariances());
    }

    /**
     * Verifies that the processed basis is orthonormal (its transpose is its inverse).
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void processCovariance_whenCalled_producesOrthonormalBasis()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        dist.processCovariance();

        final var basis = dist.getCovarianceBasis();
        assertTrue(Matrix.identity(DIMS, DIMS).equals(basis.multiplyAndReturnNew(basis.transposeAndReturnNew()),
                ABSOLUTE_ERROR), "basis is not orthonormal");
    }

    /**
     * Verifies that the covariance can be expressed as basis * variances * basis'.
     *
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void processCovariance_whenCalled_basisAndVariancesReconstructCovariance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var cov = createCovariance();
        final var dist = new MultivariateNormalDist(createMean(), cov);

        dist.processCovariance();

        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();
        final var cov2 = new Matrix(DIMS, DIMS);
        cov2.copyFrom(basis);
        cov2.multiply(Matrix.diagonal(variances));
        cov2.multiply(basis.transposeAndReturnNew());

        assertTrue(cov.equals(cov2, ABSOLUTE_ERROR), "covariance was not reconstructed");
    }

    /**
     * Verifies that the static propagation with mean, covariance and result stores the propagated distribution.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagate_whenMeanCovarianceAndResult_storesPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var evaluator = createEvaluator();
        final var result = new MultivariateNormalDist();

        MultivariateNormalDist.propagate(evaluator, mean, cov, result);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that the static propagation with mean and covariance returns the propagated distribution.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagate_whenMeanAndCovariance_returnsPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var evaluator = createEvaluator();

        final var result = MultivariateNormalDist.propagate(evaluator, mean, cov);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that the static propagation of a distribution stores the propagated distribution in a result.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagate_whenDistributionAndResult_storesPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var dist = new MultivariateNormalDist(mean, cov);
        final var evaluator = createEvaluator();
        final var result = new MultivariateNormalDist();

        MultivariateNormalDist.propagate(evaluator, dist, result);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that the static propagation of a distribution returns the propagated distribution.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagate_whenDistribution_returnsPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var dist = new MultivariateNormalDist(mean, cov);
        final var evaluator = createEvaluator();

        final var result = MultivariateNormalDist.propagate(evaluator, dist);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that propagating this distribution stores the propagated distribution in a result.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagateThisDistribution_whenResult_storesPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var dist = new MultivariateNormalDist(mean, cov);
        final var evaluator = createEvaluator();
        final var result = new MultivariateNormalDist();

        dist.propagateThisDistribution(evaluator, result);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that propagating this distribution returns the propagated distribution.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagateThisDistribution_whenNoResult_returnsPropagatedDistribution()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var dist = new MultivariateNormalDist(mean, cov);
        final var evaluator = createEvaluator();

        final var result = dist.propagateThisDistribution(evaluator);

        assertPropagated(evaluator, mean, cov, result);
    }

    /**
     * Verifies that the propagated distribution matches the statistics of many randomly generated samples
     * propagated through the function.
     *
     * @throws WrongSizeException               if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void propagate_whenManyRandomSamples_matchesMonteCarloEstimation()
            throws WrongSizeException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var cov = createSmallCovariance();
        final var evaluator = createEvaluator();
        final var result = MultivariateNormalDist.propagate(evaluator, mean, cov);

        // generate a large number of Gaussian random samples and propagate
        // through function.
        final var multiRandomizer = new MultivariateGaussianRandomizer(mean, cov);
        final var x = new double[DIMS];
        final var y = new double[DIMS];
        final var jacobian = new Matrix(DIMS, DIMS);

        final var resultMean = new double[DIMS];
        final var row = new Matrix(1, DIMS);
        final var col = new Matrix(DIMS, 1);
        final var sqr = new Matrix(DIMS, DIMS);
        final var sqrSum = new Matrix(DIMS, DIMS);
        for (var i = 0; i < N_SAMPLES; i++) {
            multiRandomizer.next(x);
            evaluator.evaluate(x, y, jacobian);

            final var tmp = Arrays.copyOf(y, DIMS);
            ArrayUtils.multiplyByScalar(tmp, 1.0 / (double) N_SAMPLES, tmp);
            ArrayUtils.sum(resultMean, tmp, resultMean);

            col.fromArray(y);
            row.fromArray(y);
            col.multiply(row, sqr);
            sqr.multiplyByScalar(1.0 / (double) N_SAMPLES);

            sqrSum.add(sqr);
        }

        col.fromArray(resultMean);
        row.fromArray(resultMean);
        final var sqrMean = col.multiplyAndReturnNew(row);

        final var resultCov = sqrSum.subtractAndReturnNew(sqrMean);

        final var maxMean = Math.max(ArrayUtils.max(mean), Math.abs(ArrayUtils.min(mean)));
        assertArrayEquals(resultMean, result.getMean(), RELATIVE_ERROR * maxMean);

        final var maxCov = Math.max(ArrayUtils.max(result.getCovariance().getBuffer()),
                Math.abs(ArrayUtils.min(result.getCovariance().getBuffer())));
        assertTrue(resultCov.equals(result.getCovariance(), RELATIVE_ERROR * maxCov),
                "propagated covariance does not match Monte Carlo estimation");
    }

    /**
     * Asserts that a distribution is the result of propagating the provided mean and covariance through the
     * provided evaluator.
     *
     * @param evaluator evaluator of the propagated function.
     * @param mean      mean of the original distribution.
     * @param cov       covariance of the original distribution.
     * @param result    propagated distribution to check.
     * @throws WrongSizeException if a matrix cannot be created.
     */
    private static void assertPropagated(
            final MultivariateNormalDist.JacobianEvaluator evaluator, final double[] mean, final Matrix cov,
            final MultivariateNormalDist result) throws WrongSizeException {
        final var evaluation = new double[DIMS];
        final var jacobian = new Matrix(DIMS, DIMS);
        evaluator.evaluate(mean, evaluation, jacobian);

        assertArrayEquals(evaluation, result.getMean(), ABSOLUTE_ERROR);
        assertTrue(result.getCovariance().equals(jacobian.multiplyAndReturnNew(cov).multiplyAndReturnNew(
                jacobian.transposeAndReturnNew()), ABSOLUTE_ERROR), "propagated covariance does not match");
    }

    /**
     * Creates a mocked evaluator of the function y = (x0^2 * x1, 5 * x0 + sin(x1)) and its Jacobian.
     *
     * @return a new evaluator.
     */
    private static MultivariateNormalDist.JacobianEvaluator createEvaluator() {
        final var evaluator = mock(MultivariateNormalDist.JacobianEvaluator.class, withSettings().stubOnly());
        doAnswer(invocation -> {
            final double[] x = invocation.getArgument(0);
            final double[] y = invocation.getArgument(1);
            final Matrix jacobian = invocation.getArgument(2);

            y[0] = x[0] * x[0] * x[1];
            y[1] = LINEAR_COEFFICIENT * x[0] + Math.sin(x[1]);

            jacobian.setElementAt(0, 0, 2 * x[0] * x[1]);
            jacobian.setElementAt(0, 1, x[0] * x[0]);

            jacobian.setElementAt(1, 0, LINEAR_COEFFICIENT);
            jacobian.setElementAt(1, 1, Math.cos(x[1]));
            return null;
        }).when(evaluator).evaluate(any(), any(), any());
        when(evaluator.getNumberOfVariables()).thenReturn(DIMS);
        return evaluator;
    }

    /**
     * Creates a random mean array.
     *
     * @return a new mean array.
     */
    private static double[] createMean() {
        final var randomizer = new UniformRandomizer();
        final var mean = new double[DIMS];
        randomizer.fill(mean, MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        return mean;
    }

    /**
     * Creates an array of random probabilities between 0.0 and 1.0.
     *
     * @return a new array of probabilities.
     */
    private static double[] createProbabilities() {
        final var randomizer = new UniformRandomizer();
        final var p = new double[DIMS];
        randomizer.fill(p);
        return p;
    }

    /**
     * Creates an array of equal probabilities whose product is a random joint probability.
     *
     * @return a new array of probabilities.
     */
    private static double[] createJointProbabilities() {
        final var randomizer = new UniformRandomizer();
        final var singleP = Math.sqrt(randomizer.nextDouble());
        return new double[]{singleP, singleP};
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
     * Creates a random symmetric positive definite covariance matrix with small values.
     *
     * @return a new covariance matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createSmallCovariance() throws WrongSizeException {
        final var cov = createCovariance();
        cov.multiplyByScalar(SMALL_COVARIANCE_FACTOR);
        return cov;
    }
}
