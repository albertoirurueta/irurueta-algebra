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

import com.irurueta.SerializationHelper;
import com.irurueta.algebra.AlgebraException;
import com.irurueta.algebra.ArrayUtils;
import com.irurueta.algebra.DecomposerException;
import com.irurueta.algebra.DecomposerHelper;
import com.irurueta.algebra.Matrix;
import com.irurueta.algebra.NotReadyException;
import com.irurueta.algebra.Utils;
import com.irurueta.algebra.WrongSizeException;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.ObjectStreamClass;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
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
     * Expected serialization version.
     */
    private static final long SERIAL_VERSION_UID = 1L;

    /**
     * Value added to an element to modify it.
     */
    private static final double OFFSET = 1.0;

    /**
     * Number of dimensions of the three dimensional cases.
     */
    private static final int THREE_DIMS = 3;

    /**
     * Seed of the randomizers used to obtain reproducible estimates.
     */
    private static final long SEED = 1234L;

    /**
     * Number of samples used to check estimates against reference values.
     */
    private static final int REFERENCE_SAMPLES = 1_000_000;

    /**
     * Number of samples used when accuracy is not relevant.
     */
    private static final int FEW_SAMPLES = 1000;

    /**
     * Invalid negative number of samples.
     */
    private static final int NEGATIVE_SAMPLES = -1;

    /**
     * Tolerance of estimates obtained with non seeded randomizers.
     */
    private static final double UNSEEDED_ERROR = 5e-3;

    /**
     * Tolerance of exact estimates.
     */
    private static final double EXACT_ERROR = 1e-12;

    /**
     * First correlation of the two dimensional reference cases.
     */
    private static final double POSITIVE_CORRELATION = 0.5;

    /**
     * Second correlation of the two dimensional reference cases.
     */
    private static final double NEGATIVE_CORRELATION = -0.8;

    /**
     * Joint probability at the mean of a 2D distribution with correlation 0.5.
     */
    private static final double POSITIVE_CORRELATION_PROBABILITY = 1.0 / 3.0;

    /**
     * Joint probability at the mean of a 2D distribution with correlation -0.8.
     */
    private static final double NEGATIVE_CORRELATION_PROBABILITY = 0.102416382349566726;

    /**
     * Correlation between the first and third variables of the 3D reference case.
     */
    private static final double CORRELATION_13 = 0.3;

    /**
     * Correlation between the second and third variables of the 3D reference case.
     */
    private static final double CORRELATION_23 = 0.2;

    /**
     * Joint probability at the mean of the 3D reference case.
     */
    private static final double THREE_DIMENSIONS_PROBABILITY = 0.206936891884079972;

    /**
     * Standard deviations used to scale correlation matrices.
     */
    private static final double[] STD_DEVIATIONS = {2.0, 0.5, 3.0};

    /**
     * Non zero mean.
     */
    private static final double[] NON_ZERO_MEAN = {1.0, -2.0, 3.0};

    /**
     * Point of a diagonal or one dimensional case.
     */
    private static final double[] POINT = {0.5, -1.0, 2.0};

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
     * Verifies that a serialization round trip keeps mean and covariance, and keeps the caches unset.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     * @throws IOException if serialization fails.
     * @throws ClassNotFoundException if the class of the object cannot be found.
     */
    @Test
    void serialization_whenCovarianceNotProcessed_keepsStateWithoutCaches()
            throws AlgebraException, InvalidCovarianceMatrixException, IOException, ClassNotFoundException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        final var bytes = SerializationHelper.serialize(dist);
        final MultivariateNormalDist result = SerializationHelper.deserialize(bytes);

        assertNotSame(dist, result);
        assertSameState(dist, result);
        assertNull(result.getCovarianceBasis());
        assertNull(result.getVariances());
    }

    /**
     * Verifies that a serialization round trip keeps the processed basis and variances.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     * @throws IOException if serialization fails.
     * @throws ClassNotFoundException if the class of the object cannot be found.
     */
    @Test
    void serialization_whenCovarianceProcessed_keepsBasisAndVariances()
            throws AlgebraException, InvalidCovarianceMatrixException, IOException, ClassNotFoundException {
        final var dist = createProcessedDistribution();

        final var bytes = SerializationHelper.serialize(dist);
        final MultivariateNormalDist result = SerializationHelper.deserialize(bytes);

        assertNotSame(dist, result);
        assertNotNull(result.getCovarianceBasis());
        assertNotNull(result.getVariances());
        assertSameState(dist, result);
    }

    /**
     * Verifies the serialization version of the class.
     */
    @Test
    void serialVersionUID_whenLookedUp_isOne() {
        final var streamClass = ObjectStreamClass.lookup(MultivariateNormalDist.class);

        assertEquals(SERIAL_VERSION_UID, streamClass.getSerialVersionUID());
    }

    /**
     * Verifies that the state is copied when the caches are computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenCopyingInstanceAndCachesComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();

        final var result = new MultivariateNormalDist(dist);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are not computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void constructor_whenCopyingInstanceAndCachesNotComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        final var result = new MultivariateNormalDist(dist);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCalledAndCachesComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();

        final var result = dist.copy();

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are not computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCalledAndCachesNotComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        final var result = dist.copy();

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenCalledAndCachesComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();

        final var result = new MultivariateNormalDist(DIMS);
        result.copyFrom(dist);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are not computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenCalledAndCachesNotComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        final var result = new MultivariateNormalDist(DIMS);
        result.copyFrom(dist);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyTo_whenCalledAndCachesComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();

        final var result = new MultivariateNormalDist(DIMS);
        dist.copyTo(result);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that the state is copied when the caches are not computed.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyTo_whenCalledAndCachesNotComputed_copiesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());

        final var result = new MultivariateNormalDist(DIMS);
        dist.copyTo(result);

        assertNotSame(dist, result);
        assertSameState(dist, result);
    }

    /**
     * Verifies that copying replaces the state of a destination having other dimensions and computed caches.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenDestinationHasOtherDimensions_replacesState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = new MultivariateNormalDist(LONG_LENGTH);
        result.processCovariance();

        result.copyFrom(dist);

        assertSameState(dist, result);
    }

    /**
     * Verifies that copying resets the computed caches of the destination when the source has none.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenSourceCachesNotComputed_resetsDestinationCaches()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var result = new MultivariateNormalDist(LONG_LENGTH);
        result.processCovariance();

        result.copyFrom(dist);

        assertSameState(dist, result);
        assertNull(result.getCovarianceBasis());
        assertNull(result.getVariances());
    }

    /**
     * Verifies that changing the mean of the copy does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenMeanOfCopyModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = dist.getMean().clone();

        result.getMean()[0] += OFFSET;

        assertArrayEquals(expected, dist.getMean(), 0.0);
    }

    /**
     * Verifies that changing the covariance basis of the copy does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCovarianceBasisOfCopyModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = new Matrix(dist.getCovarianceBasis());

        result.getCovarianceBasis().setElementAt(0, 0, result.getCovarianceBasis().getElementAt(0, 0) + OFFSET);

        assertEquals(expected, dist.getCovarianceBasis());
    }

    /**
     * Verifies that changing the variances of the copy does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenVariancesOfCopyModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = dist.getVariances().clone();

        result.getVariances()[0] += OFFSET;

        assertArrayEquals(expected, dist.getVariances(), 0.0);
    }

    /**
     * Verifies that setting the covariance of the copy does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCovarianceOfCopySet_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = dist.getCovariance();

        result.setCovariance(Matrix.identity(DIMS, DIMS));

        assertEquals(expected, dist.getCovariance());
    }

    /**
     * Verifies that changing the mean of the source does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenMeanOfSourceModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = result.getMean().clone();

        dist.getMean()[0] += OFFSET;

        assertArrayEquals(expected, result.getMean(), 0.0);
    }

    /**
     * Verifies that changing the covariance basis of the source does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCovarianceBasisOfSourceModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = new Matrix(result.getCovarianceBasis());

        dist.getCovarianceBasis().setElementAt(0, 0, dist.getCovarianceBasis().getElementAt(0, 0) + OFFSET);

        assertEquals(expected, result.getCovarianceBasis());
    }

    /**
     * Verifies that changing the variances of the source does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenVariancesOfSourceModified_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = result.getVariances().clone();

        dist.getVariances()[0] += OFFSET;

        assertArrayEquals(expected, result.getVariances(), 0.0);
    }

    /**
     * Verifies that setting the covariance of the source does not change the other instance.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copy_whenCovarianceOfSourceSet_doesNotChangeOtherInstance()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = dist.copy();
        final var expected = result.getCovariance();

        dist.setCovariance(Matrix.identity(DIMS, DIMS));

        assertEquals(expected, result.getCovariance());
    }

    /**
     * Verifies that copying does not write into the mean array previously held by the destination.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenDestinationHasMeanArray_doesNotModifyIt()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        final var previousMean = new double[DIMS];
        final var result = new MultivariateNormalDist(DIMS);
        result.setMean(previousMean);

        result.copyFrom(dist);

        assertArrayEquals(new double[DIMS], previousMean, 0.0);
        assertNotSame(previousMean, result.getMean());
    }

    /**
     * Verifies that the copy constructor rejects a null instance.
     */
    @Test
    void constructor_whenCopiedInstanceIsNull_throwsNullPointerException() {
        assertThrows(NullPointerException.class, () -> new MultivariateNormalDist((MultivariateNormalDist) null));
    }

    /**
     * Verifies that copyFrom rejects a null instance.
     */
    @Test
    void copyFrom_whenNull_throwsNullPointerException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(NullPointerException.class, () -> dist.copyFrom(null));
    }

    /**
     * Verifies that copyFrom of an instance into itself has no effect.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenSameInstance_keepsState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var mean = dist.getMean();
        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();

        dist.copyFrom(dist);

        assertSame(mean, dist.getMean());
        assertSame(basis, dist.getCovarianceBasis());
        assertSame(variances, dist.getVariances());
    }

    /**
     * Verifies that copyTo rejects a null instance.
     */
    @Test
    void copyTo_whenNull_throwsNullPointerException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(NullPointerException.class, () -> dist.copyTo(null));
    }

    /**
     * Verifies that copyTo of an instance into itself has no effect.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyTo_whenSameInstance_keepsState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var mean = dist.getMean();
        final var basis = dist.getCovarianceBasis();
        final var variances = dist.getVariances();

        dist.copyTo(dist);

        assertSame(mean, dist.getMean());
        assertSame(basis, dist.getCovarianceBasis());
        assertSame(variances, dist.getVariances());
    }

    /**
     * Verifies that copying from a different concrete class is rejected and leaves the destination unmodified.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyFrom_whenDifferentClass_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var expected = dist.copy();
        final var other = new MultivariateNormalDist(LONG_LENGTH) {
        };

        assertThrows(IllegalArgumentException.class, () -> dist.copyFrom(other));

        assertSameState(expected, dist);
    }

    /**
     * Verifies that copying to a different concrete class is rejected and leaves the destination unmodified.
     *
     * @throws AlgebraException if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void copyTo_whenDifferentClass_throwsIllegalArgumentException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = createProcessedDistribution();
        final var result = new MultivariateNormalDist(LONG_LENGTH) {
        };

        assertThrows(IllegalArgumentException.class, () -> dist.copyTo(result));

        assertArrayEquals(new double[LONG_LENGTH], result.getMean(), 0.0);
        assertEquals(Matrix.identity(LONG_LENGTH, LONG_LENGTH), result.getCovariance());
        assertNull(result.getCovarianceBasis());
        assertNull(result.getVariances());
    }

    /**
     * Verifies the estimate at the mean of a 2D distribution with positive correlation.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenPositiveCorrelation_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[DIMS], createCorrelation(POSITIVE_CORRELATION));

        final var result = dist.jointCdf(new double[DIMS], REFERENCE_SAMPLES, createSeededRandomizer());

        assertEquals(POSITIVE_CORRELATION_PROBABILITY, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies the estimate at the mean of a 2D distribution with negative correlation.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenNegativeCorrelation_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[DIMS], createCorrelation(NEGATIVE_CORRELATION));

        final var result = dist.jointCdf(new double[DIMS], REFERENCE_SAMPLES, createSeededRandomizer());

        assertEquals(NEGATIVE_CORRELATION_PROBABILITY, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies the estimate at the mean of a 3D correlated distribution.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenThreeDimensions_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());

        final var result = dist.jointCdf(new double[THREE_DIMS], REFERENCE_SAMPLES, createSeededRandomizer());

        assertEquals(THREE_DIMENSIONS_PROBABILITY, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies that a non zero mean and non unit variances give the reference value at the mean.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenScaledCovarianceAtNonZeroMean_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var cov = createThreeDimensionalCorrelation();
        for (var i = 0; i < cov.getRows(); i++) {
            for (var j = 0; j < cov.getColumns(); j++) {
                cov.setElementAt(i, j, cov.getElementAt(i, j) * (STD_DEVIATIONS[i] * STD_DEVIATIONS[j]));
            }
        }
        final var dist = new MultivariateNormalDist(NON_ZERO_MEAN.clone(), cov);

        final var result = dist.jointCdf(NON_ZERO_MEAN.clone(), REFERENCE_SAMPLES, createSeededRandomizer());

        assertEquals(THREE_DIMENSIONS_PROBABILITY, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies that a diagonal covariance gives the product of the marginal probabilities.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenDiagonalCovariance_returnsProductOfMarginals()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(NON_ZERO_MEAN.clone(), Matrix.diagonal(STD_DEVIATIONS));
        var expected = 1.0;
        for (var i = 0; i < POINT.length; i++) {
            expected *= NormalDist.cdf(POINT[i], NON_ZERO_MEAN[i], Math.sqrt(STD_DEVIATIONS[i]));
        }

        final var result = dist.jointCdf(POINT.clone(), FEW_SAMPLES, createSeededRandomizer());

        assertEquals(expected, result, EXACT_ERROR);
    }

    /**
     * Verifies that a one dimensional distribution gives its exact c.d.f. without drawing random values.
     *
     * @throws AlgebraException if a computation fails.
     */
    @Test
    void jointCdf_whenOneDimension_returnsNormalCdf() throws AlgebraException {
        final var dist = new MultivariateNormalDist(1);
        final var randomizer = mock(UniformRandomizer.class);

        final var result = dist.jointCdf(new double[]{POINT[0]}, FEW_SAMPLES, randomizer);

        assertEquals(NormalDist.cdf(POINT[0], 0.0, 1.0), result, 0.0);
        verify(randomizer, never()).nextDouble();
    }

    /**
     * Verifies that positive infinity in the last coordinate gives the marginal probability of the others.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenLastCoordinateIsPositiveInfinity_returnsMarginalProbability()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());
        final var expected = QUADRANT_PROBABILITY + Math.asin(POSITIVE_CORRELATION) / (2.0 * Math.PI);

        final var result = dist.jointCdf(new double[]{0.0, 0.0, Double.POSITIVE_INFINITY}, REFERENCE_SAMPLES,
                createSeededRandomizer());

        assertEquals(expected, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies that positive infinity in the first coordinate gives the marginal probability of the others.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenFirstCoordinateIsPositiveInfinity_returnsMarginalProbability()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());
        final var expected = QUADRANT_PROBABILITY + Math.asin(CORRELATION_23) / (2.0 * Math.PI);

        final var result = dist.jointCdf(new double[]{Double.POSITIVE_INFINITY, 0.0, 0.0}, REFERENCE_SAMPLES,
                createSeededRandomizer());

        assertEquals(expected, result, LARGE_ABSOLUTE_ERROR);
    }

    /**
     * Verifies that negative infinity in the last coordinate gives zero.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenLastCoordinateIsNegativeInfinity_returnsZero()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());

        final var result = dist.jointCdf(new double[]{0.0, 0.0, Double.NEGATIVE_INFINITY}, FEW_SAMPLES,
                createSeededRandomizer());

        assertEquals(0.0, result, 0.0);
    }

    /**
     * Verifies that negative infinity in the first coordinate gives zero.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenFirstCoordinateIsNegativeInfinity_returnsZero()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());

        final var result = dist.jointCdf(new double[]{Double.NEGATIVE_INFINITY, 0.0, 0.0}, FEW_SAMPLES,
                createSeededRandomizer());

        assertEquals(0.0, result, 0.0);
    }

    /**
     * Verifies that positive infinity in all coordinates gives one.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenAllCoordinatesArePositiveInfinity_returnsOne()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());
        final var x = new double[THREE_DIMS];
        Arrays.fill(x, Double.POSITIVE_INFINITY);

        final var result = dist.jointCdf(x, FEW_SAMPLES, createSeededRandomizer());

        assertEquals(1.0, result, 0.0);
    }

    /**
     * Verifies that a NaN coordinate gives NaN.
     *
     * @throws AlgebraException if a computation fails.
     */
    @Test
    void jointCdf_whenCoordinateIsNaN_returnsNaN()
            throws AlgebraException {
        final var dist = new MultivariateNormalDist(DIMS);

        final var result = dist.jointCdf(new double[]{0.0, Double.NaN}, FEW_SAMPLES, createSeededRandomizer());

        assertTrue(Double.isNaN(result));
    }

    /**
     * Verifies that the same seed gives the same result.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenSameSeed_returnsSameResult()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());

        final var result1 = dist.jointCdf(POINT.clone(), FEW_SAMPLES, createSeededRandomizer());
        final var result2 = dist.jointCdf(POINT.clone(), FEW_SAMPLES, createSeededRandomizer());

        assertEquals(result1, result2, 0.0);
    }

    /**
     * Verifies that the estimate does not modify the state of the instance.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenCalled_doesNotModifyState()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var mean = createMean();
        final var expectedMean = mean.clone();
        final var cov = createCovariance();
        final var dist = new MultivariateNormalDist(mean, cov);

        dist.jointCdf(createMean(), FEW_SAMPLES, createSeededRandomizer());

        assertSame(mean, dist.getMean());
        assertArrayEquals(expectedMean, dist.getMean(), 0.0);
        assertEquals(cov, dist.getCovariance());
        assertNull(dist.getCovarianceBasis());
        assertNull(dist.getVariances());
    }

    /**
     * Verifies that a randomizer always returning zero gives a probability.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenRandomizerReturnsZero_returnsProbability()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[THREE_DIMS], createThreeDimensionalCorrelation());
        final var randomizer = mock(UniformRandomizer.class, withSettings().stubOnly());

        final var result = dist.jointCdf(new double[THREE_DIMS], FEW_SAMPLES, randomizer);

        assertTrue(result >= 0.0 && result <= 1.0, "not a probability: " + result);
    }

    /**
     * Verifies that the overload using default values is close to the reference value.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenDefaultSamplesAndRandomizer_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[DIMS], createCorrelation(POSITIVE_CORRELATION));

        final var result = dist.jointCdf(new double[DIMS]);

        assertEquals(POSITIVE_CORRELATION_PROBABILITY, result, UNSEEDED_ERROR);
    }

    /**
     * Verifies that the overload using default values is close to the reference value.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenDefaultRandomizer_returnsReferenceValue()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[DIMS], createCorrelation(POSITIVE_CORRELATION));

        final var result = dist.jointCdf(new double[DIMS],
                MultivariateNormalDist.DEFAULT_JOINT_CDF_SAMPLES);

        assertEquals(POSITIVE_CORRELATION_PROBABILITY, result, UNSEEDED_ERROR);
    }

    /**
     * Verifies that a point of wrong length is rejected.
     */
    @Test
    void jointCdf_whenWrongPointLength_throwsIllegalArgumentException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(IllegalArgumentException.class,
                () -> dist.jointCdf(new double[LONG_LENGTH], FEW_SAMPLES, createSeededRandomizer()));
    }

    /**
     * Verifies that zero samples is rejected.
     */
    @Test
    void jointCdf_whenZeroSamples_throwsIllegalArgumentException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(IllegalArgumentException.class,
                () -> dist.jointCdf(new double[DIMS], 0, createSeededRandomizer()));
    }

    /**
     * Verifies that a negative number of samples is rejected.
     */
    @Test
    void jointCdf_whenNegativeSamples_throwsIllegalArgumentException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(IllegalArgumentException.class,
                () -> dist.jointCdf(new double[DIMS], NEGATIVE_SAMPLES, createSeededRandomizer()));
    }

    /**
     * Verifies that a null randomizer is rejected.
     */
    @Test
    void jointCdf_whenNullRandomizer_throwsNullPointerException() {
        final var dist = new MultivariateNormalDist(DIMS);

        assertThrows(NullPointerException.class,
                () -> dist.jointCdf(new double[DIMS], FEW_SAMPLES, null));
    }

    /**
     * Verifies that an instance that is not ready is rejected.
     */
    @Test
    void jointCdf_whenNotReady_throwsNotReadyException() {
        final var dist = new MultivariateNormalDist(DIMS);
        dist.setMean(new double[LONG_LENGTH]);

        assertThrows(NotReadyException.class, () -> dist.jointCdf(new double[LONG_LENGTH]));
    }

    /**
     * Verifies that a singular covariance set without validation is rejected.
     *
     * @throws AlgebraException if a computation fails.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    @Test
    void jointCdf_whenSingularCovariance_throwsDecomposerException()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(new double[DIMS], createCorrelation(1.0), false);

        assertThrows(DecomposerException.class, () -> dist.jointCdf(new double[DIMS]));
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

    /**
     * Creates a random distribution whose covariance has been processed.
     *
     * @return a new distribution.
     * @throws AlgebraException                 if a matrix cannot be created.
     * @throws InvalidCovarianceMatrixException if the covariance is not valid.
     */
    private static MultivariateNormalDist createProcessedDistribution()
            throws AlgebraException, InvalidCovarianceMatrixException {
        final var dist = new MultivariateNormalDist(createMean(), createCovariance());
        dist.processCovariance();
        return dist;
    }

    /**
     * Checks that two distributions have equal mean, covariance, basis and variances.
     *
     * @param expected expected distribution.
     * @param actual   distribution to check.
     */
    private static void assertSameState(final MultivariateNormalDist expected, final MultivariateNormalDist actual) {
        assertArrayEquals(expected.getMean(), actual.getMean(), 0.0);
        assertEquals(expected.getCovariance(), actual.getCovariance());
        assertEquals(expected.getCovarianceBasis(), actual.getCovarianceBasis());
        assertArrayEquals(expected.getVariances(), actual.getVariances(), 0.0);
    }

    /**
     * Creates a randomizer with a fixed seed.
     *
     * @return a new randomizer.
     */
    private static UniformRandomizer createSeededRandomizer() {
        return new UniformRandomizer(new Random(SEED));
    }

    /**
     * Creates a 2x2 correlation matrix.
     *
     * @param rho correlation between both variables.
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createCorrelation(final double rho) throws WrongSizeException {
        final var result = Matrix.identity(DIMS, DIMS);
        result.setElementAt(0, 1, rho);
        result.setElementAt(1, 0, rho);
        return result;
    }

    /**
     * Creates the correlation matrix of the three dimensional reference case.
     *
     * @return a new matrix.
     * @throws WrongSizeException if the matrix cannot be created.
     */
    private static Matrix createThreeDimensionalCorrelation() throws WrongSizeException {
        final var result = Matrix.identity(THREE_DIMS, THREE_DIMS);
        result.setElementAt(0, 1, POSITIVE_CORRELATION);
        result.setElementAt(1, 0, POSITIVE_CORRELATION);
        result.setElementAt(0, 2, CORRELATION_13);
        result.setElementAt(2, 0, CORRELATION_13);
        result.setElementAt(1, 2, CORRELATION_23);
        result.setElementAt(2, 1, CORRELATION_23);
        return result;
    }
}
