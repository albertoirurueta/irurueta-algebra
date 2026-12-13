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

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link Complex}.
 */
class ComplexTest {

    /**
     * Minimum value of random real and imaginary parts.
     */
    private static final double MIN_RANDOM_VALUE = -100.0;

    /**
     * Maximum value of random real and imaginary parts.
     */
    private static final double MAX_RANDOM_VALUE = 100.0;

    /**
     * Minimum value of random moduli.
     */
    private static final double MIN_MODULUS = 1.0;

    /**
     * Maximum value of random moduli.
     */
    private static final double MAX_MODULUS = 10.0;

    /**
     * Minimum value of random phases.
     */
    private static final double MIN_PHASE = -Math.PI;

    /**
     * Maximum value of random phases.
     */
    private static final double MAX_PHASE = Math.PI;

    /**
     * Minimum value of random exponents.
     */
    private static final double MIN_EXPONENT = -2.0;

    /**
     * Maximum value of random exponents.
     */
    private static final double MAX_EXPONENT = 2.0;

    /**
     * Exponent equivalent to computing a square root.
     */
    private static final double SQRT_EXPONENT = 0.5;

    /**
     * Absolute error tolerated when comparing floating point values.
     */
    private static final double ABSOLUTE_ERROR = 1e-9;

    /**
     * Checks that the default constructor creates a zero complex number.
     */
    @Test
    void constructor_whenNoArguments_createsZero() {
        final var c = new Complex();

        assertEquals(0.0, c.getReal(), 0.0);
        assertEquals(0.0, c.getImaginary(), 0.0);
        assertEquals(0.0, c.getModulus(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the constructor with a real part creates a number without imaginary part.
     */
    @Test
    void constructor_whenRealPart_createsRealNumber() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c = new Complex(real);

        assertEquals(real, c.getReal(), 0.0);
        assertEquals(0.0, c.getImaginary(), 0.0);
        assertEquals(Math.abs(real), c.getModulus(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the constructor with real and imaginary parts keeps both of them.
     */
    @Test
    void constructor_whenRealAndImaginaryParts_keepsBothParts() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c = new Complex(real, imaginary);

        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);
        assertEquals(Math.sqrt(real * real + imaginary * imaginary), c.getModulus(), ABSOLUTE_ERROR);
        assertEquals(Math.atan2(imaginary, real), c.getPhase(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the copy constructor creates an instance having the same value as the copied one.
     */
    @Test
    void constructor_whenComplexValue_copiesValue() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c = new Complex(real, imaginary);

        final var c2 = new Complex(c);

        assertEquals(c.getReal(), c2.getReal(), 0.0);
        assertEquals(c.getImaginary(), c2.getImaginary(), 0.0);
        assertEquals(real, c2.getReal(), 0.0);
        assertEquals(imaginary, c2.getImaginary(), 0.0);
        assertEquals(c.getModulus(), c2.getModulus(), 0.0);
        assertEquals(c.getPhase(), c2.getPhase(), 0.0);
    }

    /**
     * Checks that the real part is zero by default and can be updated.
     */
    @Test
    void setReal_whenValidValue_updatesRealPart() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c = new Complex();

        assertEquals(0.0, c.getReal(), 0.0);

        // set new value
        c.setReal(real);
        // check correctness
        assertEquals(real, c.getReal(), 0.0);
    }

    /**
     * Checks that the imaginary part is zero by default and can be updated.
     */
    @Test
    void setImaginary_whenValidValue_updatesImaginaryPart() {
        final var randomizer = new UniformRandomizer();
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c = new Complex();

        assertEquals(0.0, c.getImaginary(), 0.0);

        // set new value
        c.setImaginary(imaginary);
        // check correctness
        assertEquals(imaginary, c.getImaginary(), 0.0);
    }

    /**
     * Checks that real and imaginary parts can be updated at once.
     */
    @Test
    void setRealAndImaginary_whenValidValues_updatesBothParts() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c = new Complex();

        assertEquals(0.0, c.getReal(), 0.0);
        assertEquals(0.0, c.getImaginary(), 0.0);

        // set new value
        c.setRealAndImaginary(real, imaginary);
        // check correctness
        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);
    }

    /**
     * Checks that the modulus is computed from real and imaginary parts.
     */
    @Test
    void getModulus_whenRealAndImaginaryParts_returnsModulus() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var modulus = Math.sqrt(real * real + imaginary * imaginary);
        final var c = new Complex(real, imaginary);

        assertEquals(modulus, c.getModulus(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the phase is computed from real and imaginary parts.
     */
    @Test
    void getPhase_whenRealAndImaginaryParts_returnsPhase() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var phase = Math.atan2(imaginary, real);
        final var c = new Complex(real, imaginary);

        assertEquals(phase, c.getPhase(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that setting modulus and phase updates real and imaginary parts accordingly.
     */
    @Test
    void setModulusAndPhase_whenValidValues_updatesPolarAndCartesianParts() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);
        final var c = new Complex();

        c.setModulusAndPhase(modulus, phase);
        assertEquals(modulus, c.getModulus(), ABSOLUTE_ERROR);
        assertEquals(phase, c.getPhase(), ABSOLUTE_ERROR);
        assertEquals(real, c.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary, c.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the conjugate can be stored in a result instance.
     */
    @Test
    void conjugate_whenResultProvided_storesConjugateInResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);
        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);

        final var result = new Complex();
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c.conjugate(result);
        assertEquals(real, result.getReal(), 0.0);
        assertEquals(-imaginary, result.getImaginary(), 0.0);
        assertEquals(modulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(-phase, result.getPhase(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the conjugate can be returned as a new instance.
     */
    @Test
    void conjugateAndReturnNew_whenCalled_returnsConjugate() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var result = c.conjugateAndReturnNew();
        assertEquals(real, result.getReal(), 0.0);
        assertEquals(-imaginary, result.getImaginary(), 0.0);
        assertEquals(modulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(-phase, result.getPhase(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that a complex number can be conjugated in place.
     */
    @Test
    void conjugate_whenNoResult_conjugatesInPlace() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        c.conjugate();
        assertEquals(real, c.getReal(), 0.0);
        assertEquals(-imaginary, c.getImaginary(), 0.0);
        assertEquals(modulus, c.getModulus(), ABSOLUTE_ERROR);
        assertEquals(-phase, c.getPhase(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the sum of two complex numbers can be stored in a result instance.
     */
    @Test
    void add_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);
        final var result = new Complex();

        assertEquals(real1, c1.getReal(), 0.0);
        assertEquals(imaginary1, c1.getImaginary(), 0.0);
        assertEquals(real2, c2.getReal(), 0.0);
        assertEquals(imaginary2, c2.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c1.add(c2, result);
        // check correctness
        assertEquals(real1 + real2, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 + imaginary2, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the sum of two complex numbers can be returned as a new instance.
     */
    @Test
    void addAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var result = c1.addAndReturnNew(c2);
        // check correctness
        assertEquals(real1 + real2, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 + imaginary2, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the sum of two complex numbers can be stored in the first operand.
     */
    @Test
    void add_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        c1.add(c2);
        // check correctness
        assertEquals(real1 + real2, c1.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 + imaginary2, c1.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the difference of two complex numbers can be stored in a result instance.
     */
    @Test
    void subtract_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);
        final var result = new Complex();

        assertEquals(real1, c1.getReal(), 0.0);
        assertEquals(imaginary1, c1.getImaginary(), 0.0);
        assertEquals(real2, c2.getReal(), 0.0);
        assertEquals(imaginary2, c2.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c1.subtract(c2, result);
        // check correctness
        assertEquals(real1 - real2, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 - imaginary2, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the difference of two complex numbers can be returned as a new instance.
     */
    @Test
    void subtractAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var result = c1.subtractAndReturnNew(c2);
        // check correctness
        assertEquals(real1 - real2, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 - imaginary2, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the difference of two complex numbers can be stored in the first operand.
     */
    @Test
    void subtract_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        c1.subtract(c2);
        // check correctness
        assertEquals(real1 - real2, c1.getReal(), ABSOLUTE_ERROR);
        assertEquals(imaginary1 - imaginary2, c1.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the product of two complex numbers can be stored in a result instance.
     */
    @Test
    void multiply_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 * modulus2;
        final var resultPhase0 = phase1 + phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);
        final var result = new Complex();

        assertEquals(real1, c1.getReal(), 0.0);
        assertEquals(imaginary1, c1.getImaginary(), 0.0);
        assertEquals(real2, c2.getReal(), 0.0);
        assertEquals(imaginary2, c2.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c1.multiply(c2, result);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the product of two complex numbers can be returned as a new instance.
     */
    @Test
    void multiplyAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 * modulus2;
        final var resultPhase0 = phase1 + phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        final var result = c1.multiplyAndReturnNew(c2);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the product of two complex numbers can be stored in the first operand.
     */
    @Test
    void multiply_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 * modulus2;
        final var resultPhase0 = phase1 + phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        c1.multiply(c2);
        // check correctness
        assertEquals(resultModulus, c1.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, c1.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, c1.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, c1.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the quotient of two complex numbers can be stored in a result instance.
     */
    @Test
    void divide_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 / modulus2;
        final var resultPhase0 = phase1 - phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);
        final var result = new Complex();

        assertEquals(real1, c1.getReal(), 0.0);
        assertEquals(imaginary1, c1.getImaginary(), 0.0);
        assertEquals(real2, c2.getReal(), 0.0);
        assertEquals(imaginary2, c2.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c1.divide(c2, result);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the quotient of two complex numbers can be returned as a new instance.
     */
    @Test
    void divideAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 / modulus2;
        final var resultPhase0 = phase1 - phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        final var result = c1.divideAndReturnNew(c2);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the quotient of two complex numbers can be stored in the first operand.
     */
    @Test
    void divide_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var modulus1 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase1 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var modulus2 = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase2 = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real1 = modulus1 * Math.cos(phase1);
        final var imaginary1 = modulus1 * Math.sin(phase1);
        final var real2 = modulus2 * Math.cos(phase2);
        final var imaginary2 = modulus2 * Math.sin(phase2);

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real2, imaginary2);

        final var resultModulus = modulus1 / modulus2;
        final var resultPhase0 = phase1 - phase2;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        c1.divide(c2);
        // check correctness
        assertEquals(resultModulus, c1.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, c1.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, c1.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, c1.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that a complex number multiplied by a scalar can be stored in a result instance.
     */
    @Test
    void multiplyByScalar_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c = new Complex(real, imaginary);
        final var result = new Complex();

        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c.multiplyByScalar(scalar, result);
        // check correctness
        assertEquals(scalar * real, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(scalar * imaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that a complex number multiplied by a scalar can be returned as a new instance.
     */
    @Test
    void multiplyByScalarAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c = new Complex(real, imaginary);

        final var result = c.multiplyByScalarAndReturnNew(scalar);
        // check correctness
        assertEquals(scalar * real, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(scalar * imaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that a complex number can be multiplied by a scalar in place.
     */
    @Test
    void multiplyByScalar_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var scalar = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);

        final var c = new Complex(real, imaginary);

        c.multiplyByScalar(scalar);
        // check correctness
        assertEquals(scalar * real, c.getReal(), ABSOLUTE_ERROR);
        assertEquals(scalar * imaginary, c.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the power of a complex number can be stored in a result instance.
     */
    @Test
    void pow_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var exponent = randomizer.nextDouble(MIN_EXPONENT, MAX_EXPONENT);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.pow(modulus, exponent);
        final var resultPhase0 = exponent * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);
        final var result = new Complex();

        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c.pow(exponent, result);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the power of a complex number can be returned as a new instance.
     */
    @Test
    void powAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var exponent = randomizer.nextDouble(MIN_EXPONENT, MAX_EXPONENT);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.pow(modulus, exponent);
        final var resultPhase0 = exponent * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        final var result = c.powAndReturnNew(exponent);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the power of a complex number can be stored in the same instance.
     */
    @Test
    void pow_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);
        final var exponent = randomizer.nextDouble(MIN_EXPONENT, MAX_EXPONENT);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.pow(modulus, exponent);
        final var resultPhase0 = exponent * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        c.pow(exponent);
        // check correctness
        assertEquals(resultModulus, c.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, c.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, c.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, c.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the square root of a complex number can be stored in a result instance.
     */
    @Test
    void sqrt_whenResultProvided_storesResultInResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.sqrt(modulus);
        final var resultPhase0 = SQRT_EXPONENT * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);
        final var result = new Complex();

        assertEquals(real, c.getReal(), 0.0);
        assertEquals(imaginary, c.getImaginary(), 0.0);
        assertEquals(0.0, result.getReal(), 0.0);
        assertEquals(0.0, result.getImaginary(), 0.0);

        c.sqrt(result);
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the square root of a complex number can be returned as a new instance.
     */
    @Test
    void sqrtAndReturnNew_whenCalled_returnsNewResult() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.sqrt(modulus);
        final var resultPhase0 = SQRT_EXPONENT * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        final var result = c.sqrtAndReturnNew();
        // check correctness
        assertEquals(resultModulus, result.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, result.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, result.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, result.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that the square root of a complex number can be stored in the same instance.
     */
    @Test
    void sqrt_whenNoResult_updatesInstance() {
        final var randomizer = new UniformRandomizer();
        final var modulus = randomizer.nextDouble(MIN_MODULUS, MAX_MODULUS);
        final var phase = randomizer.nextDouble(MIN_PHASE, MAX_PHASE);

        final var real = modulus * Math.cos(phase);
        final var imaginary = modulus * Math.sin(phase);

        final var c = new Complex(real, imaginary);

        final var resultModulus = Math.sqrt(modulus);
        final var resultPhase0 = SQRT_EXPONENT * phase;
        final var resultReal = resultModulus * Math.cos(resultPhase0);
        final var resultImaginary = resultModulus * Math.sin(resultPhase0);
        final var resultPhase = Math.atan2(resultImaginary, resultReal);

        c.sqrt();
        // check correctness
        assertEquals(resultModulus, c.getModulus(), ABSOLUTE_ERROR);
        assertEquals(resultPhase, c.getPhase(), ABSOLUTE_ERROR);
        assertEquals(resultReal, c.getReal(), ABSOLUTE_ERROR);
        assertEquals(resultImaginary, c.getImaginary(), ABSOLUTE_ERROR);
    }

    /**
     * Checks that equal complex numbers are equal and have the same hash code, whereas different ones are not.
     */
    @Test
    void equals_whenSameAndDifferentValues_returnsExpectedResult() {
        final var randomizer = new UniformRandomizer();
        final var real1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var real2 = 1.0 + real1;
        final var imaginary1 = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary2 = 1.0 + imaginary1;

        final var c1 = new Complex(real1, imaginary1);
        final var c2 = new Complex(real1, imaginary1);
        final var c3 = new Complex(real2, imaginary2);

        //noinspection EqualsWithItself
        assertEquals(c1, c1);
        assertEquals(c1, c2);
        assertNotEquals(c1, c3);
        assertNotEquals(c1, new Object());

        assertEquals(c1.hashCode(), c2.hashCode());
    }

    /**
     * Checks that a complex number built by copying another one is equal to it.
     */
    @Test
    void constructor_whenCopyingValue_createsEqualInstance() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c1 = new Complex(real, imaginary);
        final var c2 = new Complex(c1);

        assertEquals(c1, c2);
    }

    /**
     * Checks that a clone is a different instance equal to the original one.
     *
     * @throws CloneNotSupportedException never happens.
     */
    @Test
    void clone_whenCalled_returnsEqualInstance() throws CloneNotSupportedException {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c1 = new Complex(real, imaginary);

        final var c2 = c1.clone();

        assertEquals(c1, c2);
        assertNotSame(c1, c2);
    }

    /**
     * Checks that copying a value into an instance updates real and imaginary parts.
     */
    @Test
    void copyFrom_whenValidValue_copiesBothParts() {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c1 = new Complex(real, imaginary);
        final var c2 = new Complex();

        assertEquals(real, c1.getReal(), 0.0);
        assertEquals(imaginary, c1.getImaginary(), 0.0);

        assertEquals(0.0, c2.getReal(), 0.0);
        assertEquals(0.0, c2.getImaginary(), 0.0);

        // copy c1 into c2
        c2.copyFrom(c1);

        // check correctness
        assertEquals(real, c2.getReal(), 0.0);
        assertEquals(imaginary, c2.getImaginary(), 0.0);
    }

    /**
     * Checks that a serialized and deserialized complex number is equal to the original one.
     *
     * @throws IOException            if serialization fails.
     * @throws ClassNotFoundException if deserialization fails.
     */
    @Test
    void serialize_whenSerializedAndDeserialized_returnsEqualInstance() throws IOException, ClassNotFoundException {
        final var randomizer = new UniformRandomizer();
        final var real = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var imaginary = randomizer.nextDouble(MIN_RANDOM_VALUE, MAX_RANDOM_VALUE);
        final var c1 = new Complex(real, imaginary);

        final var bytes = SerializationHelper.serialize(c1);
        final var c2 = SerializationHelper.deserialize(bytes);

        assertEquals(c1, c2);
        assertNotSame(c1, c2);
    }

    /**
     * Verifies that a complex number is not equal to null.
     */
    @Test
    void equals_whenNull_returnsFalse() {
        final var c = new Complex(1.0, 2.0);

        //noinspection ConstantValue
        assertFalse(c.equals(null));
    }
}
