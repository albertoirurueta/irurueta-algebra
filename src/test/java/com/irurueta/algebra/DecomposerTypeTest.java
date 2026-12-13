/*
 * Copyright (C) 2026 Alberto Irurueta Carro (alberto@irurueta.com)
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

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/**
 * Tests for {@link DecomposerType}.
 */
class DecomposerTypeTest {

    /**
     * Checks that all constants are returned in declaration order.
     */
    @Test
    void values_whenCalled_returnsAllTypesInDeclarationOrder() {
        assertArrayEquals(new DecomposerType[]{
                DecomposerType.LU_DECOMPOSITION,
                DecomposerType.QR_DECOMPOSITION,
                DecomposerType.QR_ECONOMY_DECOMPOSITION,
                DecomposerType.RQ_DECOMPOSITION,
                DecomposerType.CHOLESKY_DECOMPOSITION,
                DecomposerType.SINGULAR_VALUE_DECOMPOSITION
        }, DecomposerType.values());
    }

    /**
     * Checks that every constant can be obtained from its name.
     */
    @Test
    void valueOf_whenValidName_returnsConstant() {
        for (final var type : DecomposerType.values()) {
            assertSame(type, DecomposerType.valueOf(type.name()));
        }
        assertEquals(DecomposerType.LU_DECOMPOSITION, DecomposerType.valueOf("LU_DECOMPOSITION"));
    }
}
