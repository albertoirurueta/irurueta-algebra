# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

`irurueta-algebra` is a small Java 21 linear algebra library (Maven, `com.irurueta:irurueta-algebra`), published to Maven Central. It provides a dense `Matrix` type, matrix decompositions (LU, QR, economy QR, RQ, Cholesky, SVD), norm computation, complex numbers, and general-purpose algebra helpers in `Utils`/`ArrayUtils`. It depends on the sibling library `com.irurueta:irurueta-statistics` and is itself a building block for other `irurueta-*` libraries (e.g. geometry, numerical methods).

## Commands

Build and test (default profile runs Checkstyle-independent build; Checkstyle/PMD/SpotBugs/Javadoc reports are Maven `reporting` plugins, not bound to `verify`):

```bash
mvn clean install                         # compile, run tests, install to local repo
mvn test                                  # run the full unit test suite
mvn test -Dtest=MatrixTest                # run a single test class
mvn test -Dtest=MatrixTest#testMultiply   # run a single test method
mvn test -Dtest="LUDecomposer*"           # run tests matching a pattern

mvn clean jacoco:prepare-agent test jacoco:report   # unit tests + JaCoCo coverage report (target/site/jacoco)
mvn checkstyle:checkstyle                 # style report (target/checkstyle-result.xml), rules in checkstyle.xml
mvn pmd:pmd spotbugs:spotbugs             # static analysis reports (target/pmd.xml, target/spotbugsXml.xml)
mvn site                                  # full reporting site (javadoc, coverage, checkstyle, pmd, spotbugs, jxr)
```

Notes:
- Tests use JUnit 5 (Jupiter) and Mockito (`mockito-core`, loaded as an explicit `-javaagent` in surefire's `argLine`); test classes are package-private (`class FooTest`), matching production package structure under `src/test/java/com/irurueta/algebra` and `.../statistics`.
- The `extras` Maven profile (active by default) attaches sources and Javadoc jars; disable it with `-P '!extras'` for plain builds (as CI does).
- The `sign` profile (GPG signing) and deploy to Maven Central require credentials and are only relevant to release CI, not local development.
- A `validate`-phase build step (via `groovy-maven-plugin`) regenerates `src/main/resources/com/irurueta/algebra/build-info.properties` (backing `BuildInfo.java`) on every Maven invocation — this is expected, not a stray diff to "fix", though it can be a spurious uncommitted change worth checking before committing.
- `maven-enforcer-plugin` (`requireReleaseDeps`, `onlyWhenRelease`) fails the build when the project version is a release and any dependency is a SNAPSHOT; development (`-SNAPSHOT`) builds are not affected.

## Architecture

**`Matrix`** (`Matrix.java`) is the central data type: a dense, row/column `double[]`-backed matrix (`Serializable`, `Cloneable`) supporting element access, arithmetic (`add`/`subtract`/`multiply`, both in-place and `*AndReturnNew` variants), Kronecker/element-wise products, transposition, submatrix extraction, and static factories (`identity`, `diagonal`, `createWithUniformRandomValues`, `createWithGaussianRandomValues`, `newFromArray`).

**Decomposers** (`Decomposer.java` abstract base + `LUDecomposer`, `QRDecomposer`, `EconomyQRDecomposer`, `RQDecomposer`, `CholeskyDecomposer`, `SingularValueDecomposer`) all share the same lifecycle contract rather than a shared factory:
- Constructed with (or later given via `setInputMatrix`) the `Matrix` to decompose.
- `isReady()` — has an input matrix been set.
- `isLocked()` / `locked` field — sublcasses set this while `decompose()` runs; setters throw `LockedException` while locked.
- `decompose()` — performs the decomposition; throws `NotReadyException`, `LockedException`, or `DecomposerException` (or subclasses like `NoConvergenceException`, `NonSymmetricPositiveDefiniteMatrixException`).
- `isDecompositionAvailable()` guards subsequent result getters, which otherwise throw `NotAvailableException`.
- `DecomposerType` enumerates the algorithms; there is no `Decomposer.create(type)` factory — callers instantiate the concrete decomposer class directly.

**Norm computers** (`NormComputer.java` abstract base + `FrobeniusNormComputer`, `InfinityNormComputer`, `OneNormComputer`) *do* follow a factory pattern: `NormComputer.create(NormType)` / `NormComputer.create()` (defaults to `NormType.FROBENIUS_NORM`).

**`Utils`** is the high-level static-method entry point most consumers use instead of decomposers directly: `det`, `rank`, `cond`, `solve` (matrix or array right-hand side), `inverse`/`pseudoInverse`, `norm1`/`norm2`/`normF`/`normInf`, `skewMatrix`, `crossProduct`, `isSymmetric`, `trace`. Internally these pick and drive the appropriate `Decomposer`/`NormComputer`. `ArrayUtils` holds the equivalent lower-level array-based numeric helpers.

**`ToeplitzSolver`** is a stateless utility class (not a `Decomposer`) that solves general (`solve`) and symmetric (`solveSymmetric`) square Toeplitz systems on `double[]` arrays with the Levinson recursion, in `O(N²)` time and `O(N)` memory. It throws `SingularMatrixException` when a leading principal minor is zero up to rounding errors, even if the matrix is not singular. `Utils.isToeplitz` detects Toeplitz matrices (rectangular ones too); `Utils.solve` does not dispatch to `ToeplitzSolver`.

**`Complex`** implements complex-number arithmetic used by `SingularValueDecomposer`/eigen-related code paths.

**Exception hierarchy**: `AlgebraException` is the common checked-exception root; most public algebra methods throw one of its subclasses (`WrongSizeException`, `SingularMatrixException`, `RankDeficientMatrixException`, `DecomposerException` and its subclasses, `NotReadyException`, `NotAvailableException`, `LockedException`) rather than unchecked exceptions — check a method's `throws` clause to know which of these can surface.

**`com.irurueta.statistics`** (small, separate from the main `algebra` package): `MultivariateNormalDist` and `MultivariateGaussianRandomizer`, plus `InvalidCovarianceMatrixException` — used together with `Matrix`/decomposers for Gaussian sampling and covariance validation. `MultivariateNormalDist` is `Serializable` and `Copyable` (deep copies). Its `cdf` is a product of one-dimensional probabilities along the basis of the covariance, while `jointCdf` is a Monte Carlo (Genz) estimate of the joint probability along the original axes. `MultivariateGaussianRandomizer` does not extend `Randomizer` (whose contract is scalar): it wraps a `GaussianRandomizer`, copies the mean and covariance it receives and returns, and converts from/to `MultivariateNormalDist` (`setDistribution`/`getDistribution`).

## irurueta dependencies

Reuse code from the `com.irurueta` libraries this repository depends on; do not reimplement what they already provide.

- Before implementing a new algorithm or utility, check the source code of the irurueta dependencies declared in `pom.xml` for an implementation that can be reused. If one covers the need, use it instead of writing a new one here.
- When an irurueta dependency's version is updated in `pom.xml`, check the sources of the new version (and its changelog, if any) for changed behaviour or new functionality that affects code in this repository.
- The sources are published to Maven Central as a `-sources.jar` next to each binary (group `com.irurueta`). Get them for the exact version declared in `pom.xml` with `mvn dependency:sources`, or for a single artifact with `mvn dependency:get -Dartifact=com.irurueta:<artifact>:<version>:jar:sources`. They are then in the local Maven repository at `~/.m2/repository/com/irurueta/<artifact>/<version>/<artifact>-<version>-sources.jar`.

Current irurueta dependencies:

| Artifact | Version | Scope | Used for |
|---|---|---|---|
| `com.irurueta:irurueta-statistics` | 1.5.0-SNAPSHOT | compile | Random number generation in main code (`UniformRandomizer`, `GaussianRandomizer`, e.g. `Matrix.createWithUniformRandomValues` / `createWithGaussianRandomValues`); randomizers and statistical distributions must come from this library rather than being written here. `MultivariateNormalDist` implements its `Copyable` and uses `NormalDist` (one-dimensional c.d.f. and its inverse) and `UniformRandomizer` (`jointCdf`). `MultivariateGaussianRandomizer` uses `GaussianRandomizer`. |

This repository also has its own `com.irurueta.statistics` package (`MultivariateNormalDist`, `MultivariateGaussianRandomizer`, `InvalidCovarianceMatrixException`), which shares its package name with `irurueta-statistics`. A class in `com.irurueta.statistics` may therefore come from either one: check both before adding anything to that package, and never duplicate a class that already exists in the dependency.

## Code style

- `checkstyle.xml` enforces (among others): 120-char line length, no tabs, mandatory Javadoc on every package (`JavadocPackage` — hence a `package-info.java` per package, except `com.irurueta.statistics`, which must not have one because it clashes with the one in `irurueta-statistics`; suppressed in `checkstyle.xml` until issue #52 moves the package), braces required on all blocks, `HiddenField`, `MagicNumber`, max 2 declared exception types per `throws` clause (`ThrowsCount`), and `MissingOverride`/`MissingDeprecated` annotation checks.
- Constructor/method parameters are consistently declared `final`.
- Every public/protected member carries a Javadoc block (see `Decomposer.java` for the house style: full explanation of state transitions and `@throws` semantics per method).

### Conventions

- Member order: constants, fields, constructors, methods, nested types; each group from public to private. Overloads are contiguous, with the `*AndReturnNew` variant right after them. Private helpers go at the bottom, never next to their caller.
- Use `final var` for inferable locals; keep an explicit type only where it carries information (a numeric width that matters, a required supertype) or where `var` cannot be used (array initialisers). Make every local `final` unless it is reassigned, and avoid `Type x = null;` locals: create and return the value inside the `try` instead.
- Never swallow exceptions: unreachable internal exception paths throw `IllegalStateException` wrapping the cause.
- No redundant `this.`; utility classes are `final` with a private constructor.
- Tests: name methods `methodBeingTested_whenCondition_expectedResult`, one behaviour per test, use JUnit `Assertions` only, use Mockito `CALLS_REAL_METHODS` mocks for abstract classes (no hand-written fakes), one `*Test` per public class, package-private test classes, Javadoc on test classes, methods, fields and helpers, and named constants instead of magic numbers.
- Checkstyle enforces `DeclarationOrder`, `OverloadMethodsDeclarationOrder` and `MagicNumber` (among others).
