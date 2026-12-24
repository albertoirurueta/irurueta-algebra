# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `MultivariateNormalDist` is now `Serializable` and `Copyable` (`copy`, `copyFrom`, `copyTo` and a copy
  constructor).
- `MultivariateNormalDist.jointCdf`, a Monte Carlo estimate of the joint cumulative probability, with a configurable
  number of samples and randomizer.
- `MultivariateGaussianRandomizer`: constructors from a number of dimensions or a `MultivariateNormalDist`,
  `getInternalRandom`, `setInternalRandom`, `setSeed`, `getDimensions`, `setMean`, `setCovariance`,
  `getDistribution`, `setDistribution`, and `nextSamples` to generate several samples at once.

### Changed

- `MultivariateGaussianRandomizer` copies the mean and covariance it receives, and `getMean` and `getCovariance`
  return copies.
- Updated the `irurueta-statistics` dependency to 1.5.0-SNAPSHOT.
- The build of a release version now fails if it depends on SNAPSHOT versions (`maven-enforcer-plugin`).

### Removed

- Removed `package-info.java` from the `com.irurueta.statistics` package, because it clashed with the one in the
  `irurueta-statistics` library.

### Fixed

- `MultivariateGaussianRandomizer` samples are no longer altered by modifying the mean or covariance outside of the
  randomizer, and infinite covariances are now rejected with `InvalidCovarianceMatrixException`.
- `ArrayUtils.angle` no longer returns `NaN` for opposite arrays when rounding errors make their cosine smaller than
  -1.
- `SingularValueDecomposer.getRange` and `getNullspace` variants storing the result in a provided matrix now throw
  `NotAvailableException`, as documented, instead of `IllegalStateException` when the rank or the nullity is zero.

## [1.7.0] - 2026-12-13

### Added

- `Utils` covariance validity checks: `isFinite(Matrix)`, `isSymmetricPositiveDefinite`,
  `isSymmetricPositiveSemiDefinite` and `isValidCovariance`, with optional threshold overloads and the
  `DEFAULT_COVARIANCE_THRESHOLD` constant (`1e-9`).

### Changed

- `ArrayUtils`, `Utils` and `GaussJordanElimination` are now `final`.
- Unreachable internal exception paths now throw `IllegalStateException` instead of being ignored.
- `Matrix.diagonal(double[])` and `Matrix.newFromArray(...)` now throw `IllegalArgumentException` for an empty array
  instead of returning `null`.
- Tests and code were restyled to the project conventions (member ordering, `final var`, test naming).
- Updated the `irurueta-statistics` dependency to 1.4.2.

## [1.6.0] - 2026-12-09

### Added

- `InPlaceLU`: allocation-free determinant (`detInPlace`, `signOfDeterminant`) and linear solve (`decompose`,
  `luSolveInPlace`, `solveInPlace`) operating in place on caller-provided column-major `double[]` workspaces.
- `RobustPredicates`: exact sign (`-1`, `0`, `+1`) of the determinant of `n×n` matrices (`n` from 2 to 10) via
  `detSign`, using an allocation-free floating-point filter with a rigorous forward error bound and an exact
  `BigDecimal` fallback, plus the `orientSign` and `inSphereSign` geometric predicates for points in any
  dimension.
- `ToeplitzSolver`: solves general (`solve`) and symmetric (`solveSymmetric`) Toeplitz systems of linear equations
  in `O(N²)` time and `O(N)` additional memory, using the Levinson recursion.
- `Utils.isToeplitz` check (with and without an explicit threshold), using a new default threshold of `1e-12`.

## [1.5.0] - 2026-12-05

### Added

- `Utils.isUpperTriangular`/`isLowerTriangular` checks (with and without an explicit threshold), using a new
  default threshold of `1e-12`.
- `SingularValueDecomposer.getEps()`/`setEps(double)` to make the SVD convergence tolerance configurable; the
  default (`1e-12`) is unchanged.

### Changed

- `Utils.pseudoInverse(double[])` now delegates to the `Matrix` overload.

### Fixed

- `RQDecomposer.getQ()` no longer risks a null dereference.

## [1.4.1] - 2026-11-13

### Changed

- Raised the compiled bytecode target from Java 17 to Java 21 (`maven.compiler.source`/`target`); consumers now
  need a Java 21 runtime.
- Updated the `irurueta-statistics` dependency to 1.4.1.

## [1.4.0] - 2026-07-06

### Added

- Antora documentation site (`docs/`) with dedicated pages for each decomposition algorithm (LU, QR, economy QR,
  RQ, Cholesky, SVD), each norm computer (Frobenius, infinity, one-norm), Gauss-Jordan elimination, installation,
  and an API reference, published to GitHub Pages alongside the existing Maven site report.

### Changed

- Rewrote `README.md`.
- Updated CI workflows (`develop.yml`, `master.yml`) to build and publish the Antora site.
- Updated the `irurueta-statistics` dependency to 1.4.0.

No changes were made to the library's public API or runtime behavior in this release.

## [1.3.2] - 2025-09-22

### Removed

- Removed the stray `package-info.java` from the `com.irurueta.statistics` package.

## [1.3.1] - 2025-09-18

### Changed

- Removed the unused Maven Central snapshot `distributionManagement`/`repositories` sections from `pom.xml`.
- Updated JUnit Jupiter to 5.13.4, `irurueta-statistics` to 1.3.4, and other build plugin versions (GPG plugin
  and related tooling).
- Updated GitHub Actions workflows (`develop.yml`, `manual_develop.yml`, `master.yml`).

## [1.3.0] - 2024-10-19

### Changed

- Migrated the project from Java 7 to Java 17 and adopted modern language features (`var` type inference,
  pattern-matching `instanceof`).
- Migrated the test suite from JUnit 4 to JUnit 5.
- Replaced the unmaintained `findbugs-maven-plugin` with `spotbugs-maven-plugin`, and updated the
  Surefire/Failsafe/JaCoCo/Checkstyle/PMD/JXR/site plugin versions.
- Updated the `irurueta-statistics` dependency to 1.3.2.
- Reformatted source code to a consistent 120-character line length.

No changes were made to the library's public API in this release.

## [1.2.0] - 2023-11-17

### Changed

- Updated the `irurueta-statistics` dependency to 1.2.0.
- Minor Javadoc wording fixes and build tooling touch-ups.

No changes were made to the library's public API in this release.

## [1.1.0] - 2021-12-11

### Added

- Initial release of the algebra library.
- Dense `Matrix` type with element access, arithmetic operations (add, subtract, multiply, Kronecker and
  element-wise products, transposition), submatrix extraction, and factory methods (identity, diagonal, random
  values, from array).
- `Complex` number arithmetic.
- Matrix decomposition algorithms: LU, QR, economy QR, RQ, Cholesky, and Singular Value Decomposition (SVD), plus
  Gauss-Jordan elimination.
- Norm computation (Frobenius, infinity, one-norm) via a `NormComputer` factory.
- High-level `Utils`/`ArrayUtils` helpers for determinant, rank, condition number, linear system solving, matrix
  inversion/pseudo-inverse, cross product, skew matrix, and symmetry checks.
- `com.irurueta.statistics` package with `MultivariateNormalDist` and `MultivariateGaussianRandomizer` for
  Gaussian sampling and covariance validation.
- Dedicated checked-exception hierarchy (`AlgebraException` and its subclasses) for algebra error conditions.

[Unreleased]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.7.0...HEAD
[1.7.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.6.0...1.7.0
[1.6.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.5.0...1.6.0
[1.5.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.4.1...1.5.0
[1.4.1]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.4.0...1.4.1
[1.4.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.3.2...1.4.0
[1.3.2]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.3.1...1.3.2
[1.3.1]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.3.0...1.3.1
[1.3.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.2.0...1.3.0
[1.2.0]: https://github.com/albertoirurueta/irurueta-algebra/compare/1.1.0...1.2.0
[1.1.0]: https://github.com/albertoirurueta/irurueta-algebra/releases/tag/1.1.0
