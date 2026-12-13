# Implementation plan: covariance validity checks in `Utils` (finite, symmetric, positive (semi-)definite)

## Task summary

Add to `com.irurueta.algebra.Utils` methods that check whether a matrix is a valid covariance matrix: square, with
finite elements, symmetric and positive definite or positive semi-definite. Dependent libraries then no longer need
element-by-element code. The first consumer is irurueta-android-navigation-inertial, which will replace its local
`processors/external/CovarianceChecks.kt` helper (commit `6558693`). That helper runs once per measurement, so a path
with no allocation is required.

Choices made on the user's behalf, or confirmed with the user:
- **Relative threshold, mirroring `CovarianceChecks.kt`** (user's reference). With `scale` = the largest diagonal
  element of the checked block (`1.0` when that is `0`), the absolute tolerance is `tol = threshold * scale`. The
  same `tol` is used for:
  - symmetry: `|a_ij - a_ji| <= tol`;
  - definiteness: factorisation pivots, which have the units of the diagonal.
  New constant `DEFAULT_COVARIANCE_THRESHOLD = 1e-9`, the helper's `TOLERANCE`.
- **Variances are never negative**: any diagonal element `< 0` returns `false`, with no tolerance, as in the helper.
- **Algorithm: symmetrically pivoted Cholesky/LDLᵀ with a tolerance**, valid for any size. This is the standard
  rank-revealing test for semi-definiteness. Leading principal minors alone are not enough, as the issue notes, and
  the helper's 2x2-minors + determinant test is only correct up to 3x3 (and only by luck of the 2x2 minors).
  On a copy of the symmetrised block `(a_ij + a_ji) / 2`, step `k` picks the largest remaining diagonal element `d`:
  - `d > tol`: swap it into position `k` (symmetric row/column swap) and update the Schur complement
    `s_ij -= s_ik * s_jk / s_kk` for `i, j > k`.
  - `d <= tol`: the matrix is positive semi-definite if and only if every remaining element of the Schur complement
    has `|s_ij| <= tol` (its diagonal is then also `>= -tol`). It is not positive definite.
  - Positive definite means that all `n` pivots are `> tol`.
  The method costs `O(n³)` time and allocates nothing beyond the `n*n` workspace.
- **API for allocation-free callers** (user's choice: workspace + block). Each check has three overloads:
  - `(Matrix m, double threshold)`: the whole matrix; non-square returns `false`; allocates an `n*n` `double[]`.
  - `(Matrix m)`: delegates with `DEFAULT_COVARIANCE_THRESHOLD`.
  - `(Matrix m, int n, double threshold, double[] workspace)`: the leading `n x n` block of `m`, which needs at least
    `n` rows and `n` columns. `workspace.length >= n * n`. Nothing is allocated. The caller's
    `isValid(m, n, false)` becomes `Utils.isValidCovariance(m, n, 1e-9, workspace)`.
- **`isValidCovariance` is the semi-definite check** (a covariance may be singular, for example a component that is
  exactly known). No extra flag: callers that need a strictly positive definite covariance use
  `isSymmetricPositiveDefinite`, which is documented as the strict variant.
  - The helper's `strictlyPositive = true` mode (only a positive diagonal) maps to `isSymmetricPositiveDefinite`.
  - This is slightly stricter: it also rejects singular matrices with a positive diagonal, such as perfectly
    correlated components.
  - The Javadoc of `isValidCovariance` says this explicitly.
- **Argument validation**:
  - A negative or `NaN` threshold throws `IllegalArgumentException`. It is `!(threshold >= MIN_THRESHOLD)`, so `NaN`
    is rejected too; the existing methods only reject negatives.
  - In the block overloads, `n < 1`, `n > m.getRows()`, `n > m.getColumns()` or `workspace.length < n * n` throw
    `IllegalArgumentException`.
  - A `NaN`/infinite element always returns `false`, never an exception.
- **`isFinite(Matrix m)`** loops over `m.getBuffer()` with `Double.isFinite`; it has no threshold and allocates
  nothing. A block variant isn't needed publicly: the block overloads check finiteness of their block internally.
- **Release** (last acceptance criterion) is out of scope for this PR. The `iru-release` flow owns it, together with
  `whats-new.adoc` and `CHANGELOG.md`. The current version is `1.7.0-SNAPSHOT`.

Source: GitHub issue #45
Base branch: develop
Evidence: none

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Verification method | Covered by tasks | Evidence |
|---|---|---|---|---|
| 1 | "The methods above exist in `Utils` with complete Javadoc, including what the threshold means and how singular covariances are treated." | unit tests `UtilsTest` + `iru-java-javadoc` audit | Task 1, Task 3.2 | text |
| 2 | "Unit tests in `UtilsTest` cover: identity and diagonal matrices, a full positive definite matrix, a singular but valid covariance (a zero variance, and a rank-deficient full matrix), an indefinite matrix whose 2x2 principal minors are all non-negative but whose determinant is negative, a non-symmetric matrix just inside and just outside the threshold, `NaN` and infinite elements, non-square matrices, a negative threshold, and sizes 1x1, 2x2, 3x3 and a larger one." | unit tests `UtilsTest` | Task 2 | text |
| 3 | "`mvn clean install` passes, including Checkstyle, PMD, CPD and SpotBugs." | full build + static analysis via `iru-gate-runner` | Task 3.1 | text |
| 4 | "Released in a new irurueta-algebra version so that the follow-up in irurueta-android-navigation-inertial can be completed." | manual: release cut with `/iru-release` after merge (out of this PR's scope); the PR leaves the code releasable and documents the API | Task 4 | none |

## Current code state

Single-module Maven Java 21 library (`java-library`, no wrapper). It uses JUnit 5 and Mockito. Checkstyle, PMD/CPD and
SpotBugs are report plugins (`checkstyle.xml`, `spotbugs-exclude.xml`): 120-char lines, `MagicNumber`, `HiddenField`,
`DeclarationOrder`, `OverloadMethodsDeclarationOrder`, `ThrowsCount`, final parameters, and Javadoc on every public
member. `CLAUDE.md` conventions:
- `final var` locals;
- private helpers at the bottom of the class;
- overloads contiguous;
- tests named `method_whenCondition_expected`, one behaviour per test, named constants.

- `src/main/java/com/irurueta/algebra/Utils.java` (1943 lines):
  - Constants are at lines 31–59: `DEFAULT_SYMMETRIC_THRESHOLD`, `DEFAULT_ORTHOGONAL_THRESHOLD`,
    `DEFAULT_TRIANGULAR_THRESHOLD`, `DEFAULT_TOEPLITZ_THRESHOLD` (all `1e-12`), `EPSILON`, `MIN_THRESHOLD = 0.0`.
    Private constants and messages follow, for example `MATRIX_NOT_SQUARE_MESSAGE`.
  - `isSymmetric(m, threshold)` (line 1121) is the template: negative threshold → `IllegalArgumentException`,
    `rows != columns` → `false`, nested `getElementAt` loops with an absolute comparison. The default overload
    delegates to it.
  - `isToeplitz` (line 1313) documents and implements `NaN` rejection with negated comparisons.
  - `isOrthonormal(Matrix)` ends at line ~1373. The new public methods go right after it, before `dotProduct`.
  - Private helpers (`internalSkewMatrix`, `checkSkewJacobianSize`, `fillSkewJacobian`) are at the end, from line
    1895. The new private helper goes there.
- `Matrix` is column-major: element `(i, j)` is at `getBuffer()[i + j * rows]`. `getBuffer()` returns the internal
  array without copying.
- `CholeskyDecomposer.decompose()` allocates a new `Matrix` for R and uses exact symmetry (`a_kj == a_jk`), with no
  tolerance and no semi-definite answer. It is not reused; the tests only use it to cross-check SPD results.
- Allocation-free precedents: `InPlaceLU` (`.archive/implementation_plan_32.md`) and `RobustPredicates` (`Double.isFinite`).
- `src/test/java/com/irurueta/algebra/UtilsTest.java` (3382 lines) has the existing constants `NEGATIVE_THRESHOLD`,
  `INSIDE_DIVISOR`, `OUTSIDE_MULTIPLIER`, `RECTANGULAR_MULTIPLIER`, `MIN_ROWS`, `MAX_ROWS`, `TIMES` and `ABSOLUTE_ERROR`.
  `isSymmetric_whenPerturbedMatrix_…` at line 1168 shows the naming style.
- Docs: `docs/modules/ROOT/pages/usage.adoc` has a "Check matrix structure" section (lines ~140–157) with
  `isSymmetric`/`isToeplitz` snippets.
- Precedent plan: `.archive/implementation_plan_24.md` (`isUpperTriangular`/`isLowerTriangular` in `Utils`).

## Implementation steps

### Group 1: implementation and tests (Parallelizable: no — Task 2 tests the methods Task 1 introduces, in the same validation bucket)

- [x] Task 1. Add the covariance checks to `Utils` _(java)_ — implemented in `Utils.java`; group validation pending.
  - [x] Task 1.1. In `Utils.java`, after `DEFAULT_TOEPLITZ_THRESHOLD`, add with Javadoc stating that it is a relative
    tolerance scaled by the largest diagonal element:
    ```java
    public static final double DEFAULT_COVARIANCE_THRESHOLD = 1e-9;
    ```
    Also add private message constants for the new `IllegalArgumentException`s if messages are used, for example
    `"n must be between 1 and the number of rows and columns of the matrix"` and
    `"workspace must have at least n * n elements"`.
  - [x] Task 1.2. Add `public static boolean isFinite(final Matrix m)`. It loops over `m.getBuffer()` and returns
    `false` at the first `!Double.isFinite(v)`. The Javadoc says it returns `false` for `NaN`, `+Inf` and `-Inf`, that
    an empty matrix can't exist, and that it does not allocate.
  - [x] Task 1.3. Add the private helper at the bottom of the class, next to the other private helpers:
    ```java
    private static boolean isPositiveSemiDefiniteBlock(final Matrix m, final int n, final double threshold,
            final double[] workspace, final boolean definite)
    ```
    Assumes the arguments are already validated. Steps:
    1. If any element of the block is not finite, return `false`.
    2. If any diagonal element `< 0.0`, return `false`. Otherwise `scale = max diagonal`; `tol = threshold * scale`,
       or `threshold` when `scale == 0.0`.
    3. If `|a_ij - a_ji| > tol` for any `i < j`, return `false`. Use `!(abs <= tol)` style comparisons so `NaN`
       can't slip through.
    4. Copy the symmetrised block column-major into `workspace` (`w[i + j * n] = (a_ij + a_ji) / 2`).
    5. Pivoted elimination for `k = 0..n-1`:
       - find `p = argmax_{i >= k} w[i + i * n]`;
       - if `w[p + p * n] <= tol`: return `!definite && every |w[i + j * n]| <= tol for i, j >= k`;
       - otherwise swap rows and columns `k` and `p` symmetrically in the trailing block, and for `i, j > k` apply
         `w[i + j * n] -= w[i + k * n] * w[k + j * n] / w[k + k * n]`.
    6. Return `true` after the loop: all pivots were `> tol`.

    Keep it free of allocation and under PMD's complexity limits. Split it into small private helpers if needed, for
    example `checkFiniteNonNegativeDiagonalBlock`, `symmetricBlockTolerance` and `pivotedCholeskyIsPsd`.
  - [x] Task 1.4. Add the argument validation helper `private static void checkThreshold(final double threshold)`,
    which throws when `!(threshold >= MIN_THRESHOLD)`. Add
    `private static void checkBlock(final Matrix m, final int n, final double[] workspace)`, which throws
    `IllegalArgumentException` when `n < 1 || n > m.getRows() || n > m.getColumns() || workspace.length < n * n`.
  - [x] Task 1.5. Add the three overloads of `isSymmetricPositiveDefinite`, contiguous, in this order:
    - `(Matrix m, int n, double threshold, double[] workspace)`: validate, then
      `isPositiveSemiDefiniteBlock(..., true)`;
    - `(Matrix m, double threshold)`: validate the threshold; `false` if not square; otherwise allocate
      `new double[n * n]` and delegate;
    - `(Matrix m)`: delegates with `DEFAULT_COVARIANCE_THRESHOLD`.
    The Javadoc explains the relative threshold (`threshold * max diagonal`, or `threshold` alone for a zero
    diagonal), symmetry up to that tolerance, positive definiteness meaning all pivoted-Cholesky pivots `> tol`, the
    `false` cases (non-square, non-finite, negative variance), the exceptions, and that the block/workspace overload
    does not allocate.
  - [x] Task 1.6. Add the same three overloads of `isSymmetricPositiveSemiDefinite`, with `definite = false`. The
    Javadoc states that eigenvalues down to `-tol` (zero up to rounding) are accepted, so singular matrices are
    accepted.
  - [x] Task 1.7. Add the same three overloads of `isValidCovariance`, delegating to
    `isSymmetricPositiveSemiDefinite`. The Javadoc says:
    - a covariance may be singular, for example when a component is exactly known;
    - `isSymmetricPositiveDefinite` is the strict variant;
    - variances (diagonal) must be non-negative;
    - the leading-block overload lets a 2D covariance stored in the upper-left block of a 3x3 matrix be checked
      without allocation.
  - [x] Task 1.8. Make sure that Checkstyle `OverloadMethodsDeclarationOrder`/`DeclarationOrder` hold, and that every
    literal (`2.0` for symmetrisation and so on) is a named constant or is acceptable to `MagicNumber`.
- [x] Task 2. Add unit tests in `UtilsTest` _(java)_ — tests added in `UtilsTest.java`, passing; group validation pending.
  - [x] Task 2.1. `isFinite`:
    - a random matrix → `true`;
    - a matrix with a `NaN` element → `false`;
    - a matrix with `+Infinity` → `false`;
    - a matrix with `-Infinity` → `false`.
  - [x] Task 2.2. Positive definite cases, all `true` for SPD, SPSD and `isValidCovariance` (default and explicit
    threshold):
    - identity of sizes 1, 2, 3 and 10;
    - a diagonal matrix with positive entries of very different scales, for example `1e6` and `1e-6`;
    - a full positive definite matrix `A Aᵀ + I` (random `A`, sizes 2, 3 and 10). Cross-check against
      `CholeskyDecomposer.isSPD()`.
  - [x] Task 2.3. Singular but valid covariance, `true` for SPSD and `isValidCovariance` and `false` for SPD:
    - a diagonal matrix with one zero variance;
    - a rank-deficient full matrix `B Bᵀ` (3x3 with `B` 3x2; 10x10 with `B` 10x4);
    - the zero matrix.
  - [x] Task 2.4. Indefinite matrix whose 2x2 principal minors are all non-negative but whose determinant is
    negative: `[[1,1,0],[1,1,1],[0,1,1]]` (minors 0, 1, 0; det −1). It is `false` for all three checks. Also:
    - a negative diagonal element → `false`;
    - a zero diagonal element with a non-zero off-diagonal element `[[0,1],[1,1]]` → `false` for SPSD;
    - a 1x1 matrix `[-1]` → `false`; `[0]` → SPSD `true`, SPD `false`; `[2]` → all `true`.
  - [x] Task 2.5. Symmetry threshold:
    - a symmetric PD matrix with `a_01` perturbed by `threshold * scale / INSIDE_DIVISOR` → `true`;
    - perturbed by `threshold * scale * OUTSIDE_MULTIPLIER` → `false`.
    Check this with the default threshold and an explicit one, to show that the tolerance is relative: the same
    relative perturbation behaves the same when the matrix is scaled by `1e6`.
  - [x] Task 2.6. Non-finite and non-square inputs:
    - `NaN`, `+Inf` and `-Inf` in the diagonal and off the diagonal → `false` for all three checks, with no exception;
    - non-square matrices (more rows than columns, more columns than rows) → `false`.
  - [x] Task 2.7. Argument errors: `assertThrows(IllegalArgumentException.class, …)` for:
    - a negative threshold and a `NaN` threshold, on every overload;
    - in the block overloads: `n = 0`, `n > rows`, `n > columns`, and a workspace shorter than `n * n`.
  - [x] Task 2.8. Leading block:
    - a 3x3 matrix whose upper-left 2x2 block is a valid covariance but whose full 3x3 is not (for example a
      negative `a_22`) → block `n = 2` is `true` and `n = 3` is `false`;
    - a non-square 3x4 matrix with a valid 3x3 leading block → `true` for `n = 3`;
    - reusing the same workspace across calls gives the same results.
  - [x] Task 2.9. Name the tests `method_whenCondition_expected`, with one behaviour each, Javadoc on each test and on
    the new constants, and named constants for the literals.
  - [x] Task 2.10. Delegate running the tests to the `iru-gate-runner` agent
    (`Skill iru-java-test` with selector `UtilsTest`) rather than running them in the main conversation.

### Group 2: gates and documentation (Parallelizable: no — depends on Group 1, and Task 4 documents the API Task 1 adds)

- [x] Task 3. Verify gates _(java)_ — build, tests, Checkstyle/PMD/CPD/SpotBugs clean for Utils; 100% line/branch on new members.
  - [x] Task 3.1. Run `mvn -P '!extras' clean install` (tests, JaCoCo) through `iru-gate-runner`, and confirm that:
    - Checkstyle, PMD/CPD and SpotBugs report no new findings for `Utils.java` and `UtilsTest.java`;
    - the new members have 100% line and branch coverage.
  - [x] Task 3.2. Audit the Javadoc of every new constant and method (`iru-java-javadoc Utils`), and make sure no
    `build-info.properties` change is staged.
- [x] Task 4. Update the documentation
  - [x] Task 4.1. Run `/iru-update-docs` to extend the "Check matrix structure" section of
    `docs/modules/ROOT/pages/usage.adoc` with snippets of:
    - `Utils.isFinite(a)`;
    - `Utils.isValidCovariance(cov)`, `Utils.isSymmetricPositiveDefinite(cov)` and
      `Utils.isSymmetricPositiveSemiDefinite(cov)`;
    - the allocation-free block overload (`Utils.isValidCovariance(cov3x3, 2, Utils.DEFAULT_COVARIANCE_THRESHOLD,
      workspace)`).
    Include a sentence on the relative threshold and on singular covariances. Do not edit `whats-new.adoc` or
    `CHANGELOG.md`: the `iru-release` flow owns them.
