# Implementation plan: add isUpperTriangular / isLowerTriangular to Utils

## Task summary

Add triangular-matrix checks to `com.irurueta.algebra.Utils` so dependent libraries (first consumer:
irurueta-geometry#44, `PinholeCameraIntrinsicParameters`) no longer check matrix elements one by one. Four new public
static methods, in the style of the existing `isSymmetric`/`isOrthogonal`:

- `isUpperTriangular(Matrix, double threshold)` / `isUpperTriangular(Matrix)`
- `isLowerTriangular(Matrix, double threshold)` / `isLowerTriangular(Matrix)`

Behaviour: upper triangular when every element below the main diagonal has `abs(value) <= threshold` (lower: every
element above the diagonal); non-square matrices return `false`; a negative threshold throws
`IllegalArgumentException` (`threshold < MIN_THRESHOLD`).

Choices made on the user's behalf:
- New constant `DEFAULT_TRIANGULAR_THRESHOLD = 1e-12`, equal to the other default thresholds (`DEFAULT_SYMMETRIC_THRESHOLD`,
  `DEFAULT_ORTHOGONAL_THRESHOLD`), shared by both methods as the issue suggests.
- The comparison is `abs(value) > threshold` -> `false`, so values exactly equal to the threshold are accepted
  ("less than or equal"), as the issue states.
- Release of a new version (last acceptance criterion of the issue) is out of scope for this PR; it is done by the
  `iru-release` flow, which also updates `whats-new.adoc` and `CHANGELOG.md`. Current version is `1.5.0-SNAPSHOT`.
- No public API change besides the additions; `build-info.properties` must not be committed.

Source: GitHub issue #24
Base branch: develop

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Covered by tasks |
|---|---|---|
| 1 | "The four methods above exist in `Utils` with complete Javadoc." | Task 1, Task 3 |
| 2 | "Unit tests in `UtilsTest` cover: upper/lower triangular matrices, diagonal matrices (both true), full matrices (false), values just inside/outside the threshold, non-square matrices (false), and negative threshold (exception)." | Task 2 |
| 3 | "`mvn clean install` passes, including Checkstyle, PMD, CPD and SpotBugs." | Task 3 |
| 4 | "Released in a new irurueta-algebra version so that irurueta-geometry#44 can be completed." | derived: out of this PR's scope (release flow, `iru-release`); the PR leaves the code releasable and documents the new API (Task 4) |

## Current code state

Single-module Maven Java 21 library (`java-library`, no wrapper). JUnit 5; Checkstyle/PMD/SpotBugs are report plugins
configured by `checkstyle.xml` and `spotbugs-exclude.xml` (120-char lines, `MagicNumber`, `HiddenField`, final params,
Javadoc on every public member).

- `src/main/java/com/irurueta/algebra/Utils.java`:
  - constants at lines 31-47 (`DEFAULT_SYMMETRIC_THRESHOLD`, `DEFAULT_ORTHOGONAL_THRESHOLD`, `EPSILON`, `MIN_THRESHOLD`);
  - `isSymmetric(m, threshold)` (line 1137) is the template: negative-threshold check, `rows != columns` -> `false`,
    nested loops over `Matrix.getElementAt(row, column)`, early return `false`; `isSymmetric(m)` (line 1165) delegates
    with the default threshold. `isOrthogonal` (1179/1217) follows the same shape.
  - New methods belong right after `isOrthogonal(Matrix)` / before `checkSkewJacobianSize` (line ~1221), or after
    `isOrthonormal` (line ~1276).
- `src/test/java/com/irurueta/algebra/UtilsTest.java`: `testIsSymmetric` (line 705) and
  `testIsOrthonormalAndIsOrthogonal` (line 737); constants `MIN_ROWS = 1`, `MAX_ROWS = 50`, `ABSOLUTE_ERROR = 1e-6`,
  `TIMES = 10`; negative thresholds are checked with `assertThrows(IllegalArgumentException.class, ...)`.
- Docs: `docs/modules/ROOT/pages/usage.adoc` ("Compute norms, rank, determinant and condition number" section, lines
  ~97-109) lists `Utils` helpers; `whats-new.adoc` and `CHANGELOG.md` are maintained by the release flow.
- Precedent: `.archive/implementation_plan_22.md` (static-analysis cleanup) for plan format and style constraints.

## Implementation steps

### Group 1: implementation and tests (Parallelizable: no — Task 2 tests the methods Task 1 introduces)

- [x] Task 1. Add the triangular checks to `Utils` _(java)_ — implemented in `Utils.java`; new members 100% line/branch coverage, no new Checkstyle/PMD/SpotBugs/CPD issues, Javadoc build OK.
  - [x] Task 1.1. In `src/main/java/com/irurueta/algebra/Utils.java` add, next to the other default thresholds, with
    Javadoc:
    ```java
    /**
     * Constant defining the default threshold to determine whether a matrix is
     * upper or lower triangular.
     */
    public static final double DEFAULT_TRIANGULAR_THRESHOLD = 1e-12;
    ```
  - [x] Task 1.2. Add `public static boolean isUpperTriangular(final Matrix m, final double threshold)`: throw
    `IllegalArgumentException` if `threshold < MIN_THRESHOLD`; return `false` if `m.getRows() != m.getColumns()`;
    for `j` in `0..length-1`, `i` in `j+1..length-1` return `false` if `Math.abs(m.getElementAt(i, j)) > threshold`
    (elements strictly below the diagonal); otherwise `true`. Complete Javadoc (`@param m`, `@param threshold`,
    `@return`, `@throws IllegalArgumentException`).
  - [x] Task 1.3. Add `public static boolean isUpperTriangular(final Matrix m)` delegating with
    `DEFAULT_TRIANGULAR_THRESHOLD`, with Javadoc.
  - [x] Task 1.4. Add `public static boolean isLowerTriangular(final Matrix m, final double threshold)`: same checks,
    but test the elements strictly above the diagonal (`getElementAt(j, i)` for `i > j`), with Javadoc.
  - [x] Task 1.5. Add `public static boolean isLowerTriangular(final Matrix m)` delegating with
    `DEFAULT_TRIANGULAR_THRESHOLD`, with Javadoc.
- [x] Task 2. Add unit tests in `UtilsTest` _(java)_ — tests added in `UtilsTest.java` (`testIsUpperTriangular`, `testIsLowerTriangular`); UtilsTest 25/25 pass, full suite 217/217 pass.
  - [x] Task 2.1. In `src/test/java/com/irurueta/algebra/UtilsTest.java` add `testIsUpperTriangular()` covering: a
    random upper triangular matrix (zeros below the diagonal) -> `true` with default and explicit threshold; a
    diagonal matrix -> `true`; a full matrix -> `false`; a below-diagonal element just inside the threshold
    (e.g. `threshold / 2`) -> `true` and just outside (`threshold * 2`) -> `false`, and exactly equal to the
    threshold -> `true`; a negative below-diagonal value of magnitude above threshold -> `false`; non-square matrices
    (more rows than columns and more columns than rows) -> `false`; `assertThrows(IllegalArgumentException.class,
    ...)` for a negative threshold; a lower triangular matrix with non-zero upper part is not upper triangular.
  - [x] Task 2.2. Add `testIsLowerTriangular()` as the mirror of Task 2.1 (zeros above the diagonal, threshold
    boundary above the diagonal, upper triangular non-diagonal matrix -> `false`).
  - [x] Task 2.3. Also assert `DEFAULT_TRIANGULAR_THRESHOLD` behaviour: an element of `DEFAULT_TRIANGULAR_THRESHOLD / 2`
    is accepted by the no-threshold overloads and one of `DEFAULT_TRIANGULAR_THRESHOLD * 2` is rejected; a 1x1 matrix
    is both upper and lower triangular.
  - [x] Task 2.4. Delegate running the new tests to the `iru-gate-runner` agent
    (`Skill iru-java-test` with selector `UtilsTest`) rather than running them in the main conversation.

### Group 2: documentation and gates (Parallelizable: no — depends on Group 1 being implemented)

- [x] Task 3. Verify gates _(java)_ — full build green (217/217), new members fully covered, no new Checkstyle/PMD/CPD/SpotBugs findings, Javadoc complete, nothing staged.
  - [x] Task 3.1. (BUILD SUCCESS, 217/217 tests; new methods fully line-covered, no partial branches; Checkstyle/PMD/CPD/SpotBugs 0 findings) Run the full `mvn -P '!extras' clean install` (tests, JaCoCo) through `iru-gate-runner` and confirm
    Checkstyle (`mvn checkstyle:checkstyle`), PMD/CPD (`mvn pmd:pmd pmd:cpd`) and SpotBugs (`mvn spotbugs:spotbugs`)
    report no new findings for `Utils.java`/`UtilsTest.java`; the new methods have 100% line/branch coverage.
  - [x] Task 3.2. (Javadoc already complete, no edits; javadoc build OK; nothing staged) Make sure Javadoc is complete for all four methods and the new constant (`iru-java-javadoc`),
    and that no `build-info.properties` change is staged.
- [x] Task 4. Update the documentation — `docs/modules/ROOT/pages/usage.adoc` updated.
  - [x] Task 4.1. (added "Check matrix structure" section to usage.adoc; whats-new.adoc/CHANGELOG.md untouched; site build not locally verified, playbook reads committed HEAD only) Run `/iru-update-docs`: add a short "Check matrix structure" snippet to
    `docs/modules/ROOT/pages/usage.adoc` showing `Utils.isSymmetric(a)`, `Utils.isUpperTriangular(a)`,
    `Utils.isLowerTriangular(a)` (and the threshold overloads, plus `DEFAULT_TRIANGULAR_THRESHOLD`). Do not edit
    `whats-new.adoc` or `CHANGELOG.md`: the `iru-release` flow owns them.
