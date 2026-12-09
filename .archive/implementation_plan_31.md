# Implementation plan: Toeplitz solver (Levinson recursion) and Toeplitz detection

## Task summary

Add a fast solver for linear systems `A * x = y` with a square Toeplitz matrix `A` (`A[i][j] = R[i - j]`), used as an
optimization in Wiener filters: `O(N²)` time and `O(N)` memory instead of the `O(N³)` of `Utils.solve`. In addition,
as requested by the user after the ticket was written, add a method to detect whether a `Matrix` is Toeplitz.

Choices made on the user's behalf (challenge them at review):
- **Solver location**: new stateless final utility class `ToeplitzSolver`, like `InPlaceLU`. There is no reusable
  factorization, so the `Decomposer` contract does not fit.
- **Detection location**: `Utils.isToeplitz`, next to `isSymmetric`/`isUpperTriangular`, with the same pair of overloads
  (explicit threshold, and a default one of `1e-12`).
- **Rectangular matrices**: `isToeplitz` accepts them, because the Toeplitz definition does not require a square matrix.
  This differs from the sibling checks, which return `false` for non-square matrices, and is documented as such. Callers
  that intend to use `ToeplitzSolver` need a square matrix.
- **Threshold meaning**: each element is compared with the first element of its diagonal (not with its neighbour), so a
  slow drift along a diagonal is detected.
- **`Utils.solve` is unchanged**: it does not call `isToeplitz`. Automatic dispatch remains out of scope, as in the ticket.
- **No LU fallback** when a leading principal minor is zero: throw `SingularMatrixException`.
- Write the algorithm from the equations of the book, not by porting its licensed listing.

Source: GitHub issue #31
Base branch: develop

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Covered by tasks |
|---|---|---|
| 1 | "General and symmetric Toeplitz systems are solved in `O(N²)` time and `O(N)` additional memory." | Task 1.2, Task 1.3 |
| 2 | "Results agree with `Utils.solve` for well-conditioned systems within `1e-6`." | Task 1.5 |
| 3 | "Invalid sizes and zero leading principal minors are reported with the exceptions described above." | Task 1.1, Task 1.2, Task 1.3, Task 1.6 |
| 4 | "Tests above pass, coverage of the new class is at least 80 %, and no new Checkstyle, PMD or SpotBugs issues appear." | Task 1.4, Task 1.5, Task 1.6, Task 4 |
| 5 | "Javadoc and documentation are updated." | Task 1.1, Task 2.1, Task 3 |
| 6 | derived (user request): `Utils` reports whether a matrix is Toeplitz, within a threshold. | Task 2 |

## Current code state

- Java 21, Maven, single module, version `1.6.0-SNAPSHOT`; JUnit 5. No code exploits Toeplitz structure.
- `src/main/java/com/irurueta/algebra/InPlaceLU.java`, `GaussJordanElimination.java`: precedents for stateless utility
  classes (private constructor, static methods).
- `src/main/java/com/irurueta/algebra/Utils.java`: thresholds at lines 31-53 (`DEFAULT_SYMMETRIC_THRESHOLD`,
  `DEFAULT_TRIANGULAR_THRESHOLD`, `MIN_THRESHOLD`); `isSymmetric` at 1143 and `isLowerTriangular` at 1284. Negative
  thresholds throw `IllegalArgumentException`.
- `src/test/java/com/irurueta/algebra/UtilsTest.java`: `testIsSymmetric` (707), `testIsUpperTriangular` (790),
  `testIsLowerTriangular` (898).
- `WrongSizeException` and `SingularMatrixException` are checked and have message constructors.
- `Matrix` is column-major. `checkstyle.xml`: 120 columns, Javadoc on everything, `MagicNumber`, `HiddenField`,
  `MultipleStringLiterals`; parameters are `final`.
- Docs: Antora in `docs/modules/ROOT`; `gauss-jordan-elimination.adoc` is the template for an algorithm page.
- Precedents: `.archive/implementation_plan_32.md` and `.archive/implementation_plan_33.md`.

## Implementation steps

### Group 1 — Code and unit tests (Parallelizable: yes)

- [x] Task 1. Create `ToeplitzSolver` and its tests _(java)_ — `ToeplitzSolver.java`; tests in
  `ToeplitzSolverTest.java` (124 pass; 100 % line and branch coverage), no new Checkstyle/PMD/SpotBugs issues.
  - [x] Task 1.1. Create `src/main/java/com/irurueta/algebra/ToeplitzSolver.java`: license header, `public final class`,
    private constructor and private size checks (`N = y.length >= 1`, exact lengths of `r` and `x`; otherwise
    `WrongSizeException` before writing to `x`). Javadoc covers storage order of `r`, cost, aliasing (`x` may be `y`, not
    `r`), the leading principal minor limitation, numerical stability, and that `NaN`/infinite values propagate.
    ```java
    // r.length == 2 * N - 1, r[N - 1 + i - j] = A[i][j]
    public static void solve(final double[] r, final double[] y, final double[] x)
            throws WrongSizeException, SingularMatrixException
    public static double[] solve(final double[] r, final double[] y) throws WrongSizeException, SingularMatrixException

    // r.length == N, r[|i - j|] = A[i][j]
    public static void solveSymmetric(final double[] r, final double[] y, final double[] x)
            throws WrongSizeException, SingularMatrixException
    public static double[] solveSymmetric(final double[] r, final double[] y)
            throws WrongSizeException, SingularMatrixException
    ```
  - [x] Task 1.2. Implement `solve` with the recursion below (`c = N - 1`), allocating only `g` and `h`. Throw
    `SingularMatrixException` if `r[c]` or `d` is exactly `0.0`, with a message (a constant) saying that a leading
    principal minor is zero and the matrix is not necessarily singular.
    ```text
    x[0] = y[0] / r[c];  if N == 1: done
    g[0] = r[c-1] / r[c];  h[0] = r[c+1] / r[c]
    for s = 1 .. N-1:
        d    = sum(j < s) r[c+s-j] * g[s-1-j]  -  r[c]              (if d == 0: singular)
        x[s] = (sum(j < s) r[c+s-j] * x[j]  -  y[s]) / d             (read y[s] before writing x[s])
        x[j] = x[j] - x[s] * g[s-1-j]              for j < s
        if s == N-1: done
        gs   = (sum(j < s) r[c+j-s] * g[j]  -  r[c-s-1]) / d
        hs   = (sum(j < s) r[c+s-j] * h[j]  -  r[c+s+1]) / d
        for pairs j <= k = s-1-j, using old values:
            g[j] -= gs * h[k];  g[k] -= gs * h[j];  h[j] -= hs * g[k];  h[k] -= hs * g[j]
        g[s] = gs;  h[s] = hs
    ```
    For the middle element (`j == k`) assign from saved old values, so that it is updated only once.
  - [x] Task 1.3. Implement `solveSymmetric` with the same recursion and a single vector `g` (`h` equals `g`), indexing
    `r` by `|i - j|`.
  - [x] Task 1.4. Create `src/test/java/com/irurueta/algebra/ToeplitzSolverTest.java` (package-private, JUnit 5), with a
    private helper expanding `r` into a `Matrix`. Known values: `r = {3, 2, 4, 1, 2}`, `y = {17, 15, 16}` and, for
    the symmetric case, `r = {4, 2, 1}`, `y = {11, 16, 17}`; both give `x = {1, 2, 3}`. Also `N = 1` for both variants.
  - [x] Task 1.5. Random tests with `N` from 1 to 50, tolerance `1e-6`: diagonally dominant general systems against
    `Utils.solve`; symmetric systems from the biased autocorrelation of a random signal against `Utils.solve` and against
    `solve` on the expanded `r`. `x == y` gives the same result as separate arrays; otherwise inputs are unmodified.
  - [x] Task 1.6. Error tests. `SingularMatrixException`: zero `R[0]` (`{1, 0, 1}`, symmetric `{0, 1}`); singular matrix
    (`{1, 1, 1}`, symmetric `{1, 1}`); non-singular with a zero leading minor (`{2, 1, 1, 1, 3}`, `y = {1, 2, 3}`, for
    which `Utils.solve` gives `{0.5, 2.5, -1}`). `WrongSizeException`: empty `y`, wrong lengths of `r` and `x`, both
    variants. Run `ToeplitzSolverTest` through the `iru-gate-runner` agent with the `iru-java-test` skill.

- [x] Task 2. Add `Utils.isToeplitz` and its tests _(java)_ — tests in `UtilsTest.java` (26 pass; `isToeplitz`
  100 % line and branch coverage, `Utils` 83.4 % line), no new Checkstyle/PMD/SpotBugs issues.
  - [x] Task 2.1. In `src/main/java/com/irurueta/algebra/Utils.java` add, with Javadoc, the constant
    `DEFAULT_TOEPLITZ_THRESHOLD = 1e-12` (after `DEFAULT_TRIANGULAR_THRESHOLD`) and, after `isLowerTriangular`:
    ```java
    public static boolean isToeplitz(final Matrix m, final double threshold) // IllegalArgumentException if negative
    public static boolean isToeplitz(final Matrix m)                         // uses DEFAULT_TOEPLITZ_THRESHOLD
    ```
    For every `i >= 1`, `j >= 1`, with `k = min(i, j)`, return `false` if `|m[i][j] - m[i-k][j-k]| > threshold`. Any
    single-row or single-column matrix is Toeplitz.
  - [x] Task 2.2. In `src/test/java/com/irurueta/algebra/UtilsTest.java` add `testIsToeplitz`: square symmetric and
    non-symmetric, rectangular wide and tall, `1x1`, single row and single column give `true`; perturbing an element
    (including a corner of the main diagonal) gives `false`; differences below and above the threshold, with default
    and explicit thresholds; a drift along a diagonal with neighbour differences below the threshold but a total above
    it gives `false`; negative threshold throws `IllegalArgumentException`. Run `UtilsTest` as in Task 1.6.

### Group 2 — Documentation (Parallelizable: yes)

- [x] Task 3. Update the documentation
  - [x] Task 3.1. Create `docs/modules/ROOT/pages/toeplitz-systems.adoc` following `gauss-jordan-elimination.adoc`:
    algorithm, usage with a Wiener filter example, detection with `Utils.isToeplitz`, limitations and error handling,
    related classes, reference. Add it to `docs/modules/ROOT/nav.adoc` after Gauss-Jordan elimination.
  - [x] Task 3.2. In `docs/modules/ROOT/pages`: `index.adoc` (core components, `Utils` list, page link); `usage.adoc`
    (pointer in "Solve a linear system of equations"; `isToeplitz` in "Check matrix structure", correcting its claim that
    all checks return `false` for non-square matrices); `reference.adoc` (section 2.8, pp. 96-99); `whats-new.adoc`
    (1.6.0).
  - [x] Task 3.3. `CHANGELOG.md` (`Unreleased` / `Added`), `README.md` (features, class diagram, "Supported algorithms"
    table) and `CLAUDE.md` (architecture section), mentioning `ToeplitzSolver` and `Utils.isToeplitz`.
  - [x] Task 3.4. Build the documentation site with `/iru-build-docs` and check that it has no broken references.

### Group 3 — Final validation (Parallelizable: yes)

- [x] Task 4. Run the quality gates _(java)_
  - [x] Task 4.1. Run the whole test suite through the `iru-gate-runner` agent (`iru-java-test`).
  - [x] Task 4.2. Check at least 80 % coverage of `ToeplitzSolver` and full coverage of `Utils.isToeplitz`
    (`iru-java-coverage`).
  - [x] Task 4.3. Check that there are no new Checkstyle, PMD or SpotBugs issues (`iru-java-code-quality`), and check
    Javadoc (`iru-java-javadoc`) and license headers (`iru-check-license`).
  - [x] Task 4.4. Restore `src/main/resources/com/irurueta/algebra/build-info.properties` if Maven regenerated it.
