# Implementation plan: serializable and copyable `MultivariateNormalDist`, with a joint c.d.f. estimate

## Task summary

Bring `com.irurueta.statistics.MultivariateNormalDist` in line with the distributions of `irurueta-statistics` 1.5.0:
make it `Serializable` and `Copyable` (deep copies), and add `jointCdf`, a Monte Carlo estimate of
`P(X1 <= x1, ..., Xd <= xd)` using Genz's separation of variables. The existing `cdf` (a product of one-dimensional
probabilities along a basis) must keep returning the same results.

Source: GitHub issue #56
Base branch: develop
Evidence: none

Choices made while planning (challenge them in review):
- **The dependency stays at `1.5.0-SNAPSHOT`.** `Copyable` is already in both the locally installed and the published
  snapshot, but the final 1.5.0 release does not exist yet. `pom.xml` is not changed here; moving to the final version
  must happen before `irurueta-algebra` 1.8.0 is released, so the first checkbox of the issue is only partly met.
- **`jointCdf` has three overloads**: `(x)`, `(x, samples)` and `(x, samples, randomizer)`. The default is 100,000
  samples (a prototype gave an RMS error of about 2e-4 on the reference cases, in about 40 ms for 3 dimensions).
- **The randomizer parameter is a `UniformRandomizer`**, not the abstract `Randomizer`: the method needs uniform values
  in [0, 1), and a `GaussianRandomizer` would silently give wrong results.
- **The Cholesky factor is not cached.** It is computed on each call, so `jointCdf` does not change the state of the
  instance and there is no extra field to copy, serialize or invalidate.
- **Plain Monte Carlo**, as the issue asks: no quasi-random points, no variable reordering, no error estimate returned.
- **`Matrix` is not touched.** It has no explicit `serialVersionUID`, so streams holding a distribution still depend on
  the implicit one of `Matrix`. Adding one is a separate compatibility decision, outside this issue.
- **Release notes go in `CHANGELOG.md` only**, under `[Unreleased]`; `whats-new.adoc` is written by `/iru-release`
  (same decision as in `.archive/implementation_plan_57.md`).

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Verification method | Covered by tasks | Evidence |
|---|---|---|---|---|
| 1 | "Upgrade the irurueta-statistics dependency to the release that contains `com.irurueta.statistics.Copyable` (1.5.0)." | `mvn dependency:tree` shows 1.5.0-SNAPSHOT and the code compiles against `Copyable`; final 1.5.0 is pending upstream | Task 1.1 | text |
| 2 | "Make `MultivariateNormalDist` implement `java.io.Serializable` with an explicit `serialVersionUID`." | unit test `MultivariateNormalDistTest` (serialization round trip) | Task 1.2, Task 1.5 | text |
| 3 | "Make `MultivariateNormalDist` implement `Copyable<MultivariateNormalDist>` (`copy()`, `copyFrom`, `copyTo`) and add a public copy constructor. Copies are deep: mean, covariance, covariance basis and variances are not shared." | unit test `MultivariateNormalDistTest` | Task 1.3, Task 1.4, Task 1.6 | text |
| 4 | "Add an estimate of the joint cumulative probability [...] with a configurable number of samples and an optional seeded randomizer for reproducible results. Give it a new method name (e.g. `jointCdf`)" | unit test `MultivariateNormalDistTest` | Task 2.1, Task 2.2, Task 2.3 | text |
| 5 | "the existing `cdf` is a product of one-dimensional probabilities along a basis, and its results must not change" | existing `cdf_*` tests pass unmodified; the diff does not touch `cdf` | Task 2.4 | text |
| 6 | "Tests: serialization round trip, `Copyable` contract (equal state, independent instances, `null`, self copy, different concrete class), and the new estimate against known values." | unit test `MultivariateNormalDistTest` | Task 1.5, Task 1.6, Task 2.3 | text |
| 7 | "Update the documentation and changelog." | Antora build succeeds; manual: the new page and the changelog entries describe the change | Task 3 | none |

## Current code state

- Single-module Maven Java 21 library (`java-library`, no wrapper). JUnit 5 and Mockito for tests.
- `src/main/java/com/irurueta/statistics/MultivariateNormalDist.java` (1017 lines) has four mutable fields and
  implements no interface:
  - `double[] mu` — `setMean` stores the given array and `getMean` returns it, without copying. Keep that behaviour.
  - `Matrix cov` — copied by `setCovariance`.
  - `Matrix covBasis`, `double[] variances` — caches filled by `processCovariance()`, `null` until then.
- `Matrix` is already `Serializable` and has a copy constructor `Matrix(Matrix)`.
- `Copyable` (in `irurueta-statistics`) documents the contract, rules R1-R8. `NormalDist` in the same library is the
  pattern to mirror: copy constructor, `copyFrom` checking `getClass() != other.getClass()` first, and `copyTo`
  delegating to `result.copyFrom(this)`.
- `CholeskyDecomposer.decompose()` does **not** throw when the matrix is not symmetric positive definite; `isSPD()` must
  be checked. A distribution can hold such a covariance: `setCovariance(cov, false)` and `propagate` skip validation.
- `NormalDist.invcdf(p, mu, sig)` throws `IllegalArgumentException` for `p <= 0` or `p >= 1`;
  `UniformRandomizer.nextDouble()` returns values in [0, 1), 0 included. `NormalDist.cdf` returns exactly 0 and 1 at
  minus and plus infinity.
- `src/test/java/com/irurueta/SerializationHelper.java` provides `serialize`/`deserialize`.
- `src/test/java/com/irurueta/statistics/MultivariateNormalDistTest.java` holds all tests of the class.
- The Antora docs (`docs/modules/ROOT`) do not mention the distribution at all. `reference.adoc` has a bibliography table
  (class, reference, pages) and a "Cited references" list.
- Precedent: `.archive/implementation_plan_40.md` (code conventions), `.archive/implementation_plan_57.md` (snapshot).

## Implementation steps

### Group 1 — Parallelizable: no — Task 2 edits the same production and test files as Task 1

- [x] Task 1. Make `MultivariateNormalDist` serializable and copyable _(java)_ — MultivariateNormalDist.java; tests in MultivariateNormalDistTest (serialization and Copyable; 89.9% line / 90.6% branch class coverage), no new Checkstyle/PMD/SpotBugs issues.
  - [x] Task 1.1. Confirm that `mvn -q dependency:tree -Dincludes=com.irurueta:irurueta-statistics` resolves
    1.5.0-SNAPSHOT and that `com.irurueta.statistics.Copyable` is on the compile classpath. Do not edit `pom.xml`.
  - [x] Task 1.2. In `MultivariateNormalDist.java`, declare
    `implements Serializable, Copyable<MultivariateNormalDist>` and add, as the first constant,
    `private static final long serialVersionUID = 1L;` (annotate it with `@Serial` only if the project already does so
    elsewhere). No field is `transient`: the caches are part of the state (rule R5). State in the class Javadoc that
    instances are serializable and can be deep copied following the contract of `Copyable`.
  - [x] Task 1.3. Add the public copy constructor after the existing constructors. It copies fields directly, without
    validating or recomputing, and keeps `null` caches as `null`:
    ```java
    public MultivariateNormalDist(final MultivariateNormalDist other) {
        copyState(other);
    }
    ```
    `copyState` is a private helper at the bottom of the class: `mu` and `variances` are cloned when not `null`, `cov`
    and `covBasis` are copied with `new Matrix(..)` when not `null`. A `null` argument throws `NullPointerException`.
    Do not call the overridable `copyFrom` from the constructor.
  - [x] Task 1.4. Add `copy()` (returns `new MultivariateNormalDist(this)`), `copyFrom(other)` and `copyTo(result)`
    after the other public instance methods, before the nested interface:
    ```java
    @Override
    public void copyFrom(final MultivariateNormalDist other) {
        if (getClass() != other.getClass()) {
            throw new IllegalArgumentException(DIFFERENT_CLASS);
        }
        if (this != other) {
            copyState(other);
        }
    }
    ```
    The self-copy check keeps the array returned by `getMean()` attached to the instance, so that copying an instance
    into itself has no effect at all (R8). Write Javadoc like `NormalDist`'s, including the rule for subclasses.
  - [x] Task 1.5. Serialization tests in `MultivariateNormalDistTest`, using `SerializationHelper`: round trip before
    `processCovariance()` (caches stay `null`) and after it (basis and variances are equal), and `serialVersionUID` is
    `1L` (`ObjectStreamClass.lookup(MultivariateNormalDist.class).getSerialVersionUID()`).
  - [x] Task 1.6. `Copyable` tests in `MultivariateNormalDistTest`, one behaviour per test:
    - copy constructor, `copy`, `copyFrom` and `copyTo` give equal mean, covariance, basis and variances, both with the
      caches computed and with them `null`;
    - `copyFrom` replaces the state of a destination with other dimensions and already computed caches, including
      resetting its caches to `null` when those of the source are `null`;
    - independence in both directions: changing the array from `getMean()`, the matrix from `getCovarianceBasis()` or
      the array from `getVariances()` in one instance does not change the other. `getCovariance()` returns a copy, so
      check the covariance through `setCovariance` on one instance;
    - `copyFrom` does not write into the mean array the destination held before (R6);
    - `null` in the copy constructor, `copyFrom` and `copyTo` throws `NullPointerException`;
    - self copy keeps the state, and `getMean()` still returns the same array;
    - a different concrete class (a private static nested subclass or anonymous subclass in the test) throws
      `IllegalArgumentException` in `copyFrom` and `copyTo` and leaves the destination unmodified.

- [x] Task 2. Add the `jointCdf` estimate _(java)_ — MultivariateNormalDist.java; tests in MultivariateNormalDistTest (jointCdf; 109 class tests and 1043 suite tests pass, 89.9% line / 90.6% branch class coverage), no new Checkstyle/PMD/SpotBugs issues.
  - [x] Task 2.1. In `MultivariateNormalDist.java`, add the public constant `DEFAULT_JOINT_CDF_SAMPLES = 100_000` and
    three contiguous overloads right after the `cdf` overloads:
    ```java
    public double jointCdf(final double[] x) throws NotReadyException, DecomposerException
    public double jointCdf(final double[] x, final int samples) throws NotReadyException, DecomposerException
    public double jointCdf(final double[] x, final int samples, final UniformRandomizer randomizer)
            throws NotReadyException, DecomposerException
    ```
    The first two delegate to the third with the default number of samples and a `new UniformRandomizer()`. Checks, in
    this order: `NotReadyException` when `!isReady()`; `IllegalArgumentException` when `x.length != mu.length` or
    `samples <= 0`; `NullPointerException` for a `null` randomizer (`Objects.requireNonNull`);
    `DecomposerException` with a clear message when `isSPD()` is false. Do not use
    `NonSymmetricPositiveDefiniteMatrixException`: it extends `AlgebraException`, not `DecomposerException`, so it would
    need a third exception in the `throws` clause (Checkstyle allows two). Other `AlgebraException`s that cannot happen are wrapped in `IllegalStateException`, as in `cdf`.
  - [x] Task 2.2. Implement Genz's separation of variables on `L`, from `CholeskyDecomposer.getL()`, in private helpers at
    the bottom of the class. With `b_i = x_i - mu_i` and `Phi` the standard normal c.d.f.:
    ```
    e_1 = Phi(b_1 / l_11)                        // the same for every sample: compute it once, outside the loop
    for each sample:  f = 1, e = e_1
      for i = 2..d:   y_{i-1} = PhiInv(max(w * e, Double.MIN_NORMAL)),  w uniform in [0, 1)
                      e = Phi((b_i - sum_{j<i} l_ij * y_j) / l_ii);  f *= e
    result = e_1 * mean(f)
    ```
    - Return `e_1` directly, without drawing random values, when `d == 1` (exact result) or `e_1 == 0`; stop a sample as
      soon as `f == 0`.
    - `Math.max(.., Double.MIN_NORMAL)` is needed because `w` can be 0 and `NormalDist.invcdf` rejects 0. The upper end
      needs no guard, since `w < 1` and `e <= 1`.
    - Use `NormalDist.cdf`/`invcdf(.., 0.0, 1.0)`; do not reimplement them. Allocate `y` once, not once per sample.
    - Infinite coordinates must work: plus infinity marginalizes that variable, minus infinity gives 0. `NaN` in `x`
      gives `NaN`.
    - Javadoc: what is estimated and how it differs from `cdf`, that the error decreases as `1 / sqrt(samples)`, how to
      get reproducible results (a `UniformRandomizer` built with a seeded `Random`), that the state is not modified, and
      the reference to Genz (1992), "Numerical Computation of Multivariate Normal Probabilities", Journal of
      Computational and Graphical Statistics 1(2), pp. 141-149. Add a sentence to the `cdf` Javadoc pointing to
      `jointCdf`; do not change the `cdf` code.
  - [x] Task 2.3. Tests in `MultivariateNormalDistTest`, always with seeded randomizers so that they are not flaky
    (except the delegation checks, which use a tolerance of at least 5e-3):
    - the three reference values of the issue at the origin with zero mean and unit variances, 1,000,000 samples and
      tolerance 1e-3: 2D rho 0.5 → 1/3; 2D rho -0.8 → 0.102416382349566726; 3D (0.5, 0.3, 0.2) →
      0.206936891884079972;
    - non-zero mean and non-unit variances: evaluating at the mean with a scaled covariance of the same correlations
      gives the same reference value;
    - diagonal covariance: equals the product of `NormalDist.cdf` values (exact up to 1e-12, since every sample gives the
      same product);
    - one dimension equals `NormalDist.cdf`;
    - plus infinity in one coordinate gives the marginal probability; minus infinity gives 0; plus infinity in all
      gives 1;
    - same seed → identical result; the instance state (including `null` caches) is unchanged after the call;
    - a randomizer that always returns 0 (Mockito mock of `UniformRandomizer`) does not throw and gives a value in
      [0, 1];
    - the overloads without a randomizer or number of samples are close to the reference value;
    - errors: wrong length, `samples` 0 and negative, `null` randomizer, not ready, and singular covariance set with
      validation disabled (`DecomposerException`).
  - [x] Task 2.4. Check that the existing `cdf_*` tests pass without being modified and that the diff has no code change
    in the `cdf` methods. Run the tests of the class through `iru-gate-runner` with `iru-java-test` and selector
    `MultivariateNormalDistTest`.

### Group 2 — Parallelizable: yes

- [x] Task 3. Update the changelog and the documentation — CHANGELOG.md, CLAUDE.md, nav.adoc, reference.adoc and the new
  multivariate-normal-distribution.adoc; Antora build succeeds with no broken references (documentation only, no tests).
  - [x] Task 3.1. In `CHANGELOG.md`, add `### Added` at the top of `## [Unreleased]` with: `MultivariateNormalDist` is
    now `Serializable` and `Copyable` (`copy`, `copyFrom`, `copyTo` and a copy constructor); and
    `MultivariateNormalDist.jointCdf`, a Monte Carlo estimate of the joint cumulative probability, with a configurable
    number of samples and randomizer.
  - [x] Task 3.2. Run `/iru-update-docs` to add the page
    `docs/modules/ROOT/pages/multivariate-normal-distribution.adoc`, linked from `nav.adoc` before "Robust predicates":
    creating a distribution, `p`, the difference between `cdf` (along the basis of the covariance) and `jointCdf` (along
    the original axes), Genz's method with its equations (MathJax), accuracy against number of samples, reproducible
    results with a seed, copying and serializing. Keep the AI-generated note the other pages have.
  - [x] Task 3.3. In `docs/modules/ROOT/pages/reference.adoc`, add a `MultivariateNormalDist` row to the bibliography
    table and the Genz (1992) entry to "Cited references".
  - [x] Task 3.4. In `CLAUDE.md`, extend the `com.irurueta.statistics` paragraph: `MultivariateNormalDist` is
    `Serializable` and `Copyable`, and `jointCdf` is the Monte Carlo joint probability while `cdf` works along the
    covariance basis. Add `Copyable`, `NormalDist` and `UniformRandomizer` to the "Used for" column of the dependency
    table.
  - [x] Task 3.5. Build the Antora site (`/iru-build-docs`) and check that there are no broken references. Restore
    `src/main/resources/com/irurueta/algebra/build-info.properties` if a Maven run regenerated it.
