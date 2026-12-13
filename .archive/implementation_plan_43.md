# Implementation plan: update the `irurueta-statistics` dependency to 1.4.2

## Task summary

Update the only runtime dependency, `com.irurueta:irurueta-statistics`, from `1.4.1` to its latest version, `1.4.2`,
and check that the library still builds and that every unit test passes with it.

Source: GitHub issue #43
Base branch: develop
Evidence: none

Choices made while planning (challenge them in review):
- **Release notes go in `CHANGELOG.md` only**, under `[Unreleased]` → `### Changed`, using the same wording as the
  1.4.1 bump. `docs/modules/ROOT/pages/whats-new.adoc` has no section for unreleased versions; it is written from
  the changelog when a release is cut (`/iru-release`), so it is left alone here.
- **`README.md` and `docs/modules/ROOT/pages/installation.adoc` are not touched**: they name the dependency without
  a version.
- **No source change is expected.** `Matrix` only uses `GaussianRandomizer` and `UniformRandomizer` from the
  dependency, and 1.4.2 is a patch release. If the build or tests fail, the failure is reported and fixed in the
  smallest way, inside this same task.
- **`docs/node_modules` must not show up in the diff** (the 1.4.1 bump commit `ffe819a` accidentally included it).

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Verification method | Covered by tasks | Evidence |
|---|---|---|---|---|
| 1 | "`pom.xml` declares `irurueta-statistics` version `1.4.2`." | `mvn dependency:tree` shows `com.irurueta:irurueta-statistics:jar:1.4.2:compile` | Task 1.1, Task 1.3 | text |
| 2 | "The project builds and all unit tests pass with the new version." | automated-test: full `mvn test` suite through `iru-gate-runner` | Task 1.3 | text |
| 3 | derived: the change is recorded in the changelog | manual: `CHANGELOG.md` `[Unreleased]` → `### Changed` has the new line | Task 1.2 | none |

## Current code state

- [pom.xml](pom.xml) lines 53-58 declare the dependency:
  ```xml
  <dependency>
      <groupId>com.irurueta</groupId>
      <artifactId>irurueta-statistics</artifactId>
      <version>1.4.1</version>
      <scope>compile</scope>
  </dependency>
  ```
  This is a single-module Maven Java 21 library (`java-library`), without a Maven wrapper.
- Users of the dependency:
  - `src/main/java/com/irurueta/algebra/Matrix.java` imports `com.irurueta.statistics.GaussianRandomizer` and
    `UniformRandomizer` (for `createWithUniformRandomValues` and `createWithGaussianRandomValues`).
  - The local `com.irurueta.statistics` package (`MultivariateNormalDist`, `MultivariateGaussianRandomizer`) and the
    tests may also use it.
- `1.4.2` is already in the local Maven repository (`~/.m2/repository/com/irurueta/irurueta-statistics/1.4.2`).
- [CHANGELOG.md](CHANGELOG.md) follows Keep a Changelog. Its `[Unreleased]` section already has a `### Changed` list.
  The 1.4.1 entry reads `- Updated the \`irurueta-statistics\` dependency to 1.4.1.`

## Implementation steps

### Group 1 — Parallelizable: yes

- [x] Task 1. Bump `irurueta-statistics` to 1.4.2 and verify the build _(java)_
  - [x] Task 1.1. In `pom.xml`, change the `irurueta-statistics` `<version>` from `1.4.1` to `1.4.2`. Change nothing
    else in the file.
  - [x] Task 1.2. In `CHANGELOG.md`, add the line `- Updated the \`irurueta-statistics\` dependency to 1.4.2.` at the
    end of the `### Changed` list in `## [Unreleased]`.
  - [x] Task 1.3. Verify:
    - run `mvn -q dependency:tree -Dincludes=com.irurueta:irurueta-statistics` and check that it resolves `1.4.2`;
    - run the full unit test suite by delegating to the `iru-gate-runner` agent
      (`Agent({description: "Run full test suite", subagent_type: "iru-gate-runner", prompt: "Invoke
      Skill({skill: \"iru-java-test\"}) with no selector and report the pass/fail counts"})`); every test must pass;
    - check `git status`: only `pom.xml`, `CHANGELOG.md` and `implementation_plan.md` are changed (the regenerated
      `src/main/resources/com/irurueta/algebra/build-info.properties` is expected noise: restore it with
      `git checkout --` before committing). No `docs/node_modules` files may be staged.
