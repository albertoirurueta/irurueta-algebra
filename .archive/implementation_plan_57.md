# Implementation plan: update the `irurueta-statistics` dependency to 1.5.0-SNAPSHOT

## Task summary

Update the only runtime dependency, `com.irurueta:irurueta-statistics`, from `1.4.2` to `1.5.0-SNAPSHOT`, and check
that the library still builds and that every unit test passes with it.

Source: GitHub issue #57
Base branch: develop
Evidence: none

Choices made while planning (challenge them in review):
- **A snapshot repository is added to `pom.xml`.** `1.5.0-SNAPSHOT` is not on Maven Central, only on the Central Portal
  snapshots repository, and `pom.xml` declares no `<repositories>`. Without it the build works only on machines that
  have the snapshot installed in `~/.m2`, and CI fails. The block is the one `irurueta-geometry` already uses.
- **Release notes go in `CHANGELOG.md` only**, under `[Unreleased]`. `docs/modules/ROOT/pages/whats-new.adoc` has no
  section for unreleased versions; it is written when a release is cut (`/iru-release`).
- **`README.md` and `docs/modules/ROOT/pages/installation.adoc` are not touched**: they name the dependency without a
  version.
- **No source change is expected**: only `Gamma.java` changed in the new version, and nothing here uses it.
- **Before releasing `irurueta-algebra` 1.8.0**, the dependency must move to the final `irurueta-statistics` 1.5.0. This
  is outside this ticket.

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Verification method | Covered by tasks | Evidence |
|---|---|---|---|---|
| 1 | "Update to version 1.5.0-SNAPSHOT" | `mvn dependency:tree` shows `com.irurueta:irurueta-statistics:jar:1.5.0-SNAPSHOT:compile` | Task 1.1, Task 1.5 | text |
| 2 | derived: the snapshot resolves on a machine that does not have it installed locally (as in CI) | `mvn dependency:resolve` with an empty temporary local repository | Task 1.2, Task 1.5 | text |
| 3 | derived: the project builds and all unit tests pass with the new version | automated-test: full unit test suite | Task 1.5 | text |
| 4 | derived: the change is recorded in the changelog and in the dependency table of `CLAUDE.md` | manual: both files name 1.5.0-SNAPSHOT | Task 1.3, Task 1.4 | none |

## Current code state

- Single-module Maven Java 21 library (`java-library`), without a Maven wrapper.
- `pom.xml` lines 53-58 declare `irurueta-statistics` `1.4.2` with `compile` scope. `</dependencies>` is followed
  directly by `<properties>`; there is no `<repositories>` element.
- `.github/workflows/develop.yml` builds with plain `mvn`, so it only sees the repositories declared in `pom.xml`.
- Users of the dependency: `Matrix.java` (`GaussianRandomizer`, `UniformRandomizer`), the local
  `com.irurueta.statistics` package (`NormalDist`, `GaussianRandomizer`) and the tests. None uses `Gamma` or `ChiSqDist`.
- Differences between the 1.4.2 and 1.5.0-SNAPSHOT sources: only `Gamma.java` (the iteration limit of the series, and
  the choice of tail when the quadrature underflows). No API change and no new class, so there is no clash with the
  local `com.irurueta.statistics` package.
- `CHANGELOG.md` `[Unreleased]` has `### Removed` and `### Fixed`, but no `### Changed`.
- `CLAUDE.md` line 68 lists the dependency with version `1.4.2`.

## Implementation steps

### Group 1 — Parallelizable: yes

- [x] Task 1. Bump `irurueta-statistics` to 1.5.0-SNAPSHOT and verify the build _(java)_ — implemented in `pom.xml`, `CHANGELOG.md`, `CLAUDE.md`; no tests needed; group validated: dependency resolves to 1.5.0-SNAPSHOT (also from an empty local repository), full suite 991 run, 0 failures, 0 errors, 0 skipped; no Java source changed, so license headers, Javadoc, coverage and code-quality gates did not apply.
  - [x] Task 1.1. In `pom.xml`, change the `irurueta-statistics` `<version>` from `1.4.2` to `1.5.0-SNAPSHOT`.
  - [x] Task 1.2. In `pom.xml`, add this block between `</dependencies>` and `<properties>`:
    ```xml
    <repositories>
        <!-- Maven Central snapshots, needed while irurueta-statistics is consumed as a SNAPSHOT (#57) -->
        <repository>
            <id>central-portal-snapshots</id>
            <name>Central Portal Snapshots</name>
            <url>https://central.sonatype.com/repository/maven-snapshots/</url>
            <releases>
                <enabled>false</enabled>
            </releases>
            <snapshots>
                <enabled>true</enabled>
            </snapshots>
        </repository>
    </repositories>
    ```
  - [x] Task 1.3. In `CHANGELOG.md`, add a `### Changed` section at the top of `## [Unreleased]` (before `### Removed`)
    with the line `- Updated the \`irurueta-statistics\` dependency to 1.5.0-SNAPSHOT.`
  - [x] Task 1.4. In the dependency table of `CLAUDE.md`, change the `irurueta-statistics` version from `1.4.2` to
    `1.5.0-SNAPSHOT`.
  - [x] Task 1.5. Verify:
    - `mvn -q dependency:tree -Dincludes=com.irurueta:irurueta-statistics -DoutputFile=<temp file>` resolves
      `1.5.0-SNAPSHOT`;
    - `mvn dependency:resolve -Dmaven.repo.local=<empty temp folder outside the repository>` succeeds and downloads the
      snapshot from `central-portal-snapshots`;
    - the full unit test suite passes, run through the `iru-gate-runner` agent
      (`Agent({description: "Run full test suite", subagent_type: "iru-gate-runner", prompt: "Invoke
      Skill({skill: \"iru-java-test\"}) with no selector and report the pass/fail counts"})`);
    - `git status` shows only `pom.xml`, `CHANGELOG.md`, `CLAUDE.md` and `implementation_plan.md`. If
      `src/main/resources/com/irurueta/algebra/build-info.properties` was regenerated, restore it with
      `git checkout --`.
