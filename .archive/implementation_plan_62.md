# Implementation plan: fail release builds that depend on SNAPSHOT versions

## Task summary

Make the Maven build fail when the project version is a release and any dependency is a SNAPSHOT, so that a published
version never depends on artifacts that can change or disappear. Development (`-SNAPSHOT`) builds keep working with
SNAPSHOT dependencies.

Source: GitHub issue #62
Base branch: develop
Evidence: cli,text; target: pr

Choices made while planning (challenge them in review):
- **The configuration is the one proposed in the ticket** (`maven-enforcer-plugin` 3.7.0, `requireReleaseDeps` with
  `onlyWhenRelease`), identical to the one in `irurueta-numerical`.
- **The plugin goes first in `<build><plugins>`**, as in `irurueta-numerical`. Its `enforce` goal binds by default to
  `validate`, the same phase as `groovy-maven-plugin`; going first makes a rejected build stop before
  `build-info.properties` is regenerated.
- **No workflow changes**: `master.yml` starts with `mvn clean ... install`, which runs `validate`, so a release with a
  SNAPSHOT dependency stops before anything is deployed.
- **No Java test is added**: this is build configuration. It is verified by running Maven on temporary copies of the
  project outside the repository.
- **Criterion 3 is verified up to the `validate` phase.** The only final `irurueta-statistics` available is 1.4.2, and
  the current code needs 1.5.0 (`Copyable`), so a full compilation is not possible until 1.5.0 is released.

Open clarifications: none

## Acceptance criteria coverage

| # | Criterion | Verification method | Covered by tasks | Evidence |
|---|---|---|---|---|
| 1 | "With the current `-SNAPSHOT` project version, the build passes, even with a SNAPSHOT dependency." | full unit test suite, with the enforcer rule reported as passed | Task 1.1, Task 1.4 | text |
| 2 | "With the project version set to `1.8.0` and a SNAPSHOT dependency, the build fails and names that dependency." | `mvn validate` on a temporary copy | Task 1.1, Task 1.4 | cli |
| 3 | "With the project version set to `1.8.0` and only released dependencies, the build passes." | `mvn validate` on a temporary copy with `irurueta-statistics` 1.4.2 | Task 1.1, Task 1.4 | cli |
| 4 | "`CHANGELOG.md` and `CLAUDE.md` mention the rule." | manual: both files mention `maven-enforcer-plugin` | Task 1.2, Task 1.3 | none |

## Current code state

- Single-module Maven Java 21 library (`java-library`), without a Maven wrapper; project version `1.8.0-SNAPSHOT`.
- `pom.xml` does not configure `maven-enforcer-plugin`. `<build><plugins>` (under `<!-- default profile -->`) starts with
  `<!-- unit tests plugins -->` and `maven-surefire-plugin`.
- The only SNAPSHOT dependency is `com.irurueta:irurueta-statistics` 1.5.0-SNAPSHOT.
- `CHANGELOG.md` already has `### Changed` under `## [Unreleased]`, ending with the `irurueta-statistics` update.
- `CLAUDE.md` lists build facts as bullets under "Commands" > "Notes:", ending with the `validate`-phase
  `groovy-maven-plugin` step.
- The proposed configuration was tried on a scratch copy during exploration, and gave the expected result in the three
  cases of criteria 1 to 3 (`mvn validate`).

## Implementation steps

### Group 1 — Parallelizable: yes

- [x] Task 1. Reject SNAPSHOT dependencies in release builds
  - Validation: pom.xml, CHANGELOG.md, CLAUDE.md. 1085 tests passed (0 failures, errors or skipped), enforcer rule passed;
    1.8.0 with statistics 1.5.0-SNAPSHOT fails naming it; 1.8.0 with 1.4.2 passes `mvn validate`. No Java test added,
    coverage and Checkstyle/PMD/SpotBugs not applicable (no Java code changed).
  - [x] Task 1.1. In `pom.xml`, add this as the first plugin of `<build><plugins>` (the one under
    `<!-- default profile -->`), before `<!-- unit tests plugins -->`:
    ```xml
            <!-- fails the build of a release version that depends on SNAPSHOT versions -->
            <plugin>
                <groupId>org.apache.maven.plugins</groupId>
                <artifactId>maven-enforcer-plugin</artifactId>
                <version>3.7.0</version>
                <executions>
                    <execution>
                        <id>enforce-release-dependencies</id>
                        <goals>
                            <goal>enforce</goal>
                        </goals>
                        <configuration>
                            <rules>
                                <requireReleaseDeps>
                                    <onlyWhenRelease>true</onlyWhenRelease>
                                    <message>A release version must not depend on SNAPSHOT versions.</message>
                                </requireReleaseDeps>
                            </rules>
                        </configuration>
                    </execution>
                </executions>
            </plugin>
    ```
  - [x] Task 1.2. In `CHANGELOG.md`, add at the end of `## [Unreleased]` > `### Changed`:
    `- The build of a release version now fails if it depends on SNAPSHOT versions (`maven-enforcer-plugin`).`
  - [x] Task 1.3. In `CLAUDE.md`, add at the end of the "Notes:" bullets of "Commands":
    `- `maven-enforcer-plugin` (`requireReleaseDeps`, `onlyWhenRelease`) fails the build when the project version is a
    release and any dependency is a SNAPSHOT; development (`-SNAPSHOT`) builds are not affected.`
  - [x] Task 1.4. Verify:
    - the full unit test suite passes with the current version, run through the `iru-gate-runner` agent
      (`Agent({description: "Run full test suite", subagent_type: "iru-gate-runner", prompt: "Invoke
      Skill({skill: \"iru-java-test\"}) with no selector and report the pass/fail counts"})`);
    - on a temporary copy of `pom.xml` outside the repository with the project version set to `1.8.0`, `mvn -B validate`
      fails and the output names `com.irurueta:irurueta-statistics:jar:1.5.0-SNAPSHOT`;
    - on the same copy with `irurueta-statistics` also set to `1.4.2`, `mvn -B validate` succeeds;
    - `git status` shows only `pom.xml`, `CHANGELOG.md`, `CLAUDE.md` and `implementation_plan.md`. If
      `src/main/resources/com/irurueta/algebra/build-info.properties` was regenerated, restore it with
      `git checkout --`.
