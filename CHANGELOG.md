# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-12

### Added

- Bilingual project and architecture documentation.
- Python 3.12 setup, regression checks and repeatable submission generation.

### Changed

- Organized source data, project code, experiments and legacy outputs by purpose.
- Moved group identity information to local configuration.
- Isolated quick runs and full runs under the runs directory.

### Fixed

- Assigned matching input profiles to the same holdout partition and cross-validation group.
- Passed optimizer seeds explicitly and protected GA parents from in-place mutation.
- Verified recorded optimizer choices against their objective values and convergence history.
