# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- `metrics` module with a NumPy re-implementation of the NEST-Score batch-mixing metric (`metrics.nest_score`, `metrics.nest_score_cells`, `metrics.nest_pairwise`), including an optional label-conditioned variant

### Changed

- Migrated project setup to [cookiecutter-scverse](https://github.com/scverse/cookiecutter-scverse)
- Apply scverse cookie-cutter ([#1](https://github.com/lueckenlab/metricscape/pull/1)) [@mumichae](https://github.com/mumichae)
- Test and docs coverage ([#5](https://github.com/lueckenlab/metricscape/pull/5)) [@mumichae](https://github.com/mumichae)
- Add OpenProblems controls, data simulations and complete metric evaluations ([#4](https://github.com/lueckenlab/metricscape/pull/4)) [@mumichae](https://github.com/mumichae)

## [0.1.0]

### Added

- Score I/O, search-space simulation, response/correlation/ranking tools and plotting
