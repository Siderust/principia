# Changelog

All notable changes to `principia` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.9.0] - 2027-01-01
### BREAKING CHANGE
- use tempoch 0.13 for the time types that appear in this
crate's public API.
- use affn 0.14 for the affn types that appear in this
crate's public API.

## [0.8.0] - 2026-12-25
### BREAKING CHANGE
- use Affn 0.13, Qtty 0.10 and Tempoch Core 0.12. Construct local frames fallibly and access validated matrices through dcm(). Handle displacement conversion errors.

### Feat
- **portable**: isolate allocation-free dynamics from archive dependencies (#43)
- **hybrid**: transport burn and impulse sensitivities with correlated execution errors (#42)
- **coupled**: integrate translation and rotation at common RK4 stages (#41)
- **disturbance**: evaluate gravity-gradient and magnetic body torques (#40)
- **rigid**: propagate Euler dynamics with checked body inertia (#39)
- **integrators**: delegate mechanical and variational Runge-Kutta steps to Sinum (#38)
- **portable**: isolate allocation-free dynamics from archive dependencies
- **hybrid**: transport burn and impulse sensitivities with correlated execution errors
- **disturbance**: evaluate gravity-gradient and magnetic body torques
- **thrusters**: resolve mounted engine forces moments and mass flows (#37)
- **thrusters**: resolve mounted engine forces moments and mass flows
- **loads**: resolve aerodynamic and radiation loads on oriented surfaces (#36)
- **loads**: resolve aerodynamic and radiation loads on oriented surfaces
- **coupled**: integrate translation and rotation at common RK4 stages
- **rigid**: propagate Euler dynamics with checked body inertia
- **integrators**: delegate mechanical and variational Runge-Kutta steps to Sinum
- **slew**: enforce analytic rate and acceleration limits on rest-to-rest turns (#35)
- **slew**: enforce analytic rate and acceleration limits on rest-to-rest turns
- **pointing**: prescribe inertial and constrained two-vector orientations (#34)
- **pointing**: prescribe inertial and constrained two-vector orientations
- **surface**: compose projected facets and moments about the center of mass (#33)
- **surface**: compose projected facets and moments about the center of mass
- **environment**: share differential gravity and incident pressure laws (#32)
- **environment**: share differential gravity and incident pressure laws
- **thrust**: evaluate finite burn segments and individual propellant flows (#31)
- **thrust**: evaluate finite burn segments and individual propellant flows
- **impulse**: apply atomic forward velocity and rocket resets (#30)
- **impulse**: apply atomic forward velocity and rocket resets
- **attitude**: bind body angular derivatives to checked orientation samples (#29)
- **attitude**: bind body angular derivatives to checked orientation samples
- **mass**: compose typed mechanical mass and force derivatives (#28)
- **mass**: compose typed mechanical mass and force derivatives
- **frames**: share typed orbital bases and epoch-tagged orientations (#27)
- **frames**: share typed orbital bases and epoch-tagged orientations

### Fix
- **release**: synchronize the portable lockfile during version bumps (#46)
- **release**: synchronize the portable lockfile during version bumps
- **disturbance**: resolve body axes from attitude at the state epoch
- **hybrid**: expose typed orbital and mass blocks instead of raw matrices
- **impulse**: reject even sub-precision burns at dry mass
- **gravity**: gate portable math imports with harmonic kernels
- **deps**: update serde_json to the audited patch release

### Refactor
- **examples**: preserve typed quantities in calculations and output
- **thrusters**: accumulate each engine force once in the body wrench
- **loads**: rotate incident direction once per source
- **slew**: keep body axes, angles and derivative limits typed
- **pointing**: compose basis changes through a typed triad
- **surface**: use typed moments and move attitude lookup to frames
- **environment**: retain typed displacements and pressures through force evaluation
- **thrust**: share directed forces and retain typed flow and time ratios
- **impulse**: evaluate the rocket equation with a typed velocity ratio
- **attitude**: validate typed derivatives and share example frames
- **mass**: preserve units through flow, acceleration and exhaust calculations

## [0.7.1] - 2026-10-31

### Fixed

- Upgrade `tempoch` to 0.11.2 to reject fractional MJD queries strictly
  outside the final IERS EOP sample and non-finite epochs; valid EOP
  interpolation and leap-second-aware UT1 remain unchanged upstream.

### Changed

- Prepare the 0.7.1 patch release, keeping Principia's public APIs,
  numerical dynamics algorithms and supported Cargo features unchanged.

## [0.7.0] - Unreleased

### Changed

- **Breaking:** upgrade `affn` to `0.12`, preserving existing features. Public
  geometry types now share affn 0.12; downstream callers must use a compatible
  version. No compatibility wrappers or geometry algorithms are added.
- Upgrade `tempoch` to `0.11` to keep a single affn version in the dependency graph.
- Temporarily pin the Tempoch migration revision until its 0.11.0 release.

## [0.6.0] - 2026-10-12

### Changed

- **Breaking:** upgrade public time types to `tempoch` 0.10.0.
- Remove temporary Git overrides and use the published Tempoch crates.

## [0.5.0] - 2026-10-11

### Changed

- **Breaking:** upgrade `affn` to `0.11`. Public geometry types and traits now
  use this version; downstream crates must use the same compatible `affn` version.
- Upgrade `tempoch` to `0.9` to share `affn` 0.11 throughout the dependency graph.
- Temporarily pin the tempoch migration commit until its 0.9.0 release is published.

## [0.4.0] - Unreleased

### Changed

- Upgrade `tempoch` to 0.8.0. Continuous-scale dynamics epochs retain their
  SI-second semantics; no UTC JD/MJD conversion is implemented in Principia.

## [0.3.0] - 2026-09-30

### Added

- First-class `no_std` support with an `alloc` feature for heap-backed functionality.
- CI coverage for `no_std + alloc` builds, including the `thumbv7em-none-eabihf` bare-metal target.

### Changed

- Updated `affn` from v0.8 to v0.10.
- Updated `tempoch` from v0.6 to v0.7.
- Propagated `std`, `alloc`, `serde`, and `astro` feature configuration through dependencies.
- Enabled Serde's `alloc` support for non-`std` configurations.
- Updated package metadata to advertise `no_std` support.
- Refreshed dependency lockfile.

## [0.2.1] - 2026-06-01

### Changed

- update affn to v0.8

## [0.2.0] - 2026-05-26

### Added
- `PrincipiaError` variants: `InvalidParameter`, `NonFiniteValue`, `NonPositiveValue`, `InvalidTolerance`, `InvalidGravityRequest`, `InvalidPropagationConfig`
- `DynamicsState::try_new`, `is_finite`, `position_norm`, `velocity_norm`
- `StateDerivative::try_new`
- `TwoBody::try_new`, `try_with_min_radius`, `with_min_radius`; configurable `min_radius` field
- `J2::try_new`, `try_with_min_radius`, `with_min_radius`; configurable `min_radius` field
- `GravityConstants::try_new`
- `PropagationConfig::validate()`
- Typed `spherical_harmonic_acceleration` wrapper; raw kernel renamed to `spherical_harmonic_acceleration_raw_km`
- `rtn_from_raw_km_km_s`, `vnc_from_raw_km_km_s`, `lvlh_from_raw_km_km_s` (renamed from `*_from_state`)
- `StateCovariance::try_diagonal_from_sigmas`, `try_from_row_major`
- `ProcessNoise::try_diagonal_from_sigmas`
- `VariationalConfig::try_new`
- `EventDirection` enum; `RadialThresholdEvent` uses `direction: EventDirection` instead of `falling: bool`
- `serde` support for stable value types including states, models, frames, covariance, errors, and integrator configs
- Five runnable examples: `two_body_rk4`, `dopri5_orbit`, `local_frames`, `gravity_field`, `stm_propagation`

### Changed
- All SPDX headers corrected from `AGPL-3.0-or-later` to `AGPL-3.0-only`
- `rk4_propagate` now returns `Err(InvalidParameter)` for zero or non-finite step size
- `spherical_harmonic_acceleration_raw_km` no longer silently truncates degree/order; the typed wrapper validates requests explicitly
- README now documents WIP status, unit policy, crate boundary, serde coverage, and example entry points
- CI now checks additional feature combinations and runs `cargo test --no-default-features`

### Removed
- Raw `rtn_from_state`, `vnc_from_state`, `lvlh_from_state` helpers replaced by `*_raw_km_km_s` variants

## [0.1.0] - 2026-05-22

### Added
- Initial extraction of generic Newtonian numerical dynamics from
  `siderust::astro::dynamics`:
  - `DynamicsState<S, C, F>` and `StateDerivative<F>`
  - `AccelerationModel<Ctx, S, C, F>`, `AccelerationPartials<F>`,
    `CompositeModel`
  - Numerical `TwoBody` and generic `J2` acceleration models
  - Gravity-field provider trait and typed spherical-harmonic
    acceleration kernel
  - RK4, DOPRI5, and DOP853 integrators with a shared `Stepper` trait
  - Adaptive propagation driver, configuration, results, and event
    interface (including `RadialThresholdEvent`)
  - Variational equations and state-transition matrix propagation
  - Local trajectory frames (`LocalTrajectoryFrame`) with `RTN`,
    `VNC`, `LVLH` markers
  - Typed covariance transport with `ProcessNoise`
  - `PrincipiaError` crate-level error family

### Migration
Replaces the former generic surface of `siderust::astro::dynamics`.
Astronomy-specific perturbations (drag, SRP, third-body, Earth
geopotential adapters, Earth rotation, atmospheres, ephemeris-backed
contexts) now live in `siderust::astro::dynamics`. See the
project README for the full old-to-new mapping.

[0.3.0]: https://github.com/Siderust/principia/releases/tag/v0.3.0
[0.2.0]: https://github.com/siderust/siderust/releases/tag/principia-v0.2.0
[0.1.0]: https://github.com/siderust/siderust/releases/tag/principia-v0.1.0
