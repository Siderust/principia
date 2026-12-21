# principia

[![Crates.io](https://img.shields.io/crates/v/principia)](https://crates.io/crates/principia)
[![docs.rs](https://img.shields.io/docsrs/principia)](https://docs.rs/principia)
[![CI](https://github.com/Siderust/principia/actions/workflows/ci.yml/badge.svg)](https://github.com/Siderust/principia/actions/workflows/ci.yml)
[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-blue)](LICENSE)

> **Pre-1.0 — API is not yet stable.** Expect breaking changes in every minor release.

Typed Newtonian numerical dynamics for Rust: state propagation,
acceleration-model composition, RK4 / DOPRI5 / DOP853 integrators,
variational equations / STM, covariance transport, local trajectory
frames, and gravity-field kernels.

`principia` is the **numerical** companion to
[`apside`](https://github.com/Siderust/apside) (analytic
Kepler / conic mechanics). Both build on the typed primitives in
[`qtty`](https://github.com/Siderust/qtty),
[`affn`](https://github.com/Siderust/affn), and
[`tempoch`](https://github.com/Siderust/tempoch).

## Unit conventions

Translational states use kilometres (km) and km s⁻¹.
Mass is in kg, signed flow in kg/s and applied force in N. The mass
adapter converts N/kg to km s⁻². Effective exhaust speed is in m/s.
Gravitational parameters are in km³ s⁻².  
Time is in seconds via [`tempoch`] typed instants; no raw epoch floats appear in public APIs.  
No time-scale conversion is performed inside principia; callers must supply a consistent epoch.

## Crate boundary

`principia` is domain-agnostic: it contains no constants for specific celestial bodies (no Earth GM, no Moon radius).  
Body-specific constants belong in `siderust`.  
`principia` uses [Sinum](https://github.com/Siderust/sinum) for ODE integration alongside `qtty` (units), `tempoch` (time), and `affn` (coordinates).

## Layering

```text
qtty + affn + tempoch
        |
        +--> apside   # analytic Kepler / conic mechanics
        |
        +--> principia   # numerical Newtonian dynamics + propagation
                    |
                    +--> siderust   # astronomy/geodesy adapters
                                    # (ephemerides, EOP, atmospheres, ...)
```

`principia` does **not** own ephemerides, Earth orientation data,
atmosphere policy, named body constants, observatories, or mission
policies. Raw numerical kernels are explicitly marked as `*_raw_*`
helpers; typed wrappers are preferred at the public API boundary.

## Features

- `default = ["std"]`
- `std` / `alloc` — standard / allocator support
- `serde` — serialization support for stable value types listed below
- `astro` — optional convenience aliases over `affn` astronomical frame
  markers only; it does **not** add body constants, ephemerides,
  observatory policy, or any Siderust-specific adapter

### Portable profiles

| Cargo features | Supported scope | Evidence |
| --- | --- | --- |
| `--no-default-features` | Fixed-size states, two-body and J2 gravity, Runge–Kutta steps, STM and covariance, attitude, rigid dynamics, thrust and coupled kernels | Host tests and freestanding two-body + STM link without a global allocator |
| `--no-default-features --features alloc` | Adds composite models, sampled propagation, STM series and spherical harmonics | Host tests and target compile checks. Applications supply allocation |
| Default `std` | Includes `alloc` and host conveniences | Host execution |
| `serde` / `astro` | Optional extensions outside the freestanding link claim. Serialization requires allocation | Host all-feature tests |

Use `principia::Epoch<S>` for continuous scales across profiles. With allocation this
is `tempoch::Time<S>`. Core builds wrap `tempoch::portable::Coordinate<S>` and
preserve split seconds. Replace epoch addition with `epoch::shift(t, dt)?` and
`advance_with_epoch` with `try_advance_with_epoch` for checked portable code.
Enabling `alloc` preserves the previous time API. Core builds explicitly select
Qtty density units independently of Tempoch's archive dependency.

Reproduce with Rust 1.100.0 from the checkout root.

```sh
rustup target add thumbv7em-none-eabihf riscv32imac-unknown-none-elf
scripts/check-portable.sh
cargo test --all-targets --no-default-features
cargo test --all-targets --no-default-features --features alloc
cargo run --example portable
```

The script checks normal target dependencies and links a separate consumer
with panic abort. Its entry point retains gravity and variational RK4 with
runtime input. The host runs the same kernel against circular motion at TT
J2000 and the analytic normal perturbation over 60 s. Target builds provide
no board startup, stack budget, execution timing or hardware accuracy evidence.
The local CI gate tracks [shared DevOps support](https://github.com/Siderust/DevOps/issues/23).

## `serde` coverage

With the `serde` feature enabled, `principia` serializes these stable value types:

| Type | Notes |
|---|---|
| `DynamicsState` | Serializes epoch, center parameters, and Cartesian components |
| `StateDerivative` | Serializes raw velocity/acceleration components |
| `TwoBody` | Includes configurable `min_radius` |
| `J2` | Includes configurable `min_radius` |
| `GravityConstants` | |
| `AccelerationPartials` | Serializes Jacobian blocks as raw 3×3 arrays |
| `Rk4`, `Dopri5`, `Dop853` | Adaptive integrators serialize embedded tolerance values and step bounds |
| `Dop853Step` | Serializes cached step endpoints and derivatives |
| `EventDirection` | |
| `RadialThresholdEvent` | |
| `LocalTrajectoryFrame` | Serializes the DCM as a raw 3×3 array |
| `StateCovariance` | Serializes as a row-major 6×6 matrix |
| `ProcessNoise` | Serializes as a row-major 6×6 matrix |
| `VariationalConfig` | |
| `PrincipiaError` | |

`PropagationConfig` is **not** serializable because it holds a boxed event detector.
`qtty::IntegratorTolerances` is re-exported for convenience, but its serde support is owned by `qtty`, not by `principia`.

## Public vocabulary

| Concept | Type |
|---|---|
| Cartesian state | `DynamicsState<S, C, F>` |
| State time derivative | `StateDerivative<F>` |
| Acceleration model trait | `AccelerationModel<Ctx, S, C, F>` |
| Acceleration Jacobian blocks | `AccelerationPartials<F>` |
| Local trajectory frame | `LocalTrajectoryFrame` + `RTN` / `VNC` / `TNW` / `LVLH` |
| Crate-level error | `PrincipiaError` |

## Examples

Runnable examples live under [`examples/`](examples):

- [`surface`](examples/surface.rs)
- [`portable`](examples/portable.rs) runs the freestanding orbit kernel on the host.
- [`solver_parity`](examples/solver_parity.rs) checks the three Sinum adapters against a circular orbit.
- `two_body_rk4`
- [`mass`](examples/mass.rs)
- [`environment`](examples/environment.rs)
- [`loads`](examples/loads.rs)
- `dopri5_orbit`
- [`disturbance`](examples/disturbance.rs) compares magnetic and gravity-gradient torques.
- [`thrust`](examples/thrust.rs)
- [`thrusters`](examples/thrusters.rs)
- [`coupled`](examples/coupled.rs) compares shared-stage and independent motion.
- `local_frames`
- [`impulse`](examples/impulse.rs)
- `gravity_field`
- [`rigid`](examples/rigid.rs) checks Euler dynamics and torque-free invariants.
- [`attitude`](examples/attitude.rs)
- [`slew`](examples/slew.rs)
- `stm_propagation`
- [`hybrid`](examples/hybrid.rs) checks burn and event sensitivities.
- [`pointing`](examples/pointing.rs)

Run them with:

```bash
cargo run --example two_body_rk4 --all-features
cargo run --example dopri5_orbit --all-features
cargo run --example local_frames --all-features
cargo run --example gravity_field --all-features
cargo run --example stm_propagation --all-features
```

## License

AGPL-3.0-only. See [`LICENSE`](LICENSE).

### Instantaneous local axes

Use `frames::OrbitalFrame` and `TNW::to_parent(&state)` to map a
`Direction<TNW>` to the state frame. TNW orders the velocity, in-plane
normal and orbit normal axes as (V, −C, N) of VNC. The typed constructors
require radius above 1e-9 km and speed above 1e-9 km/s. Parallel or numerically
unresolved directions and improper rotations fail. These maps rotate free
vectors only. They do not model derivatives of moving axes.

`frames::AttitudeProvider` supplies an orientation sample with its actual
continuous epoch. Check that epoch against the requested event time.
Enable `astro` for the ICRS and ICRF implementations of `InertialFrame`.


### Integration backend

Sinum 0.5.1 owns the explicit Runge–Kutta methods and adaptive controllers.
Principia supplies a typed Cartesian phase, elapsed seconds, epoch and center,
RMS normalization with separate absolute tolerances per component, and the
augmented state for variational RK4. Interval calls retain slope and controller
history. The corrected DOP853 8(5,3) estimator can change step counts.
The public step facades and serialized endpoint/slope layout are unchanged.

Built-in adaptive propagation samples accepted steps with cubic Hermite
interpolation, including for dense output and estimated crossing times.
Detector order and terminal-step semantics are preserved. Output requests
no longer split steps. Set a maximum step appropriate for event separation
and interpolation accuracy. Split at discontinuities.
