# Principia examples

Run these programs from the crate root with Cargo and the default features.
Use the filename without `.rs` as the target name.

```sh
cargo run --example 01_two_body_rk4
cargo run --example 03_solver_parity
```

Each program supplies its own inputs and prints a result. Many also check
reference values or invalid inputs with assertions. Run `cargo test --examples`
for the embedded tests. Targets 01, 02, 04, 05 and 06 require `std`, enabled
by default. The other targets also run on the host with
`--no-default-features`.

## Orbit propagation and sensitivity

The [shared orbit setup](common/circular.rs) uses `qtty::dynamics::GM_EARTH`
and a radius in kilometres to compute circular speed and period. The first
two examples start at different radii. Use 03 to compare integrators
on the same initial state and time interval.

| Example | What to look for |
| --- | --- |
| [01_two_body_rk4](01_two_body_rk4.rs) | Follow a circular orbit in 10 s steps. The nearest whole step ends about 1.5 s late, explaining most of the 11 km separation from the start. |
| [02_dopri5_orbit](02_dopri5_orbit.rs) | Set position and velocity tolerances separately and compare the final state with the initial state after one period. |
| [03_solver_parity](03_solver_parity.rs) | Check RK4, DOPRI5 and DOP853 against an analytic circular orbit at 60 s and interpolate the DOP853 midpoint. |
| [04_local_frames](04_local_frames.rs) | Compare the rows of the RTN, VNC and LVLH direction cosine matrices for one inclined orbit. |
| [05_gravity_field](05_gravity_field.rs) | Compare central acceleration with the result including the degree-2 zonal term at the same body-fixed position. |
| [06_stm_propagation](06_stm_propagation.rs) | Read the first row of the state transition matrix (STM) to see how initial position and velocity affect final X. |
| [07_portable](07_portable.rs) | Run the freestanding kernel on the host and check the response to an initial out-of-plane displacement. |

## Attitude and rotation

| Example | What to look for |
| --- | --- |
| [08_attitude](08_attitude.rs) | Check a constant spin rate by differentiating a rotated direction numerically. |
| [09_pointing](09_pointing.rs) | Align two axes and see when a skew secondary direction requires projection. |
| [10_slew](10_slew.rs) | Check peak rate and acceleration during a one-radian turn in two seconds. |
| [11_rigid](11_rigid.rs) | Check energy and angular momentum in free rotation, then apply a torque. |

## Environmental forces and torques

| Example | What to look for |
| --- | --- |
| [12_environment](12_environment.rs) | Evaluate differential gravity, atmospheric drag and radiation pressure with prescribed inputs. |
| [13_surface](13_surface.rs) | Apply equal forces at opposite offsets and see why the torques cancel. |
| [14_loads](14_loads.rs) | Rotate an offset panel and compare the loads under illumination and in darkness. |
| [15_disturbance](15_disturbance.rs) | Check gravity-gradient and magnetic torques against reference vectors in body axes. |

## Propulsion and coupled motion

| Example | What to look for |
| --- | --- |
| [16_mass](16_mass.rs) | Advance mass at a constant rate and check the dry-mass limit. |
| [17_impulse](17_impulse.rs) | Compute the remaining mass after an instantaneous velocity change of 1 km/s. |
| [18_thrust](18_thrust.rs) | Integrate a ten-second pulse with decreasing mass and compare delta-v with the rocket equation. |
| [19_thrusters](19_thrusters.rs) | Fire opposing thrusters to produce torque and consume fuel with zero net force. |
| [20_coupled](20_coupled.rs) | Compare free motion with a body-fixed force and a torque that depends on velocity. |
| [21_hybrid](21_hybrid.rs) | Compare position sensitivity for a scheduled impulse and one triggered by crossing a moving plane. |
