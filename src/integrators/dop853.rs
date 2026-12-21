// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

//! 8th-order adaptive Runge-Kutta integrator (Hairer–Norsett–Wanner DOP853).
//!
//! ## Scientific scope
//!
//! Sinum supplies DOP853 8(5,3), combining fifth- and third-order
//! error estimates. Accepted endpoints retain their slopes for the
//! compatible cubic Hermite interpolator.
//!
//! ## Technical scope
//!
//! Generic over caller-owned context `Ctx`, continuous time scale `S`,
//! reference center `C`, and frame `F`. All typed.
//!
//! ## References
//!
//! * Hairer, Norsett & Wanner, *Solving ODEs I*, 2nd ed., Springer (1993), §II.5.
//! * FORTRAN source: <http://www.unige.ch/~hairer/software.html>.

#![allow(clippy::excessive_precision)]

use crate::Epoch as Time;
use affn::cartesian;
use affn::centers::ReferenceCenter;
use affn::frames::ReferenceFrame;
#[cfg(not(any(feature = "std", test)))]
use qtty::Real;
use qtty::{IntegratorTolerances, Second};
use tempoch::ContinuousScale;

use super::{
    adapter::{self, validate_step_bounds, validate_tolerances},
    AdaptiveStepper,
};
use crate::error::PrincipiaError;
use crate::models::AccelerationModel;
use crate::state::{DynamicsState, StateDerivative, Velocity};
use sinum::ode::{AdaptiveMethod, InitialStep};

/// Stateful DOP853 integrator (8th-order adaptive Runge-Kutta).
#[derive(Debug, Clone, Copy)]
pub struct Dop853 {
    /// Error control tolerances.
    pub tolerances: IntegratorTolerances,
    /// Maximum allowed step size.
    pub h_max: Second,
    /// Minimum allowed step size.
    pub h_min: Second,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct Dop853Serde {
    rel: f64,
    abs_pos: [f64; 3],
    abs_vel: [f64; 3],
    h_max_s: f64,
    h_min_s: f64,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Dop853 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Dop853Serde {
            rel: self.tolerances.rel.value(),
            abs_pos: [
                self.tolerances.abs_pos[0].value(),
                self.tolerances.abs_pos[1].value(),
                self.tolerances.abs_pos[2].value(),
            ],
            abs_vel: [
                self.tolerances.abs_vel[0].value(),
                self.tolerances.abs_vel[1].value(),
                self.tolerances.abs_vel[2].value(),
            ],
            h_max_s: self.h_max.value(),
            h_min_s: self.h_min.value(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Dop853 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let helper = Dop853Serde::deserialize(deserializer)?;
        Ok(Self {
            tolerances: IntegratorTolerances {
                rel: qtty::tolerances::RelativeTolerance::new(helper.rel),
                abs_pos: [
                    qtty::tolerances::AbsoluteTolerancePosition::new_km(helper.abs_pos[0]),
                    qtty::tolerances::AbsoluteTolerancePosition::new_km(helper.abs_pos[1]),
                    qtty::tolerances::AbsoluteTolerancePosition::new_km(helper.abs_pos[2]),
                ],
                abs_vel: [
                    qtty::tolerances::AbsoluteToleranceVelocity::new_km_s(helper.abs_vel[0]),
                    qtty::tolerances::AbsoluteToleranceVelocity::new_km_s(helper.abs_vel[1]),
                    qtty::tolerances::AbsoluteToleranceVelocity::new_km_s(helper.abs_vel[2]),
                ],
            },
            h_max: Second::new(helper.h_max_s),
            h_min: Second::new(helper.h_min_s),
        })
    }
}

impl Dop853 {
    /// Construct with default bounds: `h_max = 86 400 s`, `h_min = 1 μs`.
    pub fn new(tolerances: IntegratorTolerances) -> Self {
        Self {
            tolerances,
            h_max: Second::new(86_400.0),
            h_min: Second::new(1e-6),
        }
    }

    /// Construct and validate the integrator configuration.
    pub fn try_new(tolerances: IntegratorTolerances) -> Result<Self, PrincipiaError> {
        let integrator = Self::new(tolerances);
        integrator.validate()?;
        Ok(integrator)
    }

    fn validate(&self) -> Result<(), PrincipiaError> {
        validate_tolerances(self.tolerances)?;
        validate_step_bounds(self.h_min, self.h_max)
    }

    /// Override the maximum step size.
    pub fn with_h_max(mut self, h_max: Second) -> Self {
        self.h_max = h_max;
        self
    }

    /// Override the minimum step size.
    pub fn with_h_min(mut self, h_min: Second) -> Self {
        self.h_min = h_min;
        self
    }
}

impl<Ctx, S, C, F> AdaptiveStepper<Ctx, S, C, F> for Dop853
where
    S: ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    fn solver(&self) -> Option<(AdaptiveMethod, IntegratorTolerances, Second, Second)> {
        Some((
            AdaptiveMethod::Dop853,
            self.tolerances,
            self.h_min,
            self.h_max,
        ))
    }
    #[allow(clippy::type_complexity)]
    fn step<M: AccelerationModel<Ctx, S, C, F>>(
        &self,
        model: &M,
        state: &DynamicsState<S, C, F>,
        h_try: Second,
        ctx: &Ctx,
    ) -> Result<(DynamicsState<S, C, F>, Second, Second, u32), PrincipiaError> {
        self.validate()?;
        let (s, h_used, h_next, _dense, rejected) = dop853_step(
            model,
            state,
            h_try,
            self.tolerances,
            self.h_min,
            self.h_max,
            ctx,
        )?;
        Ok((s, h_used, h_next, rejected))
    }
}

/// Cached endpoints of an accepted DOP853 step, for cubic-Hermite dense output.
///
/// This provides O(h⁴) cubic-Hermite interpolation based on the step endpoints
/// and their derivatives — not the full 8th-order DOP853 continuous-extension
/// polynomial. Sufficient for most orbit propagation use cases.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "DynamicsState<S, C, F>: serde::Serialize, StateDerivative<F>: serde::Serialize",
        deserialize = "DynamicsState<S, C, F>: serde::Deserialize<'de>, StateDerivative<F>: serde::Deserialize<'de>"
    ))
)]
pub struct Dop853Step<S, C, F>
where
    S: ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    /// State at the start of the accepted step.
    pub state_start: DynamicsState<S, C, F>,
    /// State at the end of the accepted step.
    pub state_end: DynamicsState<S, C, F>,
    pub(super) deriv_start: StateDerivative<F>,
    pub(super) deriv_end: StateDerivative<F>,
    /// Actual (signed) step size in seconds.
    pub h_used: f64,
}

impl<S, C, F> Dop853Step<S, C, F>
where
    S: ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    /// Cubic-Hermite interpolation at instant `t`.
    ///
    /// Returns `None` if `t` lies outside the step interval.
    pub fn interpolate(&self, t: Time<S>) -> Option<DynamicsState<S, C, F>> {
        let t_start = self.state_start.epoch;
        let dt_from_start = (t - t_start).value();
        let theta = dt_from_start / self.h_used;
        if !(0.0..=1.0).contains(&theta) {
            return None;
        }
        let h = self.h_used;
        let h00 = 2.0 * theta.powi(3) - 3.0 * theta.powi(2) + 1.0;
        let h10 = theta.powi(3) - 2.0 * theta.powi(2) + theta;
        let h01 = -2.0 * theta.powi(3) + 3.0 * theta.powi(2);
        let h11 = theta.powi(3) - theta.powi(2);

        let interp = |y0: f64, y1: f64, f0: f64, f1: f64| -> f64 {
            h00 * y0 + h * h10 * f0 + h01 * y1 + h * h11 * f1
        };

        use qtty::unit::Kilometer;
        let px = interp(
            self.state_start.position.x().value(),
            self.state_end.position.x().value(),
            self.deriv_start.vel.x().value(),
            self.deriv_end.vel.x().value(),
        );
        let py = interp(
            self.state_start.position.y().value(),
            self.state_end.position.y().value(),
            self.deriv_start.vel.y().value(),
            self.deriv_end.vel.y().value(),
        );
        let pz = interp(
            self.state_start.position.z().value(),
            self.state_end.position.z().value(),
            self.deriv_start.vel.z().value(),
            self.deriv_end.vel.z().value(),
        );
        let vx = interp(
            self.state_start.velocity.x().value(),
            self.state_end.velocity.x().value(),
            self.deriv_start.acc.x().value(),
            self.deriv_end.acc.x().value(),
        );
        let vy = interp(
            self.state_start.velocity.y().value(),
            self.state_end.velocity.y().value(),
            self.deriv_start.acc.y().value(),
            self.deriv_end.acc.y().value(),
        );
        let vz = interp(
            self.state_start.velocity.z().value(),
            self.state_end.velocity.z().value(),
            self.deriv_start.acc.z().value(),
            self.deriv_end.acc.z().value(),
        );

        Some(DynamicsState {
            epoch: t,
            position: cartesian::Position::<C, F, Kilometer>::new_with_params(
                self.state_start.position.center_params().clone(),
                px,
                py,
                pz,
            ),
            velocity: Velocity::<F>::new(vx, vy, vz),
        })
    }
}

/// Single adaptive DOP853 step.
///
/// Returns `(new_state, h_used, h_next, dense_output, steps_rejected)`.
///
/// # Errors
///
/// * [`PrincipiaError::StepControlFailed`] after 50 failed iterations.
/// * [`PrincipiaError::StepBelowMinimum`] if step shrinks below `h_min`.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub fn dop853_step<M, Ctx, S, C, F>(
    model: &M,
    s: &DynamicsState<S, C, F>,
    h_try: Second,
    tol: IntegratorTolerances,
    h_min: Second,
    h_max: Second,
    ctx: &Ctx,
) -> Result<
    (
        DynamicsState<S, C, F>,
        Second,
        Second,
        Dop853Step<S, C, F>,
        u32,
    ),
    PrincipiaError,
>
where
    M: AccelerationModel<Ctx, S, C, F>,
    S: ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    validate_step_bounds(h_min, h_max)?;
    let dt = h_try.signum() * h_try.abs().clamp(h_min, h_max);
    let mut advance = adapter::session(
        adapter::Settings(AdaptiveMethod::Dop853, tol, h_min, h_max),
        model,
        s,
        ctx,
        InitialStep::Given(dt.abs()),
        dt,
    )?;
    let (step, next, rejected) = advance()?.ok_or(PrincipiaError::InvalidStepRequest {
        reason: "zero adaptive step",
    })?;
    Ok((
        step.state_end.clone(),
        Second::new(step.h_used),
        next,
        step,
        rejected,
    ))
}

/// Propagate `state` for `total_dt` using DOP853 with automatic step sizing.
///
/// # Errors
///
/// Propagates any [`PrincipiaError`] returned by the model or step controller.
pub fn dop853_propagate<M, Ctx, S, C, F>(
    model: &M,
    state: DynamicsState<S, C, F>,
    total_dt: Second,
    tol: IntegratorTolerances,
    ctx: &Ctx,
) -> Result<DynamicsState<S, C, F>, PrincipiaError>
where
    M: AccelerationModel<Ctx, S, C, F>,
    S: ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    adapter::interval(AdaptiveMethod::Dop853, model, state, total_dt, tol, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrators::AdaptiveStepper;
    use crate::models::TwoBody;
    use crate::Epoch as Time;
    use affn::centers::ReferenceCenter;
    use affn::frames::ReferenceFrame;
    use qtty::unit::Kilometer;
    use qtty::{GravitationalParameter, KmPerSecond, Second};
    use tempoch::TT;

    #[derive(Debug, Clone, Copy)]
    struct Inertial;
    impl ReferenceFrame for Inertial {
        fn frame_name() -> &'static str {
            "Inertial"
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct Center;
    impl ReferenceCenter for Center {
        type Params = ();
        fn center_name() -> &'static str {
            "Center"
        }
    }

    fn circular_state() -> crate::state::DynamicsState<TT, Center, Inertial> {
        let mu = 398_600.441_8_f64;
        let r = 7000.0_f64;
        let v = (mu / r).sqrt();
        crate::state::DynamicsState::new(
            Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
            affn::cartesian::Position::<Center, Inertial, Kilometer>::new(r, 0.0, 0.0),
            affn::cartesian::Velocity::<Inertial, KmPerSecond>::new(0.0, v, 0.0),
        )
    }

    fn model() -> TwoBody {
        TwoBody::new(GravitationalParameter::new(398_600.441_8))
    }

    fn tol() -> IntegratorTolerances {
        IntegratorTolerances::uniform(1e-9, 1e-6, 1e-9)
    }

    #[test]
    fn try_new_rejects_invalid_tolerances() {
        let bad = IntegratorTolerances::uniform(1e-9, 0.0, 1e-9);
        assert!(matches!(
            Dop853::try_new(bad),
            Err(PrincipiaError::InvalidTolerance { .. })
        ));
    }

    #[test]
    fn with_h_max_overrides() {
        let d = Dop853::new(tol()).with_h_max(Second::new(300.0));
        assert!((d.h_max.value() - 300.0).abs() < 1e-12);
    }

    #[test]
    fn with_h_min_overrides() {
        let d = Dop853::new(tol()).with_h_min(Second::new(0.01));
        assert!((d.h_min.value() - 0.01).abs() < 1e-12);
    }

    #[test]
    fn dop853_step_free_function_succeeds() {
        let s0 = circular_state();
        let result = dop853_step(
            &model(),
            &s0,
            Second::new(30.0),
            tol(),
            Second::new(1e-6),
            Second::new(86_400.0),
            &(),
        );
        assert!(result.is_ok());
        let (s1, h_used, _h_next, _dense, _rejected) = result.unwrap();
        assert!(h_used.value() > 0.0);
        let r = (s1.position.x().value().powi(2)
            + s1.position.y().value().powi(2)
            + s1.position.z().value().powi(2))
        .sqrt();
        assert!((r - 7000.0).abs() < 1.0);
    }

    #[test]
    fn adaptive_stepper_trait_step_succeeds() {
        let integrator = Dop853::new(tol());
        let s0 = circular_state();
        let (s1, _h_used, _h_next, _rejected) = integrator
            .step(&model(), &s0, Second::new(30.0), &())
            .unwrap();
        let r = (s1.position.x().value().powi(2)
            + s1.position.y().value().powi(2)
            + s1.position.z().value().powi(2))
        .sqrt();
        assert!((r - 7000.0).abs() < 1.0);
    }

    #[test]
    fn dop853_propagate_zero_duration_returns_initial() {
        let s0 = circular_state();
        let s = dop853_propagate(&model(), s0, Second::new(0.0), tol(), &()).unwrap();
        assert_eq!(s, s0);
    }

    #[test]
    fn dop853_propagate_full_orbit_radius_conserved() {
        let s0 = circular_state();
        let mu = 398_600.441_8_f64;
        let period = 2.0 * core::f64::consts::PI * (7000.0_f64.powi(3) / mu).sqrt();
        let s = dop853_propagate(&model(), s0, Second::new(period), tol(), &()).unwrap();
        let r = (s.position.x().value().powi(2)
            + s.position.y().value().powi(2)
            + s.position.z().value().powi(2))
        .sqrt();
        assert!((r - 7000.0).abs() < 0.1);
    }

    #[test]
    fn dense_output_interpolates_within_step() {
        let s0 = circular_state();
        let (s1, h_used, _h_next, dense, _rejected) = dop853_step(
            &model(),
            &s0,
            Second::new(60.0),
            tol(),
            Second::new(1e-6),
            Second::new(86_400.0),
            &(),
        )
        .unwrap();
        let t_mid = crate::epoch::shift(s0.epoch, Second::new(h_used.value() * 0.5)).unwrap();
        let mid = dense
            .interpolate(t_mid)
            .expect("interpolation should succeed for midpoint");
        let r_mid = (mid.position.x().value().powi(2)
            + mid.position.y().value().powi(2)
            + mid.position.z().value().powi(2))
        .sqrt();
        let r_start = (s0.position.x().value().powi(2)
            + s0.position.y().value().powi(2)
            + s0.position.z().value().powi(2))
        .sqrt();
        let r_end = (s1.position.x().value().powi(2)
            + s1.position.y().value().powi(2)
            + s1.position.z().value().powi(2))
        .sqrt();
        assert!((r_mid - r_start).abs() < 1.0);
        let _ = r_end;
    }

    #[test]
    fn dense_output_none_outside_step() {
        let s0 = circular_state();
        let (_s1, h_used, _h_next, dense, _rejected) = dop853_step(
            &model(),
            &s0,
            Second::new(60.0),
            tol(),
            Second::new(1e-6),
            Second::new(86_400.0),
            &(),
        )
        .unwrap();
        let t_outside = crate::epoch::shift(s0.epoch, Second::new(h_used.value() * 2.0)).unwrap();
        assert!(dense.interpolate(t_outside).is_none());
    }

    #[test]
    fn step_below_minimum_triggered_by_tight_tolerance() {
        let tight = IntegratorTolerances::uniform(1e-30, 1e-30, 1e-30);
        let s0 = circular_state();
        let h_min = Second::new(90.0);
        let h_max = Second::new(100.0);
        let result = dop853_step(&model(), &s0, Second::new(100.0), tight, h_min, h_max, &());
        assert!(matches!(
            result,
            Err(crate::error::PrincipiaError::StepBelowMinimum { .. })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn dop853_serde_roundtrip() {
        let d = Dop853::new(IntegratorTolerances::uniform(1e-9, 1e-6, 1e-9));
        let json = serde_json::to_string(&d).expect("serialize");
        let d2: Dop853 = serde_json::from_str(&json).expect("deserialize");
        assert!((d.h_max.value() - d2.h_max.value()).abs() < 1e-30);
        assert!((d.h_min.value() - d2.h_min.value()).abs() < 1e-30);
    }
}
