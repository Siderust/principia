// SPDX-License-Identifier: AGPL-3.0-only
//! Sinum adapter. The independent variable is elapsed time in seconds.
//! The fixed origin, center parameters and time scale stay in the template.
use super::{
    AccelerationModel, Dop853Step, DynamicsState, IntegratorTolerances, PrincipiaError as Error,
    StateDerivative,
};
use crate::state::{Position, Velocity};
use affn::{cartesian::Displacement, centers::ReferenceCenter, frames::ReferenceFrame};
use qtty::{unit::Kilometer, Second};
use sinum::ode::{
    self, AdaptiveMethod, AdaptiveOptions, ComponentTolerance, InitialStep, Linear, OdeState, Point,
};

#[derive(Clone, Copy)]
pub(crate) struct Phase<F: ReferenceFrame>(
    pub(crate) Displacement<F, Kilometer>,
    pub(crate) Velocity<F>,
);
impl<F: ReferenceFrame> Phase<F> {
    pub(crate) fn from_state<S: tempoch::ContinuousScale, C: ReferenceCenter>(
        s: &DynamicsState<S, C, F>,
    ) -> Self {
        Self(Displacement::from_array(*s.position.as_array()), s.velocity)
    }
    pub(crate) fn at<S: tempoch::ContinuousScale, C: ReferenceCenter>(
        &self,
        base: &DynamicsState<S, C, F>,
        dt: Second,
    ) -> Result<DynamicsState<S, C, F>, Error> {
        Ok(DynamicsState::new(
            crate::epoch::shift(base.epoch, dt)?,
            Position::from_array(base.position.center_params().clone(), *self.0.as_array()),
            self.1,
        ))
    }
}
impl<F: ReferenceFrame> Linear for Phase<F> {
    fn plus(&self, b: &Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
    fn scaled(&self, k: f64) -> Self {
        Self(self.0.scale(k), self.1.scale(k))
    }
    fn is_finite(&self) -> bool {
        self.0.is_finite() && self.1.is_finite()
    }
}
impl<F: ReferenceFrame> Linear for StateDerivative<F> {
    fn plus(&self, b: &Self) -> Self {
        self.add(b)
    }
    fn scaled(&self, k: f64) -> Self {
        StateDerivative::scaled(self, k)
    }
    fn is_finite(&self) -> bool {
        self.vel.is_finite() && self.acc.is_finite()
    }
}
impl<F: ReferenceFrame> OdeState<Second> for Phase<F> {
    type Derivative = StateDerivative<F>;
    type Increment = Self;
    fn increment(d: &Self::Derivative, h: Second) -> Self {
        Self(d.vel * h, (d.acc * h).to_unit())
    }
    fn shifted(&self, d: &Self) -> Self {
        self.plus(d)
    }
    fn difference(&self, b: &Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
    fn is_finite(&self) -> bool {
        Linear::is_finite(self)
    }
}

// Compose mechanical states with auxiliary equations without flattening
// their units or evaluating either subsystem at a different stage time.
pub(crate) struct Pair<A, B>(pub(crate) A, pub(crate) B);
impl<A: Linear, B: Linear> Linear for Pair<A, B> {
    fn plus(&self, b: &Self) -> Self {
        Self(self.0.plus(&b.0), self.1.plus(&b.1))
    }
    fn scaled(&self, k: f64) -> Self {
        Self(self.0.scaled(k), self.1.scaled(k))
    }
    fn is_finite(&self) -> bool {
        self.0.is_finite() && self.1.is_finite()
    }
}
impl<A: OdeState<Second>, B: OdeState<Second>> OdeState<Second> for Pair<A, B> {
    type Derivative = Pair<A::Derivative, B::Derivative>;
    type Increment = Pair<A::Increment, B::Increment>;
    fn increment(d: &Self::Derivative, h: Second) -> Self::Increment {
        Pair(A::increment(&d.0, h), B::increment(&d.1, h))
    }
    fn shifted(&self, d: &Self::Increment) -> Self {
        Self(self.0.shifted(&d.0), self.1.shifted(&d.1))
    }
    fn difference(&self, b: &Self) -> Self::Increment {
        Pair(self.0.difference(&b.0), self.1.difference(&b.1))
    }
    fn is_finite(&self) -> bool {
        self.0.is_finite() && self.1.is_finite()
    }
}

pub(crate) fn failure(f: ode::Failure<Error>) -> Error {
    match f.error {
        ode::Error::Derivative(e) => e,
        ode::Error::NonFiniteState | ode::Error::NonFiniteDerivative => Error::NonFiniteValue {
            context: "ODE stage",
        },
        ode::Error::AccuracyUnachievable => Error::StepBelowMinimum {
            reason: "cannot meet tolerance at minimum step",
        },
        ode::Error::InvalidOptions | ode::Error::InvalidInterval | ode::Error::NoProgress => {
            Error::InvalidStepRequest {
                reason: "invalid or stalled ODE step",
            }
        }
        _ => Error::StepControlFailed {
            reason: "Sinum step control failed",
        },
    }
}
pub(crate) fn fixed<Y: OdeState<Second>>(
    state: Y,
    h: Second,
    rhs: impl FnMut(Second, &Y) -> Result<Y::Derivative, Error>,
) -> Result<Y, Error> {
    ode::rk4_step(
        rhs,
        &Point {
            x: Second::zero(),
            state,
        },
        h,
    )
    .map(|s| s.end.state)
    .map_err(failure)
}

#[derive(Clone, Copy)]
pub(crate) struct Settings(
    pub(crate) AdaptiveMethod,
    pub(crate) IntegratorTolerances,
    pub(crate) Second,
    pub(crate) Second,
);
#[allow(clippy::type_complexity)]
pub(crate) fn session<'a, M, Ctx, S, C, F>(
    settings: Settings,
    model: &'a M,
    base: &'a DynamicsState<S, C, F>,
    ctx: &'a Ctx,
    initial: InitialStep<Second>,
    duration: Second,
) -> Result<impl FnMut() -> Result<Option<(Dop853Step<S, C, F>, Second, u32)>, Error> + 'a, Error>
where
    M: AccelerationModel<Ctx, S, C, F>,
    S: tempoch::ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    let Settings(method, tol, min_step, max_step) = settings;
    validate_tolerances(tol)?;
    validate_step_bounds(min_step, max_step)?;
    let norm = move |a: &Phase<F>, b: &Phase<F>, e: &Phase<F>| {
        let pos = (0..3).map(|i| {
            ComponentTolerance::new(
                qtty::length::Kilometers::new(tol.abs_pos[i].value()),
                tol.rel.value(),
            )
            .map_or(f64::NAN, |c| {
                c.normalized(a.0.as_array()[i], b.0.as_array()[i], e.0.as_array()[i])
            })
        });
        let vel = (0..3).map(|i| {
            ComponentTolerance::new(
                qtty::KmPerSeconds::new(tol.abs_vel[i].value()),
                tol.rel.value(),
            )
            .map_or(f64::NAN, |c| {
                c.normalized(a.1.as_array()[i], b.1.as_array()[i], e.1.as_array()[i])
            })
        });
        ode::rms(pos.chain(vel))
    };
    let mut solver = ode::Adaptive::new(
        method,
        move |x, y: &Phase<F>| super::rhs(model, &y.at(base, x)?, ctx),
        norm,
        Point {
            x: Second::zero(),
            state: Phase::from_state(base),
        },
        duration,
        AdaptiveOptions {
            initial_step: initial,
            min_step,
            max_step,
            max_steps: u32::MAX,
            max_rejections: 50,
        },
    )
    .map_err(failure)?;
    Ok(move || {
        let before = solver.diagnostics().rejected;
        let Some(step) = solver.advance().map_err(failure)? else {
            return Ok(None);
        };
        let dense = Dop853Step {
            state_start: step.start().state.at(base, step.start().x)?,
            state_end: step.end().state.at(base, step.end().x)?,
            deriv_start: *step.start_derivative(),
            deriv_end: *step.end_derivative(),
            h_used: (step.end().x - step.start().x).value(),
        };
        let next = solver.next_step().ok_or(Error::StepControlFailed {
            reason: "missing next step",
        })? * duration.signum();
        Ok(Some((
            dense,
            next,
            (solver.diagnostics().rejected - before) as u32,
        )))
    })
}

pub(super) fn interval<M, Ctx, S, C, F>(
    method: AdaptiveMethod,
    model: &M,
    state: DynamicsState<S, C, F>,
    dt: Second,
    tol: IntegratorTolerances,
    ctx: &Ctx,
) -> Result<DynamicsState<S, C, F>, Error>
where
    M: AccelerationModel<Ctx, S, C, F>,
    S: tempoch::ContinuousScale,
    C: ReferenceCenter,
    F: ReferenceFrame,
{
    let mut advance = session(
        Settings(method, tol, Second::new(1e-6), Second::new(86400.)),
        model,
        &state,
        ctx,
        InitialStep::Estimate,
        dt,
    )?;
    let mut result = state.clone();
    while let Some((step, _, _)) = advance()? {
        result = step.state_end;
    }
    Ok(result)
}
pub(super) fn validate_tolerances(tol: IntegratorTolerances) -> Result<(), Error> {
    if !tol.rel.value().is_finite() || tol.rel.value() <= 0.0 {
        return Err(Error::InvalidTolerance {
            context: "relative tolerance must be finite and positive",
        });
    }
    for abs_tol in tol.abs_pos {
        if !abs_tol.value().is_finite() || abs_tol.value() <= 0.0 {
            return Err(Error::InvalidTolerance {
                context: "absolute position tolerance must be finite and positive",
            });
        }
    }
    for abs_tol in tol.abs_vel {
        if !abs_tol.value().is_finite() || abs_tol.value() <= 0.0 {
            return Err(Error::InvalidTolerance {
                context: "absolute velocity tolerance must be finite and positive",
            });
        }
    }
    Ok(())
}

pub(super) fn validate_step_bounds(h_min: Second, h_max: Second) -> Result<(), Error> {
    if !h_min.is_finite() || h_min <= Second::zero() {
        return Err(Error::InvalidParameter {
            reason: "h_min must be finite and positive",
        });
    }
    if !h_max.is_finite() || h_max <= Second::zero() {
        return Err(Error::InvalidParameter {
            reason: "h_max must be finite and positive",
        });
    }
    if h_min > h_max {
        return Err(Error::InvalidParameter {
            reason: "h_min must not exceed h_max",
        });
    }
    Ok(())
}
