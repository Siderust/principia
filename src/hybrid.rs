// SPDX-License-Identifier: AGPL-3.0-only
//! Local linear transport in Cartesian [km, km/s, kg] order. Independent
//! unit-variance sources are columns of a square root L. Each column may
//! affect multiple components, representing correlations. Transport L first,
//! then form LLᵀ, which is PSD up to dot-product roundoff. No process noise
//! inside a burn. Use one map per smooth arc or event, relinearized at the
//! specified nominal state. The 6D orbital STM omits the mass column.
//! Public accessors split the 7D maps into frame-tagged orbital blocks
//! ([StateTransitionMatrix], [StateCovariance]) and unit-typed mass blocks.
//!
//! For an autonomous reset R on a moving plane g=0, saltation is
//! DR + (f⁺ − DR f⁻) gₓ / (gₜ + gₓ f⁻). See Kong et al.,
//! [Saltation Matrices](https://arxiv.org/abs/2306.06862).
//! Only isolated transverse crossings and fixed inertial commands are
//! supported. Switches, feedback steering and coincident events require
//! their own derivatives. Never apply the scheduled map to a triggered burn.
use crate::Epoch as Time;
use crate::{
    covariance::StateCovariance,
    finite_thrust::Output,
    impulse,
    mass::{Derivative, Exhaust, Kg, MassiveState},
    state::Velocity,
    variational::StateTransitionMatrix,
    PrincipiaError as Error,
};
use affn::{
    cartesian::{Direction, Displacement, Vector},
    centers::ReferenceCenter,
    frames::ReferenceFrame,
};
#[cfg(not(any(feature = "std", test)))]
use qtty::Real;
use qtty::{
    unit::{Kilogram, Kilometer, Ratios},
    KmPerSecond, KmPerSeconds, Per, Prod, Quantity, Second,
};
use tempoch::ContinuousScale;
type Matrix = [[f64; 7]; 7];
const INVALID: Error = Error::InvalidParameter {
    reason: "invalid or nondifferentiable maneuver linearization",
};

/// One simultaneous perturbation of position, velocity and mass.
#[derive(Clone, Copy, Debug)]
pub struct Column<F: ReferenceFrame> {
    /// Position perturbation in km.
    pub position: Displacement<F, Kilometer>,
    /// Velocity perturbation in km/s.
    pub velocity: Velocity<F>,
    /// Total mass perturbation in kg.
    pub mass: Kg,
}
impl<F: ReferenceFrame> Column<F> {
    fn components(&self) -> [f64; 7] {
        let [x, y, z] = self.position.as_array().map(Quantity::value);
        let [u, v, w] = self.velocity.as_array().map(Quantity::value);
        [x, y, z, u, v, w, self.mass.value()]
    }
    fn checked([x, y, z, u, v, w, m]: [f64; 7]) -> Result<Self, Error> {
        let out = Self {
            position: Displacement::new(x, y, z),
            velocity: Velocity::new(u, v, w),
            mass: Kg::new(m),
        };
        if !out.position.is_finite() || !out.velocity.is_finite() || !out.mass.is_finite() {
            return Err(INVALID);
        }
        Ok(out)
    }
}
/// Unit-normal plane crossing at the supplied nominal event. The derivative
/// samples must be one-sided limits at that same event in the same frame.
pub struct Crossing<'a, F: ReferenceFrame> {
    /// Positive direction of the guard.
    pub normal: Direction<F>,
    /// Signed speed along the normal.
    pub plane_speed: KmPerSeconds,
    /// Reject normal approach speeds at or below this positive threshold.
    pub grazing_limit: KmPerSeconds,
    /// Pre-event vector field.
    pub before: &'a Derivative<F>,
    /// Post-event vector field.
    pub after: &'a Derivative<F>,
}
/// Target sensitivities to source mass: the Jacobian's mass column.
#[derive(Clone, Copy, Debug)]
pub struct MassPartials<F: ReferenceFrame> {
    /// ∂r/∂m in km/kg.
    pub position: Vector<F, Per<Kilometer, Kilogram>>,
    /// ∂v/∂m in (km/s)/kg.
    pub velocity: Vector<F, Per<KmPerSecond, Kilogram>>,
    /// ∂m/∂m, dimensionless.
    pub mass: Ratios,
}
/// Target-mass sensitivities to source position and velocity: the
/// Jacobian's mass row, nonzero only through a mass-changing crossing.
#[derive(Clone, Copy, Debug)]
pub struct MassGradient<F: ReferenceFrame> {
    /// ∂m/∂r in kg/km.
    pub position: Vector<F, Per<Kilogram, Kilometer>>,
    /// ∂m/∂v in kg/(km/s).
    pub velocity: Vector<F, Per<Kilogram, KmPerSecond>>,
}
/// Mass rows of a target covariance.
#[derive(Clone, Copy, Debug)]
pub struct MassCovariance<F: ReferenceFrame> {
    /// cov(r, m) in km kg.
    pub position: Vector<F, Prod<Kilometer, Kilogram>>,
    /// cov(v, m) in (km/s) kg.
    pub velocity: Vector<F, Prod<KmPerSecond, Kilogram>>,
    /// var(m) in kg².
    pub variance: Quantity<Prod<Kilogram, Kilogram>>,
}
fn orbital(m: &Matrix) -> [[f64; 6]; 6] {
    core::array::from_fn(|i| core::array::from_fn(|j| m[i][j]))
}
fn triple<U: qtty::Unit, F: ReferenceFrame>(x: impl Fn(usize) -> f64) -> Vector<F, U> {
    Vector::new(x(0), x(1), x(2))
}
fn flow<F: ReferenceFrame>(d: &Derivative<F>) -> [f64; 7] {
    let [x, y, z] = d.motion.vel.as_array().map(Quantity::value);
    let [u, v, w] = d.motion.acc.as_array().map(Quantity::value);
    [x, y, z, u, v, w, d.rate.value()]
}
fn product(a: &Matrix, x: [f64; 7]) -> [f64; 7] {
    a.map(|row| row.into_iter().zip(x).map(|(a, b)| a * b).sum())
}
fn identity() -> Matrix {
    core::array::from_fn(|i| core::array::from_fn(|j| f64::from(i == j)))
}

/// Linear map bound to a nominal source, target epoch and mechanical frame.
pub struct Transition<'a, S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> {
    source: &'a MassiveState<S, C, F>,
    end: Time<S>,
    matrix: Matrix,
    injection: Option<[[f64; 3]; 7]>,
}
impl<'a, S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> Transition<'a, S, C, F> {
    /// Source state defining the center, epoch and linearization point.
    pub fn source(&self) -> &MassiveState<S, C, F> {
        self.source
    }
    /// Target epoch, equal to the source epoch for a reset.
    pub fn end(&self) -> Time<S> {
        self.end
    }
    /// Fixed inertial force and constant signed flow in free space over a positive
    /// duration. Reject dry endpoints. With z = ṁ Δt / m₀ the position mass
    /// partial is −F (Δt/m₀)² (z−ln(1+z))/z², including the zero-flow limit.
    pub fn burn(
        source: &'a MassiveState<S, C, F>,
        output: Output<F>,
        dt: Second,
    ) -> Result<Self, Error> {
        if !dt.is_finite() || dt <= Second::zero() || !source.motion.is_finite() {
            return Err(INVALID);
        }
        let out = Output::off().combine(output)?;
        let end_mass = source.mass.advance(out.rate, dt)?;
        if end_mass.dry() == Some(end_mass.total()) {
            return Err(INVALID);
        }
        let m = source.mass.total();
        let z = (out.rate * dt / m).value();
        // Integral of u/(1+zu) from 0 to 1. The series avoids cancellation
        // near zero. At |z| < 0.01 the omitted term is below 1.1e-17.
        let kernel = if z.abs() < 0.01 {
            (0..8)
                .rev()
                .fold(0., |acc, k| 1. / f64::from(k + 2) - z * acc)
        } else {
            (z - (1. + z).ln()) / (z * z)
        };
        let mut matrix = identity();
        let acceleration = source
            .mass
            .acceleration(out.force, crate::state::Acceleration::new(0., 0., 0.))?;
        for (i, &a) in acceleration.as_array().iter().enumerate() {
            matrix[i][i + 3] = dt.value();
            matrix[i][6] = -(a * dt * dt / m).value() * kernel;
            matrix[i + 3][6] = -(a * dt / end_mass.total()).value();
        }
        Self::checked(
            source,
            crate::epoch::shift(source.motion.epoch, dt)?,
            matrix,
            None,
        )
    }
    /// Impulse with optional rocket law. None for the crossing means prescribed
    /// time. With fuel use, zero delta-v has no unique execution derivative.
    /// The injection maps additive velocity errors (km/s) to all seven outputs.
    pub fn reset(
        source: &'a MassiveState<S, C, F>,
        delta: Velocity<F>,
        burn: Option<Exhaust>,
        crossing: Option<Crossing<'_, F>>,
    ) -> Result<Self, Error> {
        let post = impulse::apply(source, delta, burn)?;
        let mut matrix = identity();
        let mut injection = [[0.; 3]; 7];
        for i in 0..3 {
            injection[i + 3][i] = 1.;
        }
        if let Some(engine) = burn {
            let speed = delta.magnitude();
            if speed == KmPerSeconds::zero() || post.mass.dry() == Some(post.mass.total()) {
                return Err(INVALID);
            }
            matrix[6][6] = (post.mass.total() / source.mass.total()).value();
            let exhaust = engine.speed().to::<qtty::KmPerSecond>();
            injection[6] = delta
                .as_array()
                .map(|x| -(post.mass.total() / exhaust * (x / speed)).value());
        }
        if let Some(c) = crossing {
            let n = c.normal.as_array();
            let incoming = flow(c.before);
            let outgoing = flow(c.after);
            // Approach speed gₜ + gₓ f⁻ along the unit normal.
            let approach = n
                .iter()
                .zip(c.before.motion.vel.as_array())
                .map(|(&a, &v)| v * a)
                .sum::<KmPerSeconds>()
                - c.plane_speed;
            if !approach.is_finite()
                || !c.grazing_limit.is_finite()
                || c.grazing_limit <= KmPerSeconds::zero()
                || approach.abs() <= c.grazing_limit
                || c.before.motion.vel.as_array() != source.motion.velocity.as_array()
                || c.after.motion.vel.as_array() != post.motion.velocity.as_array()
            {
                return Err(INVALID);
            }
            let denom = approach.value();
            let mapped = product(&matrix, incoming);
            for (i, row) in matrix.iter_mut().enumerate() {
                for (element, normal) in row.iter_mut().zip(n) {
                    *element += (outgoing[i] - mapped[i]) * normal / denom;
                }
            }
        }
        Self::checked(source, source.motion.epoch, matrix, Some(injection))
    }
    fn checked(
        source: &'a MassiveState<S, C, F>,
        end: Time<S>,
        matrix: Matrix,
        injection: Option<[[f64; 3]; 7]>,
    ) -> Result<Self, Error> {
        if matrix
            .iter()
            .flatten()
            .chain(injection.iter().flatten().flatten())
            .any(|x| !x.is_finite())
            || !(end - source.motion.epoch).is_finite()
        {
            return Err(INVALID);
        }
        Ok(Self {
            source,
            end,
            matrix,
            injection,
        })
    }
    /// Orbital 6×6 block in frame `F`, km and km/s order.
    pub fn orbital(&self) -> StateTransitionMatrix<F> {
        StateTransitionMatrix::from_array(orbital(&self.matrix))
    }
    /// Target sensitivities to source mass.
    pub fn mass_partials(&self) -> MassPartials<F> {
        let m = &self.matrix;
        MassPartials {
            position: triple(|i| m[i][6]),
            velocity: triple(|i| m[i + 3][6]),
            mass: Ratios::new(m[6][6]),
        }
    }
    /// Target-mass sensitivities to source position and velocity.
    pub fn mass_gradient(&self) -> MassGradient<F> {
        let m = &self.matrix;
        MassGradient {
            position: triple(|j| m[6][j]),
            velocity: triple(|j| m[6][j + 3]),
        }
    }
    /// Map one source factor into target coordinates.
    pub fn apply(&self, x: &Column<F>) -> Result<Column<F>, Error> {
        Column::checked(product(&self.matrix, x.components()))
    }
    /// One independent execution source. Components of this column can be
    /// correlated. Finite-burn command noise is unsupported.
    pub fn inject(&self, noise: Velocity<F>) -> Result<Column<F>, Error> {
        let v = noise.as_array().map(Quantity::value);
        Column::checked(
            self.injection
                .ok_or(INVALID)?
                .map(|row| row.into_iter().zip(v).map(|(a, b)| a * b).sum()),
        )
    }
    /// Form the target covariance in squared and cross units of the Jacobian
    /// rows. State and execution factors are mutually independent. Compute one
    /// triangle and mirror exactly. Retain the map for frame and epoch context.
    pub fn covariance(
        &self,
        state: &[Column<F>],
        execution: &[Velocity<F>],
    ) -> Result<Covariance<'a, S, C, F>, Error> {
        let mut p = [[0.; 7]; 7];
        for factor in state
            .iter()
            .map(|x| self.apply(x))
            .chain(execution.iter().map(|&x| self.inject(x)))
        {
            let v = factor?.components();
            for i in 0..7 {
                for j in 0..=i {
                    p[i][j] += v[i] * v[j];
                    if !p[i][j].is_finite() {
                        return Err(INVALID);
                    }
                    p[j][i] = p[i][j];
                }
            }
        }
        Ok(Covariance {
            source: self.source,
            epoch: self.end,
            entries: p,
        })
    }
}

/// Target covariance retaining its nominal source, center and target epoch.
pub struct Covariance<'a, S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> {
    source: &'a MassiveState<S, C, F>,
    epoch: Time<S>,
    entries: Matrix,
}
impl<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> Covariance<'_, S, C, F> {
    /// Nominal source of this linearization.
    pub fn source(&self) -> &MassiveState<S, C, F> {
        self.source
    }
    /// Epoch at which these statistics apply.
    pub fn epoch(&self) -> Time<S> {
        self.epoch
    }
    /// Orbital 6×6 block in frame `F`, km and km/s order. Symmetric and
    /// PSD up to roundoff by construction from transported factors.
    pub fn orbital(&self) -> StateCovariance<F> {
        StateCovariance::from_row_major(orbital(&self.entries))
    }
    /// Mass row: cross-covariances with position and velocity, and variance.
    pub fn mass(&self) -> MassCovariance<F> {
        let p = &self.entries;
        MassCovariance {
            position: triple(|i| p[6][i]),
            velocity: triple(|i| p[6][i + 3]),
            variance: Quantity::new(p[6][6]),
        }
    }
}
