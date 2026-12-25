// SPDX-License-Identifier: AGPL-3.0-only
//! Euler dynamics about the center of mass for a rigid body of fixed inertia.
//! In body coordinates, I ω' = τ − ω × (I ω). The scalar-first Hamilton
//! quaternion maps body to inertial components and q' = q ⊗ (0,ω)/2.
//! The stage RHS uses unprojected quaternion components for q' and normalized
//! rotations for torque evaluation. Reject squared norm drift above 1e-6 at
//! each accepted endpoint, then project to unit length. This guard does not
//! bound phase error. Check convergence by halving the step. No moving mass,
//! fuel depletion, wheel momentum or automatic inertia updates.
//! See Schaub & Junkins, *Analytical Mechanics of Space Systems*, rigid-body dynamics.
use crate::Epoch as Time;
use crate::{
    attitude::{AngularAcceleration, Rate, State},
    frames::InertialFrame,
    integrators::adapter::fixed,
    surface::Torque,
    PrincipiaError as Error,
};
use affn::{frames::ReferenceFrame, transform::BasisChange, UnitQuaternion};
use core::marker::PhantomData;
use qtty::{
    unit::{Kilogram, Meter},
    Prod, Quantity, Second,
};
use sinum::ode::{Linear, OdeState};
use tempoch::ContinuousScale;

/// Tensor entry in kg m².
pub type Moment = Quantity<Prod<Kilogram, Prod<Meter, Meter>>>;
type Matrix = [[f64; 3]; 3];
/// Symmetric inertia and inverse about the center of mass, in body axes B.
#[derive(Clone, Copy, Debug)]
pub struct Inertia<B: ReferenceFrame> {
    tensor: Matrix,
    inverse: Matrix,
    body: PhantomData<B>,
}
const INVALID: Error = Error::InvalidParameter {
    reason: "nonphysical or ill-conditioned body inertia",
};
fn adjugate([[a, b, c], [_, d, e], [_, _, f]]: Matrix) -> Matrix {
    let x = c * e - b * f;
    let y = b * e - c * d;
    let z = b * c - a * e;
    [
        [d * f - e * e, x, y],
        [x, a * f - c * c, z],
        [y, z, a * d - b * b],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
impl<B: ReferenceFrame> Inertia<B> {
    /// Require exact symmetry, positive definiteness and physical principal moments.
    /// Scale by the largest entry before checking minors. Require normalized
    /// determinant above 64 machine epsilons. The principal triangle condition
    /// is equivalent to positive semidefinite tr(I)/2 1 − I (the second moment).
    /// Allow 64 epsilons of rounding in its normalized principal minors.
    pub fn new(entries: [[Moment; 3]; 3]) -> Result<Self, Error> {
        let tensor = entries.map(|r| r.map(Quantity::value));
        let scale = tensor.iter().flatten().map(|x| x.abs()).fold(0., f64::max);
        if scale == 0.
            || !Linear::is_finite(&tensor)
            || (0..3).any(|i| (0..i).any(|j| tensor[i][j] != tensor[j][i]))
        {
            return Err(INVALID);
        }
        let m = tensor.map(|r| r.map(|x| x / scale));
        let adj = adjugate(m);
        let det = dot(m[0], adj[0]);
        let eps = 64. * f64::EPSILON;
        if m[0][0] <= 0. || adj[2][2] <= 0. || det <= eps {
            return Err(INVALID);
        }
        let half = (m[0][0] + m[1][1] + m[2][2]) / 2.;
        let second = core::array::from_fn(|i| {
            core::array::from_fn(|j| if i == j { half - m[i][j] } else { -m[i][j] })
        });
        let minors = adjugate(second);
        if (0..3).any(|i| second[i][i] < -eps || minors[i][i] < -eps)
            || dot(second[0], minors[0]) < -eps
        {
            return Err(INVALID);
        }
        let inverse = adj.map(|r| r.map(|x| x / det / scale));
        if !Linear::is_finite(&inverse) {
            return Err(INVALID);
        }
        Ok(Self {
            tensor,
            inverse,
            body: PhantomData,
        })
    }
    /// Construct a tensor in principal axes.
    pub fn principal(m: [Moment; 3]) -> Result<Self, Error> {
        Self::new(core::array::from_fn(|i| {
            core::array::from_fn(|j| if i == j { m[i] } else { Moment::zero() })
        }))
    }
    /// Tensor in body axes, row major.
    pub fn entries(&self) -> [[Moment; 3]; 3] {
        self.tensor.map(|r| r.map(Moment::new))
    }
    /// Evaluate Euler's equation with body torque in N m and rate in rad/s.
    pub fn acceleration(
        &self,
        rate: Rate<B>,
        torque: Torque<B>,
    ) -> Result<AngularAcceleration<B>, Error> {
        // SI kernel. Angular radians are dimensionless in the momentum balance.
        let w = rate.as_array().map(Quantity::value);
        let [x, y, z] = w;
        let [a, b, c] = self.tensor.map(|row| dot(row, w));
        let [u, v, t] = torque.as_array().map(Quantity::value);
        let rhs = [
            u - (y * c - z * b),
            v - (z * a - x * c),
            t - (x * b - y * a),
        ];
        let acc =
            AngularAcceleration::from_array(self.inverse.map(|row| Quantity::new(dot(row, rhs))));
        if !acc.is_finite() {
            return Err(Error::NonFiniteValue {
                context: "Euler acceleration",
            });
        }
        Ok(acc)
    }
}

// Local integration coordinates [Hamilton q, body rad/s]. The body marker
// stays attached across all stages. Time is the Sinum elapsed-second step.
pub(crate) struct Spin<B>([f64; 7], PhantomData<B>);
impl<B> OdeState<Second> for Spin<B> {
    type Derivative = [f64; 7];
    type Increment = [f64; 7];
    fn increment(d: &[f64; 7], h: Second) -> [f64; 7] {
        d.scaled(h.value())
    }
    fn shifted(&self, d: &[f64; 7]) -> Self {
        Self(self.0.plus(d), PhantomData)
    }
    fn difference(&self, b: &Self) -> [f64; 7] {
        self.0.plus(&b.0.scaled(-1.))
    }
    fn is_finite(&self) -> bool {
        Linear::is_finite(&self.0)
    }
}
const BAD_Q: Error = Error::DegenerateGeometry {
    reason: "invalid quaternion or excessive drift, reduce the step",
};
impl<B: ReferenceFrame> Spin<B> {
    pub(crate) fn new<F: InertialFrame, S: ContinuousScale>(
        s: &State<B, F, S>,
    ) -> Result<Self, Error> {
        let [w, x, y, z] = s
            .basis()
            .rotation()
            .to_quaternion()
            .map_err(|_| BAD_Q)?
            .components();
        let [a, b, c] = s
            .rate()
            .ok_or(Error::InvalidParameter {
                reason: "body rate required",
            })?
            .as_array()
            .map(Quantity::value);
        Ok(Self([w, x, y, z, a, b, c], PhantomData))
    }
    fn rate(&self) -> Rate<B> {
        Rate::new(self.0[4], self.0[5], self.0[6])
    }
    pub(crate) fn sample<F: InertialFrame, S: ContinuousScale>(
        &self,
        t: Time<S>,
        endpoint: bool,
    ) -> Result<State<B, F, S>, Error> {
        let [w, x, y, z, ..] = self.0;
        if endpoint && (w * w + x * x + y * y + z * z - 1.).abs() > 1e-6 {
            return Err(BAD_Q);
        }
        let q = UnitQuaternion::try_from_components([w, x, y, z]).map_err(|_| BAD_Q)?;
        State::new(
            t,
            BasisChange::new(q.to_rotation()),
            Some(self.rate()),
            None,
        )
    }
    pub(crate) fn rhs(&self, inertia: &Inertia<B>, torque: Torque<B>) -> Result<[f64; 7], Error> {
        let [w, x, y, z, a, b, c] = self.0;
        let [p, q, r] = inertia
            .acceleration(self.rate(), torque)?
            .as_array()
            .map(Quantity::value);
        Ok([
            -(x * a + y * b + z * c) / 2.,
            (w * a + y * c - z * b) / 2.,
            (w * b + z * a - x * c) / 2.,
            (w * c + x * b - y * a) / 2.,
            p,
            q,
            r,
        ])
    }
}
/// Advance one signed RK4 step. Combine compatible torque models in the
/// callback at each stage. The returned acceleration is unavailable until
/// the caller evaluates the endpoint torque.
pub fn step<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    s: &State<B, F, S>,
    inertia: &Inertia<B>,
    h: Second,
    mut torque: impl FnMut(&State<B, F, S>) -> Result<Torque<B>, Error>,
) -> Result<State<B, F, S>, Error> {
    let end = fixed(Spin::new(s)?, h, |dt, y| {
        y.rhs(
            inertia,
            torque(&y.sample(crate::epoch::shift(s.epoch(), dt)?, false)?)?,
        )
    })?;
    end.sample(crate::epoch::shift(s.epoch(), h)?, true)
}
