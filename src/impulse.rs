// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Forward impulsive resets. An inverse requires a known pre-event burn
//! and fuel history. Negating delta-v still consumes fuel here.
//! For a single ideal burn, m_after = m_before exp(−|Δv| / (g₀ Isp)).
//!
//! ```compile_fail
//! use principia::{impulse::apply, mass::MassiveState, state::Velocity,RTN,VNC};
//! fn wrong(s:&MassiveState<tempoch::TT,(),RTN>,v:Velocity<VNC>){apply(s,v,None).unwrap();}
//! ```
use crate::{
    mass::{Exhaust, Kg, Mass, MassiveState},
    state::Velocity,
    PrincipiaError,
};
use affn::{centers::ReferenceCenter, frames::ReferenceFrame};
#[cfg(not(feature = "std"))]
use qtty::Real;
use tempoch::ContinuousScale;

/// Produce a new post-event state at the same epoch and position.
/// The input velocity and increment use the same axes and km/s.
/// None explicitly selects a kinematic increment at constant mass.
pub fn apply<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame>(
    before: &MassiveState<S, C, F>,
    delta: Velocity<F>,
    burn: Option<Exhaust>,
) -> Result<MassiveState<S, C, F>, PrincipiaError> {
    let mut motion = before.motion.clone();
    motion.velocity = before.motion.velocity + delta;
    if !motion.is_finite() {
        return Err(PrincipiaError::NonFiniteValue {
            context: "impulsive state",
        });
    }
    let mass = match burn {
        None => before.mass,
        Some(engine) => {
            // A small burn may round the mass ratio to one. Even then a dry
            // vehicle cannot execute a nonzero propulsive increment.
            if before.mass.dry() == Some(before.mass.total())
                && delta.as_array().iter().any(|v| v.value() != 0.)
            {
                return Err(PrincipiaError::InvalidParameter {
                    reason: "no propellant for impulse",
                });
            }
            let dv = delta.magnitude().value();
            let ratio = (-dv * 1000. / engine.speed().value()).exp();
            Mass::new(
                Kg::new(before.mass.total().value() * ratio),
                before.mass.dry(),
            )?
        }
    };
    Ok(MassiveState { motion, mass })
}
