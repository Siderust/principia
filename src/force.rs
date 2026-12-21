// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Applied forces shared by translational and rotational models.
use crate::PrincipiaError;
use affn::{
    cartesian::{Direction, Vector},
    frames::ReferenceFrame,
};
use qtty::{force::Newtons, unit::Newton};

/// Force in newtons expressed in frame F.
pub type Force<F> = Vector<F, Newton>;

/// Resolve a finite signed force along a unit direction in the same frame.
/// A negative value points away from the supplied direction.
pub fn along<F: ReferenceFrame>(
    axis: Direction<F>,
    magnitude: Newtons,
) -> Result<Force<F>, PrincipiaError> {
    let force = Force::from_array(axis.as_array().map(|component| magnitude * component));
    if !force.is_finite() {
        return Err(PrincipiaError::NonFiniteValue {
            context: "directed force",
        });
    }
    Ok(force)
}
