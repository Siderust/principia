// SPDX-License-Identifier: AGPL-3.0-only
use principia::{
    propagate_stm_with,
    state::{Position, Velocity},
    DynamicsState, Epoch, PrincipiaError, StateTransitionMatrix, TwoBody, VariationalConfig,
};
use qtty::{GravitationalParameter, Second};
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
pub(crate) struct Space;
impl affn::frames::ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}
type Sample = (DynamicsState<TT, (), Space>, StateTransitionMatrix<Space>);

pub(crate) fn orbit(dt: Second) -> Result<Sample, PrincipiaError> {
    let model = TwoBody::try_new(GravitationalParameter::new(398_600.441_8))?;
    let initial = DynamicsState::try_new(
        Epoch::<TT>::from_raw_j2000_seconds(Second::zero()).map_err(|_| {
            PrincipiaError::NonFiniteValue {
                context: "TT origin",
            }
        })?,
        Position::new(7000., 0., 0.),
        Velocity::new(0., 7.546_053_290_107_542, 0.),
    )?;
    propagate_stm_with(
        &model,
        initial,
        dt,
        &(),
        &VariationalConfig::try_new(Second::new(5.))?,
    )
}
