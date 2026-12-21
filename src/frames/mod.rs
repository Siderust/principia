// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

//! Local trajectory frames.
//!
//! ## Scientific scope
//!
//! Provides the state-dependent local frames commonly used in orbit
//! mechanics:
//!
//! * [`RTN`] — radial / transverse / normal.
//! * [`VNC`] — velocity / normal / co-normal.
//! * [`LVLH`] — local-vertical / local-horizontal.
//!
//! ## Technical scope
//!
//! [`LocalTrajectoryFrame<Inertial, Local>`] stores the inertial-to-local
//! direction-cosine matrix for a specific Cartesian state. Constructors are
//! generic over the propagated continuous time scale, reference center, and
//! inertial frame.
//!
//! ## References
//!
//! * Vallado, *Fundamentals of Astrodynamics and Applications*, §3.3.

use affn::transform::BasisChange;

use affn::cartesian::{Direction, Displacement};
use affn::centers::ReferenceCenter;
use affn::frames::ReferenceFrame;
use affn::matrix3::FrameMatrix3;
use affn::ops::Rotation3;
use qtty::unit::Kilometer;
#[cfg(not(any(feature = "std", test)))]
use qtty::Real;
use qtty::{KmPerSecond, Quantity};
use tempoch::ContinuousScale;

use crate::error::PrincipiaError;
use crate::state::DynamicsState;

const POS_THRESHOLD_KM: f64 = 1e-9;
const VEL_THRESHOLD_KM_S: f64 = 1e-9;

/// Radial / transverse / normal local trajectory frame marker.
#[derive(Debug, Clone, Copy)]
pub struct RTN;
impl ReferenceFrame for RTN {
    fn frame_name() -> &'static str {
        "RTN"
    }
}

/// Velocity / normal / co-normal local trajectory frame marker.
#[derive(Debug, Clone, Copy)]
pub struct VNC;
impl ReferenceFrame for VNC {
    fn frame_name() -> &'static str {
        "VNC"
    }
}

/// Local-vertical / local-horizontal local trajectory frame marker.
#[derive(Debug, Clone, Copy)]
pub struct LVLH;
impl ReferenceFrame for LVLH {
    fn frame_name() -> &'static str {
        "LVLH"
    }
}

/// Materialized inertial-to-local direction-cosine matrix.
#[derive(Debug, Clone, Copy)]
pub struct LocalTrajectoryFrame<Inertial, Local>
where
    Inertial: ReferenceFrame,
    Local: ReferenceFrame,
{
    basis: BasisChange<Inertial, Local>,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct LocalTrajectoryFrameSerde {
    dcm: [[f64; 3]; 3],
}

#[cfg(feature = "serde")]
impl<Inertial, Local> serde::Serialize for LocalTrajectoryFrame<Inertial, Local>
where
    Inertial: ReferenceFrame,
    Local: ReferenceFrame,
{
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        LocalTrajectoryFrameSerde {
            dcm: *self.basis.rotation().as_matrix(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, Inertial, Local> serde::Deserialize<'de> for LocalTrajectoryFrame<Inertial, Local>
where
    Inertial: ReferenceFrame,
    Local: ReferenceFrame,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let helper = LocalTrajectoryFrameSerde::deserialize(deserializer)?;
        Self::from_dcm(FrameMatrix3::from_array(helper.dcm)).map_err(serde::de::Error::custom)
    }
}

impl<Inertial, Local> LocalTrajectoryFrame<Inertial, Local>
where
    Inertial: ReferenceFrame,
    Local: ReferenceFrame,
{
    /// Construct from an inertial-to-local direction-cosine matrix.
    #[inline]
    pub fn from_dcm(dcm: FrameMatrix3<Inertial>) -> Result<Self, PrincipiaError> {
        let rotation = Rotation3::try_from_matrix(*dcm.as_array()).map_err(|_| {
            PrincipiaError::DegenerateGeometry {
                reason: "local axes must form a finite right-handed orthonormal basis",
            }
        })?;
        Ok(Self {
            basis: BasisChange::new(rotation),
        })
    }

    /// Passive coordinate map for free vectors, without transport terms.
    pub fn basis(&self) -> BasisChange<Inertial, Local> {
        self.basis
    }

    /// Return the inertial-to-local direction-cosine matrix.
    #[inline]
    pub fn dcm(&self) -> FrameMatrix3<Inertial> {
        FrameMatrix3::from_array(*self.rotation().as_matrix())
    }

    /// Return the inertial-to-local rotation.
    #[inline]
    pub fn rotation(&self) -> Rotation3 {
        self.basis.rotation()
    }

    /// Return the local-to-inertial rotation.
    #[inline]
    pub fn rotation_inverse(&self) -> Rotation3 {
        self.rotation().transpose()
    }

    /// Rotate an inertial displacement into the local frame.
    #[inline]
    pub fn to_local(
        &self,
        v: Displacement<Inertial, Kilometer>,
    ) -> Result<Displacement<Local, Kilometer>, affn::NumericalError> {
        self.basis.apply_vector(v)
    }

    /// Rotate a local displacement back into the inertial frame.
    #[inline]
    pub fn to_inertial(
        &self,
        v: Displacement<Local, Kilometer>,
    ) -> Result<Displacement<Inertial, Kilometer>, affn::NumericalError> {
        self.basis.inverse().apply_vector(v)
    }
}

fn checked_position_direction<S, C, Inertial>(
    state: &DynamicsState<S, C, Inertial>,
) -> Result<Direction<Inertial>, PrincipiaError>
where
    S: ContinuousScale,
    C: ReferenceCenter,
    Inertial: ReferenceFrame,
{
    let threshold = Quantity::<Kilometer>::new(POS_THRESHOLD_KM);
    if state.position.distance() <= threshold {
        return Err(PrincipiaError::DegenerateGeometry {
            reason: "zero position magnitude in local frame construction",
        });
    }
    state
        .position
        .direction()
        .map_err(|_| PrincipiaError::DegenerateGeometry {
            reason: "zero position magnitude in local frame construction",
        })
}

fn checked_velocity_direction<S, C, Inertial>(
    state: &DynamicsState<S, C, Inertial>,
) -> Result<Direction<Inertial>, PrincipiaError>
where
    S: ContinuousScale,
    C: ReferenceCenter,
    Inertial: ReferenceFrame,
{
    let threshold = Quantity::<KmPerSecond>::new(VEL_THRESHOLD_KM_S);
    if state.velocity.magnitude() <= threshold {
        return Err(PrincipiaError::DegenerateGeometry {
            reason: "zero velocity magnitude in local frame construction",
        });
    }
    Direction::new(
        state.velocity.x().value(),
        state.velocity.y().value(),
        state.velocity.z().value(),
    )
    .map_err(|_| PrincipiaError::DegenerateGeometry {
        reason: "zero velocity magnitude in local frame construction",
    })
}

impl<Inertial> LocalTrajectoryFrame<Inertial, RTN>
where
    Inertial: ReferenceFrame,
{
    /// Build the RTN frame from a Cartesian dynamics state.
    pub fn try_from_state<S, C>(
        state: &DynamicsState<S, C, Inertial>,
    ) -> Result<Self, PrincipiaError>
    where
        S: ContinuousScale,
        C: ReferenceCenter,
    {
        let r_hat = checked_position_direction(state)?;
        let v_hat = checked_velocity_direction(state)?;
        let n_hat = r_hat
            .cross(&v_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in RTN frame construction",
            })?;
        let t_hat = n_hat
            .cross(&r_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in RTN frame construction",
            })?;
        Self::from_dcm(FrameMatrix3::from_array([
            r_hat.as_array(),
            t_hat.as_array(),
            n_hat.as_array(),
        ]))
    }
}

impl<Inertial> LocalTrajectoryFrame<Inertial, VNC>
where
    Inertial: ReferenceFrame,
{
    /// Build the VNC frame from a Cartesian dynamics state.
    pub fn try_from_state<S, C>(
        state: &DynamicsState<S, C, Inertial>,
    ) -> Result<Self, PrincipiaError>
    where
        S: ContinuousScale,
        C: ReferenceCenter,
    {
        let v_hat = checked_velocity_direction(state)?;
        let r_hat = checked_position_direction(state)?;
        let n_hat = r_hat
            .cross(&v_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in VNC frame construction",
            })?;
        let c_hat = v_hat
            .cross(&n_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in VNC frame construction",
            })?;
        Self::from_dcm(FrameMatrix3::from_array([
            v_hat.as_array(),
            n_hat.as_array(),
            c_hat.as_array(),
        ]))
    }
}

impl<Inertial> LocalTrajectoryFrame<Inertial, LVLH>
where
    Inertial: ReferenceFrame,
{
    /// Build the LVLH frame from a Cartesian dynamics state.
    pub fn try_from_state<S, C>(
        state: &DynamicsState<S, C, Inertial>,
    ) -> Result<Self, PrincipiaError>
    where
        S: ContinuousScale,
        C: ReferenceCenter,
    {
        let r_hat = checked_position_direction(state)?;
        let v_hat = checked_velocity_direction(state)?;
        let z_hat = -r_hat;
        let x_hat = r_hat
            .cross(&v_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in LVLH frame construction",
            })?
            .cross(&z_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in LVLH frame construction",
            })?;
        let y_hat = z_hat
            .cross(&x_hat)
            .ok_or(PrincipiaError::DegenerateGeometry {
                reason: "position and velocity are parallel in LVLH frame construction",
            })?;
        Self::from_dcm(FrameMatrix3::from_array([
            x_hat.as_array(),
            y_hat.as_array(),
            z_hat.as_array(),
        ]))
    }
}

/// Velocity, in-plane normal and orbit normal, in that order.
#[derive(Debug, Clone, Copy)]
pub struct TNW;
impl ReferenceFrame for TNW {
    fn frame_name() -> &'static str {
        "TNW"
    }
}

impl<F: ReferenceFrame> LocalTrajectoryFrame<F, TNW> {
    /// Permute VNC to (velocity, minus co-normal, orbit normal).
    pub fn try_from_state<S: ContinuousScale, C: ReferenceCenter>(
        state: &DynamicsState<S, C, F>,
    ) -> Result<Self, PrincipiaError> {
        let vnc = LocalTrajectoryFrame::<F, VNC>::try_from_state(state)?;
        let [t, w, c] = *vnc.rotation().as_matrix();
        Self::from_dcm(FrameMatrix3::from_array([t, c.map(|x| -x), w]))
    }
}

/// A local basis defined by instantaneous relative position and velocity.
pub trait OrbitalFrame: ReferenceFrame {
    /// Construct the local-to-parent free-vector map at this state.
    fn to_parent<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame>(
        state: &DynamicsState<S, C, F>,
    ) -> Result<BasisChange<Self, F>, PrincipiaError>;
}

macro_rules! orbital_frame {
    ($local:ty) => {
        impl OrbitalFrame for $local {
            fn to_parent<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame>(
                state: &DynamicsState<S, C, F>,
            ) -> Result<BasisChange<Self, F>, PrincipiaError> {
                Ok(LocalTrajectoryFrame::<F, Self>::try_from_state(state)?
                    .basis()
                    .inverse())
            }
        }
    };
}
orbital_frame!(RTN);
orbital_frame!(VNC);
orbital_frame!(TNW);
orbital_frame!(LVLH);

/// Opt in only for axes inertially fixed over the modeled interval.
pub trait InertialFrame: ReferenceFrame {}
#[cfg(feature = "astro")]
impl InertialFrame for affn::frames::ICRS {}
#[cfg(feature = "astro")]
impl InertialFrame for affn::frames::ICRF {}

/// Body axes expressed in the inertial basis at a specific instant.
pub struct OrientationSample<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> {
    /// Actual epoch of the sample.
    pub epoch: crate::Epoch<S>,
    /// Passive map for body components.
    pub body_to_inertial: BasisChange<B, F>,
}

/// Orientation subset of an attitude service for instantaneous free vectors.
/// Return the actual sample epoch and body-to-inertial map. Providers must
/// report missing coverage as an error. No rates are implied.
pub trait AttitudeProvider<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> {
    /// Provider-specific coverage or evaluation error.
    type Error;
    /// Evaluate at the requested continuous epoch.
    fn orientation(
        &self,
        epoch: crate::Epoch<S>,
    ) -> Result<OrientationSample<B, F, S>, Self::Error>;
}

/// Resolve a body-to-inertial free-vector map at exactly the stage epoch.
/// Provider errors and stale samples both mean there is no usable attitude.
pub fn orientation<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    at: crate::Epoch<S>,
    provider: &impl AttitudeProvider<B, F, S>,
) -> Result<BasisChange<B, F>, PrincipiaError> {
    let sample = provider
        .orientation(at)
        .map_err(|_| PrincipiaError::InvalidParameter {
            reason: "attitude unavailable",
        })?;
    if sample.epoch != at {
        return Err(PrincipiaError::InvalidParameter {
            reason: "stale attitude",
        });
    }
    Ok(sample.body_to_inertial)
}

/// Construct an RTN frame from raw Cartesian state components in km and km/s.
pub fn rtn_from_raw_km_km_s<Inertial: ReferenceFrame>(
    r: [f64; 3],
    v: [f64; 3],
) -> Result<LocalTrajectoryFrame<Inertial, RTN>, PrincipiaError> {
    let r_norm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    if r_norm <= POS_THRESHOLD_KM {
        return Err(PrincipiaError::DegenerateGeometry {
            reason: "zero position magnitude in RTN frame construction",
        });
    }
    let r_hat = [r[0] / r_norm, r[1] / r_norm, r[2] / r_norm];
    let h = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    let h_norm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    if h_norm == 0.0 {
        return Err(PrincipiaError::DegenerateGeometry {
            reason: "position and velocity are parallel in RTN frame construction",
        });
    }
    let n_hat = [h[0] / h_norm, h[1] / h_norm, h[2] / h_norm];
    let t_hat = [
        n_hat[1] * r_hat[2] - n_hat[2] * r_hat[1],
        n_hat[2] * r_hat[0] - n_hat[0] * r_hat[2],
        n_hat[0] * r_hat[1] - n_hat[1] * r_hat[0],
    ];
    LocalTrajectoryFrame::from_dcm(FrameMatrix3::from_array([r_hat, t_hat, n_hat]))
}

/// Construct a VNC frame from raw Cartesian state components in km and km/s.
pub fn vnc_from_raw_km_km_s<Inertial: ReferenceFrame>(
    r: [f64; 3],
    v: [f64; 3],
) -> Result<LocalTrajectoryFrame<Inertial, VNC>, PrincipiaError> {
    let v_norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if v_norm <= VEL_THRESHOLD_KM_S {
        return Err(PrincipiaError::DegenerateGeometry {
            reason: "zero velocity magnitude in VNC frame construction",
        });
    }
    let v_hat = [v[0] / v_norm, v[1] / v_norm, v[2] / v_norm];
    let rtn = rtn_from_raw_km_km_s::<Inertial>(r, v)?;
    let n_hat = rtn.basis.rotation().as_matrix()[2];
    let c_hat = [
        v_hat[1] * n_hat[2] - v_hat[2] * n_hat[1],
        v_hat[2] * n_hat[0] - v_hat[0] * n_hat[2],
        v_hat[0] * n_hat[1] - v_hat[1] * n_hat[0],
    ];
    LocalTrajectoryFrame::from_dcm(FrameMatrix3::from_array([v_hat, n_hat, c_hat]))
}

/// Construct an LVLH frame from raw Cartesian state components in km and km/s.
pub fn lvlh_from_raw_km_km_s<Inertial: ReferenceFrame>(
    r: [f64; 3],
    v: [f64; 3],
) -> Result<LocalTrajectoryFrame<Inertial, LVLH>, PrincipiaError> {
    let rtn = rtn_from_raw_km_km_s::<Inertial>(r, v)?;
    let r_hat = rtn.basis.rotation().as_matrix()[0];
    let n_hat = rtn.basis.rotation().as_matrix()[2];
    let z_hat = [-r_hat[0], -r_hat[1], -r_hat[2]];
    let x_hat = [
        n_hat[1] * z_hat[2] - n_hat[2] * z_hat[1],
        n_hat[2] * z_hat[0] - n_hat[0] * z_hat[2],
        n_hat[0] * z_hat[1] - n_hat[1] * z_hat[0],
    ];
    let y_hat = [
        z_hat[1] * x_hat[2] - z_hat[2] * x_hat[1],
        z_hat[2] * x_hat[0] - z_hat[0] * x_hat[2],
        z_hat[0] * x_hat[1] - z_hat[1] * x_hat[0],
    ];
    LocalTrajectoryFrame::from_dcm(FrameMatrix3::from_array([x_hat, y_hat, z_hat]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Epoch as Time;
    use affn::centers::ReferenceCenter;
    use qtty::Second;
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

    fn circular_state() -> DynamicsState<TT, Center, Inertial> {
        DynamicsState::new(
            Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
            affn::cartesian::Position::<Center, Inertial, Kilometer>::new(7000.0, 0.0, 0.0),
            affn::cartesian::Velocity::<Inertial, KmPerSecond>::new(0.0, 7.5, 0.0),
        )
    }

    #[test]
    fn tnw_has_inward_second_axis_on_circular_orbit() {
        let map = TNW::to_parent(&circular_state()).unwrap();
        let normal = Direction::<TNW>::new(0., 1., 0.).unwrap();
        let [x, y, z] = map.apply_direction(normal).as_array();
        // Normalization and rotation round independently across targets.
        assert!((x + 1.).abs() < 1e-14 && y.abs() < 1e-14 && z.abs() < 1e-14);
    }

    #[test]
    fn reject_reflected_axes() {
        let reflection = FrameMatrix3::from_array([[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]);
        assert!(LocalTrajectoryFrame::<Inertial, RTN>::from_dcm(reflection).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_rejects_singular_axes() {
        let invalid = r#"{"dcm":[[1,0,0],[1,0,0],[0,0,1]]}"#;
        assert!(serde_json::from_str::<LocalTrajectoryFrame<Inertial, RTN>>(invalid).is_err());
    }

    #[test]
    fn rtn_axes_match_circular_orbit() {
        let frame =
            LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&circular_state()).unwrap();
        let m = *frame.basis.rotation().as_matrix();
        assert!((m[0][0] - 1.0).abs() < 1e-12);
        assert!((m[1][1] - 1.0).abs() < 1e-12);
        assert!((m[2][2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn vnc_velocity_axis_matches_velocity() {
        let frame =
            LocalTrajectoryFrame::<Inertial, VNC>::try_from_state(&circular_state()).unwrap();
        let m = *frame.basis.rotation().as_matrix();
        assert!(m[0][0].abs() < 1e-12);
        assert!((m[0][1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn lvlh_inward_axis_matches_minus_radial() {
        let frame =
            LocalTrajectoryFrame::<Inertial, LVLH>::try_from_state(&circular_state()).unwrap();
        let m = *frame.basis.rotation().as_matrix();
        assert!((m[2][0] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn rtn_from_raw_km_km_s_matches_try_from_state() {
        let s = circular_state();
        let r = [
            s.position.x().value(),
            s.position.y().value(),
            s.position.z().value(),
        ];
        let v = [
            s.velocity.x().value(),
            s.velocity.y().value(),
            s.velocity.z().value(),
        ];
        let f1 = LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&s).unwrap();
        let f2 = rtn_from_raw_km_km_s::<Inertial>(r, v).unwrap();
        let m1 = *f1.basis.rotation().as_matrix();
        let m2 = *f2.basis.rotation().as_matrix();
        for i in 0..3 {
            for j in 0..3 {
                assert!((m1[i][j] - m2[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn vnc_from_raw_km_km_s_succeeds() {
        let s = circular_state();
        let r = [
            s.position.x().value(),
            s.position.y().value(),
            s.position.z().value(),
        ];
        let v = [
            s.velocity.x().value(),
            s.velocity.y().value(),
            s.velocity.z().value(),
        ];
        let frame = vnc_from_raw_km_km_s::<Inertial>(r, v).unwrap();
        let m = *frame.basis.rotation().as_matrix();
        // First row should be velocity direction (y-axis for our state)
        assert!(m[0][0].abs() < 1e-12);
        assert!((m[0][1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn lvlh_from_raw_km_km_s_succeeds() {
        let s = circular_state();
        let r = [
            s.position.x().value(),
            s.position.y().value(),
            s.position.z().value(),
        ];
        let v = [
            s.velocity.x().value(),
            s.velocity.y().value(),
            s.velocity.z().value(),
        ];
        let frame = lvlh_from_raw_km_km_s::<Inertial>(r, v).unwrap();
        let m = *frame.basis.rotation().as_matrix();
        // z row should be -radial = [-1,0,0]
        assert!((m[2][0] + 1.0).abs() < 1e-12);
    }

    #[test]
    fn rtn_from_raw_km_km_s_zero_position_error() {
        let result = rtn_from_raw_km_km_s::<Inertial>([0.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn rtn_from_raw_km_km_s_parallel_pos_vel_error() {
        // Parallel r and v => no angular momentum
        let result = rtn_from_raw_km_km_s::<Inertial>([7000.0, 0.0, 0.0], [7.5, 0.0, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn vnc_from_raw_km_km_s_zero_velocity_error() {
        let result = vnc_from_raw_km_km_s::<Inertial>([7000.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn try_from_state_rtn_degenerate_returns_error() {
        let s = DynamicsState::new(
            Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
            affn::cartesian::Position::<Center, Inertial, Kilometer>::new(0.0, 0.0, 0.0),
            affn::cartesian::Velocity::<Inertial, KmPerSecond>::new(0.0, 7.5, 0.0),
        );
        assert!(LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&s).is_err());
    }

    #[test]
    fn try_from_state_vnc_degenerate_returns_error() {
        let s = DynamicsState::new(
            Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
            affn::cartesian::Position::<Center, Inertial, Kilometer>::new(7000.0, 0.0, 0.0),
            affn::cartesian::Velocity::<Inertial, KmPerSecond>::new(0.0, 0.0, 0.0),
        );
        assert!(LocalTrajectoryFrame::<Inertial, VNC>::try_from_state(&s).is_err());
    }

    #[test]
    fn try_from_state_lvlh_degenerate_returns_error() {
        let s = DynamicsState::new(
            Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
            affn::cartesian::Position::<Center, Inertial, Kilometer>::new(0.0, 0.0, 0.0),
            affn::cartesian::Velocity::<Inertial, KmPerSecond>::new(0.0, 7.5, 0.0),
        );
        assert!(LocalTrajectoryFrame::<Inertial, LVLH>::try_from_state(&s).is_err());
    }

    #[test]
    fn dcm_accessor_returns_dcm() {
        let frame =
            LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&circular_state()).unwrap();
        let dcm = frame.dcm();
        let m = dcm.as_array();
        assert!((m[0][0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rotation_and_inverse_are_transposes() {
        let frame =
            LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&circular_state()).unwrap();
        let r = frame.rotation();
        let ri = frame.rotation_inverse();
        // r applied then ri applied should give back the original vector
        let v = [1.0, 2.0, 3.0];
        let rv = r.apply_array(v);
        let back = ri.apply_array(rv);
        assert!((back[0] - v[0]).abs() < 1e-12);
        assert!((back[1] - v[1]).abs() < 1e-12);
        assert!((back[2] - v[2]).abs() < 1e-12);
    }

    #[test]
    fn to_local_and_to_inertial_roundtrip() {
        use affn::cartesian::Displacement;
        let frame =
            LocalTrajectoryFrame::<Inertial, RTN>::try_from_state(&circular_state()).unwrap();
        let v = Displacement::<Inertial, Kilometer>::new(1.0, 0.0, 0.0);
        let local = frame.to_local(v).unwrap();
        let back = frame.to_inertial(local).unwrap();
        assert!((back.x().value() - 1.0).abs() < 1e-12);
        assert!(back.y().value().abs() < 1e-12);
        assert!(back.z().value().abs() < 1e-12);
    }
}
