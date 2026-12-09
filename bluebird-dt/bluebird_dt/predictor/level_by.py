"""
Shared geometry helpers for level by fix clearances.

These work out where along the route an aircraft has to be level, and how far it currently is from that point. They
are the same for every predictor; only how a predictor flies the climb or descent differs.
"""

from __future__ import annotations

from bluebird_dt.core import Aircraft, Fixes, Pos2D

# Radius [nmi] within which distance_to_abeam is used; outside it the straight line distance is used instead
ABEAM_RADIUS_NMI = 20.0


def displacement_from_location(aircraft: Aircraft, location: tuple[float, float]) -> float:
    """
    Calculate how far from a target location an aircraft currently is.

    Parameters
    ----------
    aircraft: Aircraft
        An aircraft
    location: tuple[float, float]
        Position of the target (lat, lon) coordinates [deg]

    Returns
    -------
    float
        Positive values [nmi] mean it has not reached the target; negative values [nmi] mean it has passed the target.
    """
    target = Pos2D(*location)

    displacement = aircraft.distance_to_abeam(target, radius=ABEAM_RADIUS_NMI)

    # If the aircraft isn't passing within ABEAM_RADIUS_NMI of the target on its current ground track,
    # distance_to_abeam returns None. Use the distance to the target instead as a rough estimate; once the
    # aircraft turns towards the target, distance_to_abeam will start returning a valid value.
    if displacement is None:
        displacement = aircraft.distance(target)

    return displacement


def project_fix_onto_segment(segment_start: Pos2D, segment_end: Pos2D, fix: Pos2D) -> Pos2D | None:
    """
    Project an off-route fix onto a segment.

    Parameters
    ----------
    segment_start: Pos2D
        Position of the start of the segment in lat/lon coordinates [deg]
    segment_end: Pos2D
        Position of the end of the segment in lat/lon coordinates [deg]
    fix: Pos2D
        Position of the fix to be projected lat/lon coordinates [deg]

    Returns
    -------
    Pos2D | None
        Position of the projected fix in lat/lon coordinates [deg]. If no valid projection exists, None is returned.
    """
    dlon = segment_end.lon - segment_start.lon
    dlat = segment_end.lat - segment_start.lat

    # Vector projection
    t = ((fix.lon - segment_start.lon) * dlon + (fix.lat - segment_start.lat) * dlat) / (dlon**2 + dlat**2)

    # The intersection point is outside the segment
    if t < 0 or t > 1:
        return None

    return Pos2D(lon=segment_start.lon + t * dlon, lat=segment_start.lat + t * dlat)


def project_fix_onto_route(aircraft: Aircraft, fix: Pos2D, fixes: Fixes) -> Pos2D | None:
    """
    Project an off-route fix onto the first segment along the aircraft's route for which a projection exists.

    Parameters
    ----------
    aircraft: Aircraft
        An aircraft
    fix: Pos2D
        Position of the fix in lat/lon coordinates [deg]
    fixes: Fixes
        Fixes from the airspace the aircraft is flying in

    Returns
    -------
    Pos2D | None
        Position of the projected fix in lat/lon coordinates [deg]. If no valid projection exists, None is returned.
    """
    for segment in aircraft.flight_plan.route.segments():
        projected = project_fix_onto_segment(fixes.places[segment[0]], fixes.places[segment[1]], fix)
        if projected is not None:
            return projected

    return None


def line_intersection_exists(pos1: Pos2D, pos2: Pos2D, pos3: Pos2D, pos4: Pos2D, tol: float = 1e-10) -> bool:
    """
    Check if an aircraft has crossed a given infinite line between two locations.

    Parameters
    ----------
    pos1: Pos2D
        Initial position of the aircraft in lat/lon coordinates [deg]
    pos2: Pos2D
        Updated position of the aircraft in lat/lon coordinates [deg]
    pos3: Pos2D
        Position of one arbitrary point of the line in lat/lon coordinates [deg]
    pos4: Pos2D
        Position of another arbitrary point of the line in lat/lon coordinates [deg]
    tol: float, optional [default=1e-10]
        Tolerance used to determine if the lines defined by (pos1, pos2) and (pos3, pos4) are parallel or collinear

    Returns
    -------
    bool
        True if the aircraft has crossed the line between its two positions, False otherwise.
    """
    dlon12 = pos1.lon - pos2.lon
    dlat34 = pos3.lat - pos4.lat
    dlat12 = pos1.lat - pos2.lat
    dlon34 = pos3.lon - pos4.lon
    denom = dlon12 * dlat34 - dlat12 * dlon34
    if abs(denom) < tol:
        return False
    dlon13 = pos1.lon - pos3.lon
    dlat13 = pos1.lat - pos3.lat
    t = (dlon13 * dlat34 - dlat13 * dlon34) / denom

    return 0 <= t <= 1


def levelby_location(aircraft: Aircraft, target_fix: str, fixes: Fixes) -> tuple[float, float] | None:
    """
    Find the point the aircraft has to be level by.

    On route, this is the fix itself if it is on the filed route, otherwise the fix projected onto the route. Off
    route, it is the fix itself.

    Parameters
    ----------
    aircraft: Aircraft
        An aircraft
    target_fix: str
        Name of the fix the aircraft has to be level by
    fixes: Fixes
        Fixes from the airspace the aircraft is flying in

    Returns
    -------
    tuple[float, float] | None
        (lat, lon) of the level by point [deg], or None if the fix cannot be projected onto the route.
    """
    fix_pos = fixes.places[target_fix]

    if aircraft.on_route and target_fix not in aircraft.flight_plan.route.filed:
        level_pos = project_fix_onto_route(aircraft, fix_pos, fixes)
    else:
        level_pos = fix_pos

    return (level_pos.lat, level_pos.lon) if level_pos is not None else None
