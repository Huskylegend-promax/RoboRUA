"""Reconstruct only the measured final translation for historical paired replay."""
import numpy as np


def learning_trace(episode):
    """Use the measured end of a lift stopped by success, preserving the raw journal."""
    reason = episode.get("termination")
    if (reason not in ("native_success", "explore_success") or not episode.get("learning_success")
            or not episode.get("actions")):
        return episode
    last = episode["actions"][-1]
    # SkyRUA cancels the remaining path as soon as the evaluator succeeds.
    # Only a pure translation can be reconstructed from the two measured poses.
    options = last.get("kwargs", {})
    args = last.get("args", [])
    if (last.get("name") != "goto" or last.get("parent") is not None or last.get("error_kind") != "Stop"
            or f"Simulation ended during motion ({reason})" not in str(last.get("error"))
            or len(args) != 2 or args[1] is not None or options.get("by") is None
            or any(options.get(key) is not None for key in ("hand_by", "hand_turn", "pitch", "yaw", "roll"))):
        return episode
    arm = args[0]
    start = last["before"]["arms"].get(arm)
    # Older sessions may have journaled a camera frame just before the
    # terminal freeze. Prefer the synchronized final observation if available.
    final = episode.get("final_observation") or {}
    after = final if arm in final.get("arms", {}) else last["after"]
    end = after["arms"].get(arm)
    if not start or not end:
        return episode
    offset = np.subtract(end["xyz"], start["xyz"])
    if not np.isfinite(offset).all() or np.linalg.norm(offset) < .002:
        return episode
    move = dict(last, after=after, kwargs=dict(options, by=offset.tolist()),
                ok=True, error=None, observed_terminal=True)
    return dict(episode, actions=[*episode["actions"][:-1], move])
