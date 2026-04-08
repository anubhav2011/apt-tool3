# scoring_service.py
"""
Scoring Service - Risk scoring and report generation

"""
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from .base_proctoring_processing_service import BaseService
from app.schemas.models import (
    Alert, AlertType, AlertSeverity,
    ConfidenceScores, RiskLevel,
    ViolationCounts, AdaptiveThresholds, Baseline,
)


class ScoringService(BaseService):

    def _setup(self) -> None:
        pass

    _HEAD_GESTURE         = "head_movement"
    _EYE_GESTURE          = "eye_movement"
    _FACE_MISSING_GESTURE = "face_missing"

    @staticmethod
    def parse_timestamp_to_seconds(value: Any) -> float:
        if value is None:
            return 0.0
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            s = value.strip()
            if not s:
                return 0.0
            parts = s.split(":")
            if len(parts) == 2:
                try:
                    return max(0.0, int(parts[0]) * 60 + float(parts[1]))
                except (ValueError, TypeError):
                    pass
            try:
                return max(0.0, float(s))
            except (ValueError, TypeError):
                return 0.0
        return 0.0

    @staticmethod
    def _count_bursts_non_overlapping(
        event_times_sec: List[float],
        window_sec: float,
        min_events: int = 4,
    ) -> int:
        times = sorted(t for t in event_times_sec if t >= 0)
        n     = len(times)
        if n < min_events:
            return 0
        bursts = 0
        i      = 0
        while i <= n - min_events:
            end_time = times[i] + window_sec
            j = i
            while j < n and times[j] <= end_time:
                j += 1
            if j - i >= min_events:
                bursts += 1
                i = j
            else:
                i += 1
        return bursts

    @staticmethod
    def cheating_likelihood_level_from_stored_score(stored: float) -> str:
        s = max(0.0, min(10.0, round(float(stored), 2)))
        if s < 3.0:
            return "LESS"
        if s < 6.0:
            return "MODERATE"
        return "HIGH"

    @staticmethod
    def compute_cheating_likelihood(
            gestures: List[Dict[str, Any]],
            video_duration_sec: float,
            *,
            classify_event_risk: Callable[..., Optional[str]],
            weight_hrd: float,
            weight_erd: float,
            weight_rtr: float,
            weight_bf: float,
            burst_window_sec: float,
            burst_min_events: int = 4,
            high_risk_event_multiplier: float = 2.0,
    ) -> Tuple[float, str, Dict[str, float]]:
        eps = 1e-6
        dur = max(float(video_duration_sec or 0.0), eps)
        dur_min = dur / 60.0

        head_suspicious = 0
        head_high_risk = 0
        eye_suspicious = 0
        eye_high_risk = 0
        head_risk_time = 0.0
        eye_risk_time = 0.0
        face_absent_time = 0.0
        risky_event_times: List[float] = []

        for gesture in gestures:
            name = gesture.get("name") or ""
            occurrences = gesture.get("occurrence") or []
            if not occurrences:
                continue

            for occ in occurrences:
                duration = float(occ.get("duration") or 0.0)
                direction = occ.get("direction")
                ts = ScoringService.parse_timestamp_to_seconds(occ.get("timestamp"))

                if name == ScoringService._HEAD_GESTURE:
                    risk = classify_event_risk(
                        gesture_name=name,
                        direction=direction if isinstance(direction, str) else None,
                        duration_seconds=duration,
                    )
                    if risk in (None, "ignore", "normal"):
                        continue
                    if risk == "suspicious":
                        head_suspicious += 1
                        head_risk_time += duration
                        risky_event_times.append(ts)
                    elif risk == "high_risk":
                        head_high_risk += 1
                        head_risk_time += duration
                        risky_event_times.append(ts)

                elif name == ScoringService._EYE_GESTURE:
                    risk = classify_event_risk(
                        gesture_name=name,
                        direction=direction if isinstance(direction, str) else None,
                        duration_seconds=duration,
                    )
                    if risk in (None, "ignore", "normal"):
                        continue
                    if risk == "suspicious":
                        eye_suspicious += 1
                        eye_risk_time += duration
                        risky_event_times.append(ts)
                    elif risk == "high_risk":
                        eye_high_risk += 1
                        eye_risk_time += duration
                        risky_event_times.append(ts)

                elif name == ScoringService._FACE_MISSING_GESTURE:
                    face_absent_time += duration
                    risky_event_times.append(ts)

                elif name in ("multiple_faces", "face_occluded"):
                    risky_event_times.append(ts)

        hr_mult = float(high_risk_event_multiplier)
        hrd = min((head_suspicious + hr_mult * head_high_risk) / max(dur_min, eps), 6.0)
        erd = (eye_suspicious + hr_mult * eye_high_risk) / max(dur_min, eps)
       
        rtr = min(((head_risk_time + eye_risk_time) / 60) / dur_min, 1.0)

        bursts = ScoringService._count_bursts_non_overlapping(
            risky_event_times, burst_window_sec, min_events=burst_min_events,
        )
        bf = bursts / max(dur_min, eps)

        raw = (
                weight_hrd * hrd
                + weight_erd * erd
                + weight_rtr * rtr
                + weight_bf * bf
        )

        base_score = (raw / 2.5) * 10.0  # Normalize to 0-10 (2.5 = max expected raw score)

        safe_sec = 5  # ≤5 sec → no penalty
        max_sec = 60  # ≥60 sec → max penalty

        # Linear penalty based on total missing face duration
        if face_absent_time <= safe_sec:
            face_penalty = 0.0
        elif face_absent_time <= max_sec:
            face_penalty = (face_absent_time - safe_sec) / (max_sec - safe_sec) * 2.0
        else:
            face_penalty = 2.0

        score = base_score + face_penalty
        stored = max(0.0, min(10.0, round(float(score), 2)))
        level = ScoringService.cheating_likelihood_level_from_stored_score(stored)

        return stored, level, {
            "hrd": float(hrd),
            "erd": float(erd),
            "rtr": float(rtr),
            "bf": float(bf),
            "raw": float(raw),
            "face_penalty": float(face_penalty),
            "score_0_10": float(stored),
            "bursts": float(bursts),
            "head_suspicious": float(head_suspicious),
            "head_high_risk": float(head_high_risk),
            "eye_suspicious": float(eye_suspicious),
            "eye_high_risk": float(eye_high_risk),
            "face_absent_sec": float(face_absent_time),
            "high_risk_multiplier": float(hr_mult),
        }

    @staticmethod
    def estimate_duration_from_gestures(gestures: List[Dict[str, Any]]) -> float:
        max_end = 0.0
        for gesture in gestures:
            for occ in gesture.get("occurrence") or []:
                start   = ScoringService.parse_timestamp_to_seconds(occ.get("timestamp"))
                max_end = max(max_end, start + float(occ.get("duration") or 0.0))
        return max_end

    @staticmethod
    def _normalize_count(count: int, total_frames: int) -> float:
        """
        Normalize violation count relative to total frames processed.
        Uses 0.06 per-violation weight (was 0.08) for better dynamic range —
        saturation now at ~17 violations instead of ~13.
        """
        if total_frames <= 0 or count <= 0:
            return 0.0
        return min(1.0, count * 0.06)

    @staticmethod
    def _compute_intensity_factor(max_intensity: float, threshold: float) -> float:
        if threshold <= 0 or max_intensity <= threshold:
            return 1.0
        return round(1.0 + min(1.0, (max_intensity / threshold - 1.0) * 0.6), 2)

    @staticmethod
    def _determine_severity(count: int) -> AlertSeverity:
        if count >= 3:
            return AlertSeverity.HIGH_RISK
        elif count >= 1:
            return AlertSeverity.SUSPICIOUS
        return AlertSeverity.MINOR

    @staticmethod
    def _create_alert(
        violation_type: AlertType,
        total_count: int,
        severity: AlertSeverity,
        timestamps: List[float],
    ) -> Alert:
        return Alert(
            type=violation_type,
            total_occurrences=total_count,
            severity=severity,
            timestamps=timestamps,
        )

    def _compute_risk_scores(
        self,
        counts: ViolationCounts,
        max_intensities: Dict[str, float],
        thresholds: AdaptiveThresholds,
        total_frames: int,
    ) -> ConfidenceScores:
        total_gaze = counts.gaze_left + counts.gaze_right
        gaze_intensity = max(
            self._compute_intensity_factor(max_intensities.get("gaze_left",  0.0), thresholds.eye),
            self._compute_intensity_factor(max_intensities.get("gaze_right", 0.0), thresholds.eye),
        )
        eye_risk = min(1.0, self._normalize_count(total_gaze, total_frames) * gaze_intensity)

        total_head = counts.head_left + counts.head_right + counts.head_up + counts.head_down
        head_intensity = max(
            self._compute_intensity_factor(max_intensities.get("head_left",  0.0), thresholds.yaw),
            self._compute_intensity_factor(max_intensities.get("head_right", 0.0), thresholds.yaw),
            self._compute_intensity_factor(max_intensities.get("head_up",    0.0), thresholds.pitch),
            self._compute_intensity_factor(max_intensities.get("head_down",  0.0), thresholds.pitch),
        )
        head_risk = min(1.0, self._normalize_count(total_head, total_frames) * head_intensity)

        face_risk   = self._normalize_count(counts.face_missing + counts.multiple_faces, total_frames)
        final_score = (
            self.config.WEIGHT_GAZE * eye_risk
            + self.config.WEIGHT_HEAD * head_risk
            + self.config.WEIGHT_FACE * face_risk
        )

        return ConfidenceScores(
            eye_risk=round(eye_risk, 3),
            head_risk=round(head_risk, 3),
            face_risk=round(face_risk, 3),
            final_suspicion_score=round(float(final_score), 3),
        )

    def _classify_risk_level(self, risk_score: int) -> RiskLevel:
        if risk_score > self.config.RISK_SUSPICIOUS_MAX:
            return RiskLevel.HIGH_RISK
        elif risk_score > self.config.RISK_MODERATE_MAX:
            return RiskLevel.SUSPICIOUS
        elif risk_score > self.config.RISK_LOW_MAX:
            return RiskLevel.MODERATE
        return RiskLevel.CLEAN

    def generate_report(
        self,
        session_id: str,
        calibration_result: Dict,
        counts: Dict[str, int],
        timestamps_dict: Dict[str, List[float]],
        max_intensities: Dict[str, float],
        processing_metadata: Dict,
    ) -> Dict:
        baseline   = Baseline(**calibration_result.get("baseline", {}))
        thresholds = AdaptiveThresholds(**calibration_result.get(
            "adaptive_thresholds", self.config.get_default_thresholds()
        ))
        calibration = {
            "status":          calibration_result.get("status", "FAILED"),
            "yaw_threshold":   thresholds.yaw,
            "pitch_threshold": thresholds.pitch,
            "eye_threshold":   thresholds.eye,
        }

        violation_counts = ViolationCounts(**counts)
        count_score      = self._compute_count_score(violation_counts)
        duration_info    = self._compute_duration_score(timestamps_dict, thresholds, baseline)
        intensity_score  = self._compute_intensity_score(max_intensities, thresholds, baseline)
        risk_score       = self._compute_final_risk_score(
            count_score, duration_info["total_duration_score"], intensity_score
        )
        risk_level = self._classify_risk_level(risk_score)
        alerts: List[Alert] = []

        gaze_total = counts["gaze_left"] + counts["gaze_right"]
        if gaze_total > 0:
            alerts.append(self._create_alert(
                AlertType.GAZE_AWAY, gaze_total,
                self._determine_severity(gaze_total),
                sorted(set(timestamps_dict.get("gaze_left", []) + timestamps_dict.get("gaze_right", []))),
            ))

        head_total = (
            counts["head_left"] + counts["head_right"] +
            counts["head_up"]   + counts["head_down"]
        )
        if head_total > 0:
            alerts.append(self._create_alert(
                AlertType.HEAD_MOVEMENT, head_total,
                self._determine_severity(head_total),
                sorted(set(
                    timestamps_dict.get("head_left",  []) + timestamps_dict.get("head_right", []) +
                    timestamps_dict.get("head_up",    []) + timestamps_dict.get("head_down",  [])
                )),
            ))

        if counts["face_missing"] > 0:
            alerts.append(self._create_alert(
                AlertType.FACE_MISSING, counts["face_missing"],
                self._determine_severity(counts["face_missing"]),
                timestamps_dict.get("face_missing", []),
            ))

        if counts["multiple_faces"] > 0:
            alerts.append(self._create_alert(
                AlertType.MULTIPLE_FACES, counts["multiple_faces"],
                self._determine_severity(counts["multiple_faces"]),
                timestamps_dict.get("multiple_faces", []),
            ))

        self.log_info(f"Report | Risk Level={risk_level.value} | Score={risk_score}/100")

        return {
            "session_id":  session_id,
            "calibration": calibration,
            "counts":      violation_counts.model_dump(),
            "duration_sec": {
                "mild":       duration_info["mild_sec"],
                "suspicious": duration_info["suspicious_sec"],
                "high_risk":  duration_info["high_risk_sec"],
            },
            "intensity": {
                "avg_head_angle": round(max(
                    max_intensities.get("head_left",  0.0), max_intensities.get("head_right", 0.0),
                    max_intensities.get("head_up",    0.0), max_intensities.get("head_down",  0.0),
                ), 1),
                "avg_eye_angle": round(max(
                    max_intensities.get("gaze_left",  0.0),
                    max_intensities.get("gaze_right", 0.0),
                ), 1),
            },
            "alerts":     [alert.model_dump() for alert in alerts],
            "risk_score": risk_score,
            "risk_level": risk_level.value,
        }

    def _compute_count_score(self, counts: ViolationCounts) -> float:
        score      = 0.0
        gaze_total = counts.gaze_left + counts.gaze_right
        score += gaze_total * self.config.COUNT_WEIGHT_EYE_GAZE
        for c in (counts.head_left, counts.head_right, counts.head_up, counts.head_down):
            score += c * (
                self.config.COUNT_WEIGHT_MAJOR_HEAD if c > 10
                else self.config.COUNT_WEIGHT_MILD_HEAD
            )
        score += counts.face_missing   * self.config.COUNT_WEIGHT_FACE_MISSING
        score += counts.multiple_faces * self.config.COUNT_WEIGHT_MULTIPLE_FACES
        return round(float(score), 2)

    def _compute_duration_score(
        self,
        timestamps_dict: Dict[str, List[float]],
        thresholds: AdaptiveThresholds,
        baseline: Baseline,
    ) -> Dict[str, float]:
        mild = suspicious = high_risk = 0.0

        for vtype, timestamps in timestamps_dict.items():
            if not timestamps:
                continue

            # CHANGE 3: replace hardcoded 4.0s per-timestamp with 1.5s.
            # The original 4.0s assumed ~4 frames per violation at 1fps which
            # is wrong. 1.5s is the realistic median observed event duration
            # given MIN_EVENT_DURATION=1.0s and typical 2-3s events.
            vdur      = len(timestamps) * 1.5
            max_int   = 0.0

            if "gaze" in vtype and ("left" in vtype or "right" in vtype):
                max_int = abs(baseline.eye_mean) if baseline.eye_mean > thresholds.eye else thresholds.eye
            elif "head" in vtype:
                if "left" in vtype or "right" in vtype:
                    max_int = abs(baseline.yaw_mean) if baseline.yaw_mean > thresholds.yaw else thresholds.yaw
                elif "up" in vtype or "down" in vtype:
                    max_int = abs(baseline.pitch_mean) if baseline.pitch_mean > thresholds.pitch else thresholds.pitch

            if "face_missing" in vtype or "multiple_faces" in vtype:
                high_risk += vdur
            elif max_int > 0:
                ratio = max_int / max(thresholds.yaw, thresholds.pitch, thresholds.eye)
                if ratio > 2.0:
                    high_risk  += vdur
                elif ratio > 1.5:
                    suspicious += vdur
                else:
                    mild += vdur
            else:
                mild += vdur

        return {
            "mild_sec":             round(mild,       1),
            "suspicious_sec":       round(suspicious, 1),
            "high_risk_sec":        round(high_risk,  1),
            "total_duration_score": round(
                mild       * self.config.DURATION_WEIGHT_MILD +
                suspicious * self.config.DURATION_WEIGHT_SUSPICIOUS +
                high_risk  * self.config.DURATION_WEIGHT_HIGH_RISK,
                2,
            ),
        }

    def _compute_intensity_score(
        self,
        max_intensities: Dict[str, float],
        thresholds: AdaptiveThresholds,
        baseline: Baseline,
    ) -> float:
        score = 0.0
        for vtype, max_int in max_intensities.items():
            if max_int == 0.0:
                continue
            if "gaze" in vtype:
                bm, thr = baseline.eye_mean, thresholds.eye
            elif "head_left" in vtype or "head_right" in vtype:
                bm, thr = baseline.yaw_mean, thresholds.yaw
            elif "head_up" in vtype or "head_down" in vtype:
                bm, thr = baseline.pitch_mean, thresholds.pitch
            else:
                continue
            if thr <= 0:
                continue
            ratio = abs(max_int - bm) / thr
            if ratio > 2.0:
                w = self.config.INTENSITY_WEIGHT_EXTREME
            elif ratio > 1.0:
                w = self.config.INTENSITY_WEIGHT_MODERATE
            else:
                w = self.config.INTENSITY_WEIGHT_SLIGHT
            score += ratio * w
        return round(float(score), 2)

    def _compute_final_risk_score(
        self,
        count_score: float,
        duration_score: float,
        intensity_score: float,
    ) -> int:
        return min(100, int(round((count_score + duration_score + intensity_score) / 200.0 * 100.0)))

    def cleanup(self) -> None:
        self.log_info("Scoring service cleaned up")